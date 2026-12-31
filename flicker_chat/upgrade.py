"""Build a current archive from an explicitly selected, verified backup."""

import hashlib
import shutil
import sqlite3
import tempfile
from contextlib import closing, suppress
from pathlib import Path

from . import backup, memory
from .__main__ import SCHEMA_VERSION, _LEGACY_EMBEDDINGS, _catalog, _current_schema, _verify_current_archive

_ORIGINAL_CORE = {
    "threads": """CREATE TABLE threads(
        id TEXT PRIMARY KEY, title TEXT NOT NULL, trace TEXT,
        sample INTEGER NOT NULL DEFAULT 0
    )""",
    "turns": """CREATE TABLE turns(
        id INTEGER PRIMARY KEY, thread TEXT REFERENCES threads(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL, user TEXT NOT NULL, assistant TEXT NOT NULL,
        mode TEXT NOT NULL, UNIQUE(thread, seq)
    )""",
}


class UpgradeFailed(backup.BackupError):
    """A verified recovery backup exists, but the new archive was not completed."""

    def __init__(self, message, report_path):
        super().__init__(message)
        self.report_path = report_path


def _supported_source(db):
    version = db.execute("PRAGMA main.user_version").fetchone()[0]
    if version not in (0, 1, 2, SCHEMA_VERSION) or db.execute("PRAGMA main.application_id").fetchone()[0] != 0:
        raise backup.BackupError("This archive format is outside the supported upgrade history.")
    expected, token_version = _current_schema()
    actual = _catalog(db)
    original_core = {("table", name, name): " ".join(sql.split()) for name, sql in _ORIGINAL_CORE.items()}
    modern_core = {key: expected[key] for key in original_core}
    core = {key: actual.get(key) for key in original_core}
    if core not in (original_core, modern_core):
        raise backup.BackupError("The archive core schema is unrecognized or partially changed.")
    allowed = {**expected, **core, ("table", "embeddings", "embeddings"): " ".join(_LEGACY_EMBEDDINGS.split())}
    if (any(allowed.get(key) != sql for key, sql in actual.items())
            or not any(("table", name, name) in actual for name in ("supersessions", "recall", "archive_fts"))):
        raise backup.BackupError("The archive has unknown or ambiguous schema changes.")
    if db.execute("SELECT 1 FROM turns WHERE thread IS NULL LIMIT 1").fetchone():
        raise backup.BackupError("The archive contains turns without a source conversation.")
    marker = (db.execute("SELECT key, value FROM recall_meta").fetchall()
              if ("table", "recall_meta", "recall_meta") in actual else [])
    if marker and marker not in [[("token_version", value)] for value in ("1", "2", token_version)]:
        raise backup.BackupError("The archive has unrecognized lexical index metadata.")
    comparable = {key: sql for key, sql in actual.items() if key[1] != "embeddings"}
    if version == SCHEMA_VERSION and comparable == expected and marker == [("token_version", token_version)]:
        raise backup.BackupError("This archive is current. Use backup and restore to copy it to a new path.")


def _columns(db, table):
    return tuple(row[1] for row in db.execute(f"PRAGMA main.table_info({backup._sql_name(table)})"))


def _projection_hash(db, table, columns):
    names = [backup._sql_name(column) for column in columns]
    order = ", ".join(name + " COLLATE BINARY" for name in names)
    fields = ", ".join(names)
    digest = hashlib.sha256()
    for row in db.execute(f"SELECT {fields} FROM main.{backup._sql_name(table)} ORDER BY {order}"):
        digest.update(backup._encode(tuple(row)) + b"\n")
    return digest.hexdigest()


def _check_preservation(db, snapshot, columns):
    upgraded = backup.inventory(db)
    for key in ("vector_fingerprints", "vector_job_fingerprints"):
        if upgraded[key] != snapshot[key]:
            raise backup.BackupError("The upgrade changed an embedding space or job fingerprint.")
    for table, expected in snapshot["preserved_rows"].items():
        if _projection_hash(db, table, columns[table]) != expected:
            raise backup.BackupError("The upgrade changed archived source records.")
        added = set(_columns(db, table)) - set(columns[table])
        if added:
            populated = " OR ".join(backup._sql_name(column) + " IS NOT NULL" for column in sorted(added))
            if db.execute(f"SELECT 1 FROM main.{backup._sql_name(table)} WHERE {populated} LIMIT 1").fetchone():
                raise backup.BackupError("The upgrade supplied values for unknown historical fields.")
    for table in upgraded["preserved_rows"].keys() - columns.keys():
        if db.execute(f"SELECT 1 FROM main.{backup._sql_name(table)} LIMIT 1").fetchone():
            raise backup.BackupError("The upgrade created unsolicited source records.")


def _upgrade_copy(staged, snapshot, columns):
    with closing(memory.connect(staged.as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        memory.install(db)
        if not db.in_transaction:
            raise backup.BackupError("The upgrade installer did not preserve its transaction.")
        backup._foreign_keys(db)
        checks = backup.check_derived(db, repair=True)
        backup.check_derived(db, repair=False)
        _check_preservation(db, snapshot, columns)
        db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    _verify_current_archive(staged)
    backup._require_absent(*backup._sidecars(staged))
    with closing(backup._reader(staged, immutable=True)) as db:
        backup._integrity(db)
        backup._foreign_keys(db)
        _check_preservation(db, snapshot, columns)
    return checks


def _same_source(db, snapshot):
    return all(snapshot[key] == value for key, value in backup.inventory(db).items())


def _stage_upgrade(original, source, destination, snapshot_path, snapshot, report_path, output_paths):
    work = Path(tempfile.mkdtemp(prefix=".upgrade-", dir=destination.path.parent))
    staged = work / "archive.sqlite3"
    staged_report = work / "upgrade_report.json"
    report = dict(status="failed", source_schema_version=snapshot["schema_version"],
                  snapshot_sha256=snapshot["sha256"])
    try:
        columns = {name: _columns(original, name) for name in snapshot["preserved_rows"]}
        report["restore"] = backup.restore(snapshot_path, staged)
        if (report["restore"]["status"] != "verified"
                or report["restore"]["post_repair_sha256"] != backup._hash(staged)):
            raise backup.BackupError("The recovery restore drill did not verify.")
        report["checks"] = _upgrade_copy(staged, snapshot, columns)
        report["schema_version"] = SCHEMA_VERSION
        report["upgraded_sha256"] = backup._hash(staged)
        if backup.verify(snapshot_path) != snapshot or not _same_source(original, snapshot):
            raise backup.BackupError("The upgrade source or verified backup changed before publication.")
        source.assert_identity()
        destination.assert_identity()
        backup._require_absent(*output_paths)
        report["status"] = "verified"
        backup._write_json(staged_report, report)

        def publish_report():
            source.assert_identity()
            backup._link(staged_report, report_path)

        destination.publish_new(staged, after_publish=publish_report)
    except (backup.BackupError, OSError, sqlite3.Error) as exc:
        with suppress(OSError):
            backup._retract(staged_report, report_path)
            backup._sync_directory(destination.path.parent)
        report["status"] = "failed"
        report["error"] = str(exc) if isinstance(exc, backup.BackupError) else "The upgrade could not be verified."
        failure = work / "upgrade_failure.json"
        try:
            backup._write_json(failure, report)
            backup._sync_directory(work)
        except OSError:
            failure = None
        raise UpgradeFailed(report["error"], failure) from None
    with suppress(OSError):
        shutil.rmtree(work)
    return report


def migrate(source, fresh_path, *, backup_to):
    """Snapshot a reserved source, upgrade a verified clone, and publish only to a fresh path."""
    source, target, snapshot_path = map(backup._canonical, (source, fresh_path, backup_to))
    report_path = target.with_name(target.name + ".upgrade_report.json")
    output_paths = [target, *backup._sidecars(target), backup.manifest_path(target), report_path]
    if not target.parent.is_dir():
        raise backup.BackupError("Choose an existing directory for the upgraded archive.")
    backup_paths = backup._artifacts(snapshot_path)
    backup._require_distinct(source, backup_paths)
    for other in (source, snapshot_path):
        backup._require_distinct(other, [*backup._artifacts(target), report_path])
    try:
        backup._require_absent(*output_paths, *backup_paths)
    except backup.BackupError:
        raise backup.BackupError(
            "An upgrade output path is already occupied. If an upgrade was interrupted, "
            "preserve its files and retry from the original archive with unused --db and "
            "--recovery-backup paths. Open the new archive only after the upgrade succeeds."
        ) from None
    backup.preflight_create(source, snapshot_path)
    try:
        with backup.lease(source) as original, backup.lease(target) as destination:
            backup._require_absent(*output_paths)
            # A read-only guard checks that the archive opens without recovery
            # and remains open through the writable connection's close.
            with (closing(backup._reader(original.path)) as reader,
                  closing(sqlite3.connect(original.path.as_uri() + "?mode=rw", uri=True, timeout=0)) as db):
                reader.execute("BEGIN")
                reader.execute("SELECT count(*) FROM sqlite_schema").fetchone()
                no_checkpoint = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
                if no_checkpoint is not None and hasattr(db, "setconfig"):
                    db.setconfig(no_checkpoint, True)
                # Reserve the source without committing any changes to it. Even a raw SQLite
                # writer is blocked while a fresh verified copy is created and migrated.
                db.execute("BEGIN IMMEDIATE")
                db.execute("PRAGMA query_only=ON")
                _supported_source(db)
                original.assert_identity()
                snapshot = backup.create(original.path, snapshot_path)
                if not _same_source(db, snapshot):
                    raise backup.BackupError("The verified backup does not match the reserved source archive.")
                return _stage_upgrade(db, original, destination, snapshot_path, snapshot, report_path, output_paths)
    except sqlite3.Error as exc:
        if (getattr(exc, "sqlite_errorcode", 0) & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise backup.DatabaseBusy("A writer is using the archive. Stop it before trying the upgrade again.") from None
        raise backup.BackupError("SQLite could not reserve and verify the original archive.") from None
