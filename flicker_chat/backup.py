"""Offline SQLite snapshots, verified restore, and per-archive admission."""

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import struct
import tempfile
import time
from contextlib import closing, contextmanager, suppress
from itertools import zip_longest
from pathlib import Path
from unicodedata import normalize

from . import archive, memory, recall, semantic

_FORMAT = 1
_SIDECARS = ("-journal", "-wal", "-shm")
_OPEN_FLAGS = os.O_NOFOLLOW | os.O_CLOEXEC
_DERIVED = {"recall_pairs", "recall_meta"}
_FTS_SHADOW_SUFFIXES = ("_data", "_idx", "_content", "_docsize", "_config")
_FTS_DEFINITIONS = {
    "archive_fts": ("createvirtualtablearchive_ftsusingfts5(user,assistant,content='turns',"
                    "content_rowid='id',tokenize='unicode61remove_diacritics2')"),
    "recall": ('createvirtualtablerecallusingfts5(scope,slot,user_terms,assistant_terms,'
               'turn_idunindexed,questionunindexed,answerunindexed,tokenize="unicode61tokenchars\'-_\'")'),
}


class BackupError(RuntimeError):
    """Backup or restore could not be verified."""


class BackupRequired(BackupError):
    """An existing archive needs a verified upgrade path."""


class DatabaseBusy(BackupError):
    """An archive is already open by another process."""


class RestoreFailed(BackupError):
    """Restore validation failed and the proposed archive was not placed live."""

    def __init__(self, message, report_path):
        super().__init__(message)
        self.report_path = report_path


def _canonical(path):
    path = Path(path)
    if not path.name or path.name == "..":
        raise BackupError("Choose a database file path.")
    return path.parent.resolve() / path.name


def _identity(path, *, required=True):
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        if required:
            raise BackupError("The required database or manifest file is missing.") from None
        return None
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise BackupError("Database files must be regular files with no aliases.")
    return metadata.st_dev, metadata.st_ino


def _siblings(path, suffixes):
    return [path.with_name(path.name + suffix) for suffix in suffixes]


def _sidecars(path):
    return _siblings(path, _SIDECARS)


def _artifacts(path):
    return [path, *_siblings(path, (*_SIDECARS, ".lock", ".manifest.json"))]


def _name_identity(path):
    # macOS filesystems can alias case and canonically equivalent Unicode names.
    return normalize("NFD", path.name).casefold()


def _require_distinct(source, destinations):
    names = {_name_identity(path) for path in _artifacts(source)}
    for path in destinations:
        if (_name_identity(path) in names
                and (path.parent == source.parent or path.parent.samefile(source.parent))):
            raise BackupError("The destination overlaps the source archive or a reserved sidecar.")


class DatabaseLease:
    def __init__(self, path, lock_path, lock_identity):
        self.path = path
        self._lock_path = lock_path
        self._lock_identity = lock_identity
        self._db_identity = _identity(path, required=False)

    def assert_identity(self):
        if (_identity(self._lock_path) != self._lock_identity
                or _identity(self.path, required=False) != self._db_identity):
            raise BackupError("The archive or its lock changed during admission.")
        for sidecar in _sidecars(self.path):
            _identity(sidecar, required=False)

    def claim_new(self):
        """Reserve a previously absent database name with private permissions."""
        self.assert_identity()
        if self._db_identity is not None:
            raise BackupError("Choose an unused database path.")
        _require_absent(*_sidecars(self.path))
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _OPEN_FLAGS, 0o600)
        try:
            metadata = os.fstat(fd)
            self._db_identity = metadata.st_dev, metadata.st_ino
            os.fsync(fd)
            _sync_directory(self.path.parent)
        finally:
            os.close(fd)

    def publish_new(self, staged, *, after_publish=None):
        """Publish an already initialized private database at this unused path."""
        self.assert_identity()
        if self._db_identity is not None:
            raise BackupError("Choose an unused database path.")
        _require_absent(*_sidecars(self.path), *_sidecars(staged))
        identity = _identity(staged)
        with _read_file(staged) as owned:
            os.fsync(owned.fileno())
            _link(staged, self.path)
            try:
                _sync_directory(self.path.parent)
                if after_publish is not None:
                    after_publish()
                    _sync_directory(self.path.parent)
                # Recheck reserved names after linking so a name appearing
                # during publication fails it (and the database below is
                # retracted) instead of riding beside a verified archive
                # that later verification would refuse. This narrows, but
                # does not eliminate, the same-user check-then-act window:
                # a reserved name created after this check passes could
                # still appear. There is no atomic multi-name publish;
                # that residual is accepted.
                _require_absent(*_sidecars(self.path), manifest_path(self.path))
                staged.unlink()
                self._db_identity = identity
                self.assert_identity()
            except (BackupError, OSError):
                self._db_identity = None
                try:
                    _retract_open_file(self.path, owned)
                    _sync_directory(self.path.parent)
                except OSError:
                    raise BackupError("Archive output cleanup could not finish after publication failed.") from None
                raise


@contextmanager
def lease(path):
    """Retain the cooperative per-database lock until all users have stopped."""
    try:
        import fcntl
    except ImportError:
        raise BackupError("Archive locking is unavailable on this platform.") from None
    path = _canonical(path)
    lock_path, = _siblings(path, (".lock",))
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NONBLOCK | _OPEN_FLAGS, 0o600)
    except OSError:
        raise BackupError("Cannot safely open the archive lock.") from None
    try:
        metadata = os.fstat(fd)
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1
                or stat.S_IMODE(metadata.st_mode) & 0o077):
            raise BackupError("The archive lock must be a private regular file.")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DatabaseBusy("This archive is already open in another Flicker Chat process.") from None
        admission = DatabaseLease(path, lock_path, (metadata.st_dev, metadata.st_ino))
        admission.assert_identity()
        yield admission
    finally:
        os.close(fd)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | _OPEN_FLAGS)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _require_absent(*paths):
    for path in paths:
        if os.path.lexists(path):
            raise BackupError("Choose an unused destination with no database sidecars.")


def _reader(path, *, immutable=False):
    uri = path.as_uri() + "?mode=ro"
    if immutable:
        uri += "&immutable=1"
    return sqlite3.connect(uri, uri=True, timeout=0)


def _integrity(db):
    if [tuple(row) for row in db.execute("PRAGMA main.integrity_check")] != [("ok",)]:
        raise BackupError("SQLite integrity check failed.")


def _foreign_keys(db):
    if db.execute("PRAGMA main.foreign_key_check").fetchone():
        raise BackupError("SQLite foreign key check failed.")


def _sql_name(name):
    return '"' + name.replace('"', '""') + '"'


def _encode(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"),
                      default=lambda blob: {"blob": blob.hex()}).encode()


def _row_digest(db, table):
    digest = hashlib.sha256()
    name = _sql_name(table)
    columns = [row[1] for row in db.execute(f"PRAGMA main.table_info({name})")]
    order = ", ".join(_sql_name(column) + " COLLATE BINARY" for column in columns)
    for row in db.execute(f"SELECT * FROM main.{name} ORDER BY {order}"):
        digest.update(_encode(tuple(row)) + b"\n")
    return digest.hexdigest()


def inventory(db):
    """Record schema, embedding spaces and row digests of preserved tables."""
    schema = [list(row) for row in db.execute("""
        SELECT type, name, tbl_name, sql FROM main.sqlite_schema ORDER BY type, name
    """)]
    tables = sorted(row[1] for row in schema if row[0] == "table")
    if not {"threads", "turns"}.issubset(tables):
        raise BackupError("The snapshot does not contain a Flicker Chat archive.")
    columns = {row[1] for row in db.execute("PRAGMA main.table_info(turns)")}
    if not {"id", "thread", "seq", "user", "assistant", "mode"}.issubset(columns):
        raise BackupError("The archive turn schema is unrecognized.")
    table_kinds = {row[1]: row[2] for row in db.execute("PRAGMA main.table_list")}
    if table_kinds:
        ordinary = {name for name, kind in table_kinds.items() if kind == "table"}
    else:
        # Older SQLite builds ignore table_list. Exclude the two known FTS5
        # shadow layouts, and retain the digest of every other ordinary table.
        shadow = {index + suffix for index in _FTS_DEFINITIONS for suffix in _FTS_SHADOW_SUFFIXES
                  if index in tables}
        ordinary = {name for kind, name, _, sql in schema if kind == "table" and sql
                    and not sql.lower().startswith("create virtual table")} - shadow
    preserved = {name for name in ordinary - _DERIVED if not name.startswith("sqlite_")}
    if not {"threads", "turns"}.issubset(preserved):
        raise BackupError("Cannot verify the source tables as ordinary archive tables.")
    vectors = ([list(row) for row in db.execute("SELECT space, dimensions FROM vector_spaces ORDER BY space")]
               if "vector_spaces" in tables else [])
    jobs = ([row[0] for row in db.execute("SELECT DISTINCT space FROM vector_jobs ORDER BY space")]
            if "vector_jobs" in tables else [])
    return dict(schema_version=db.execute("PRAGMA main.user_version").fetchone()[0],
                schema_sha256=hashlib.sha256(_encode(schema)).hexdigest(), tables=tables,
                vector_fingerprints=vectors, vector_job_fingerprints=jobs,
                preserved_rows={name: _row_digest(db, name) for name in sorted(preserved)})


def _read_file(path):
    return os.fdopen(os.open(path, os.O_RDONLY | _OPEN_FLAGS), "rb")


def _hash(path):
    with _read_file(path) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, data):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _OPEN_FLAGS, 0o600), "wb") as out:
        out.write(_encode(data) + b"\n")
        out.flush()
        os.fsync(out.fileno())


def _durable(path):
    with _read_file(path) as stream:
        os.fsync(stream.fileno())


def _link(staged, destination):
    try:
        os.link(staged, destination, follow_symlinks=False)
    except FileExistsError:
        raise BackupError("The destination was occupied before publication.") from None


def _retract(staged, destination):
    with suppress(FileNotFoundError):
        if os.path.samestat(staged.lstat(), destination.lstat()):
            destination.unlink()


def _retract_open_file(path, owned):
    with suppress(FileNotFoundError):
        if os.path.samestat(path.lstat(), os.fstat(owned.fileno())):
            path.unlink()


def manifest_path(path):
    return _canonical(path).with_name(Path(path).name + ".manifest.json")


def preflight_create(db_path, dest):
    """Refuse invalid backup paths before a caller creates an admission lock."""
    _preflight_source(_canonical(db_path), _canonical(dest))


def _preflight_source(source, destination):
    identity = _identity(source)
    if not destination.parent.is_dir():
        raise BackupError("Choose an existing directory for the backup snapshot.")
    _require_distinct(source, _artifacts(destination))
    _require_absent(*_artifacts(destination))
    for sidecar in _sidecars(source):
        _identity(sidecar, required=False)
    return identity


def create(db_path, dest):
    """Write a private standalone online snapshot and verify its manifest."""
    source, destination = _canonical(db_path), _canonical(dest)
    manifest = manifest_path(destination)
    destinations = _artifacts(destination)
    source_identity = _preflight_source(source, destination)
    deadline = time.monotonic() + 30

    def progress(status, remaining, total):
        if status != sqlite3.SQLITE_DONE and time.monotonic() >= deadline:
            raise DatabaseBusy("SQLite could not finish the archive snapshot within 30 seconds.")

    try:
        with tempfile.TemporaryDirectory(prefix=".backup-", dir=destination.parent) as work:
            snapshot, metadata = Path(work) / "snapshot", Path(work) / "manifest"
            fd = os.open(snapshot, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _OPEN_FLAGS, 0o600)
            os.close(fd)
            with closing(_reader(source)) as reader, closing(sqlite3.connect(snapshot)) as copy:
                reader.backup(copy, pages=256, progress=progress, sleep=0.05)
                if copy.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                    raise BackupError("Could not make the archive snapshot standalone.")
            if _identity(source) != source_identity:
                raise BackupError("The source archive changed identity during backup.")
            _require_absent(*_sidecars(snapshot))
            _durable(snapshot)
            with closing(_reader(snapshot, immutable=True)) as copy:
                _integrity(copy)
                record = inventory(copy)
            record.update(format=_FORMAT, encrypted=False, sha256=_hash(snapshot))
            _write_json(metadata, record)
            _require_absent(*destinations)
            # Keep both file descriptors alive through final verification. On
            # failure an external replacement cannot reuse either owned inode.
            with _read_file(snapshot) as owned_snapshot, _read_file(metadata) as owned_manifest:
                try:
                    _link(snapshot, destination)
                    _link(metadata, manifest)
                    _sync_directory(destination.parent)
                    snapshot.unlink()
                    metadata.unlink()
                    return verify(destination)
                except (BackupError, OSError):
                    try:
                        _retract_open_file(manifest, owned_manifest)
                        _retract_open_file(destination, owned_snapshot)
                        _sync_directory(destination.parent)
                    except OSError:
                        raise BackupError("Backup output cleanup could not finish after publication failed.") from None
                    raise
    except (OSError, sqlite3.Error):
        raise BackupError("Could not create or verify the archive snapshot.") from None


def verify(path):
    """Read the standalone snapshot and confirm its hash and inventory."""
    path = _canonical(path)
    manifest = manifest_path(path)
    identity = _identity(path)
    _identity(manifest)
    _require_absent(*_sidecars(path))
    try:
        with _read_file(manifest) as stream:
            record = json.load(stream)
        if (not isinstance(record, dict) or record.get("format") != _FORMAT
                or record.get("encrypted") is not False or record.get("sha256") != _hash(path)):
            raise BackupError("The backup manifest or snapshot hash did not verify.")
        with closing(_reader(path, immutable=True)) as db:
            _integrity(db)
            expected = inventory(db)
        if (any(record.get(key) != value for key, value in expected.items())
                or _identity(path) != identity or record["sha256"] != _hash(path)):
            raise BackupError("The backup archive inventory did not verify.")
    except (OSError, sqlite3.Error, ValueError, RecursionError):
        raise BackupError("The backup manifest or SQLite snapshot is unreadable.") from None
    return record


def _fts_check(db, table):
    try:
        db.execute(f"INSERT INTO {table}({table},rank) VALUES ('integrity-check',1)")
    except sqlite3.DatabaseError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_CORRUPT_VTAB:
            raise
        return False
    return True


def _cooled_rows(db):
    return db.execute("""
        SELECT t.thread, t.id, t.user, t.assistant FROM turns t
        JOIN (SELECT thread, max(seq) - ? AS through FROM turns GROUP BY thread) c
          ON c.thread=t.thread AND t.seq<=c.through
        ORDER BY t.id
    """, (memory.HOT,))


def _lexical_matches(db):
    expected = _cooled_rows(db)
    stored = db.execute("""
        SELECT thread, turn_id, question, answer, user_terms, assistant_terms, slot, scope
        FROM recall LEFT JOIN turns ON turns.id=recall.turn_id ORDER BY recall.turn_id
    """)
    count = 0
    for source, item in zip_longest(expected, stored):
        if source is None or item is None:
            return False
        thread, turn_id, user, assistant = source
        lexical = (thread, turn_id, user, assistant, " ".join(recall._words(user, expand=True)),
                   " ".join(recall._words(assistant, expand=True)), f"i{turn_id}", recall._scope(thread))
        if tuple(item) != lexical:
            return False
        pair = db.execute("SELECT question, answer, speaker FROM recall_pairs WHERE scope=? AND turn_id=?",
                          (recall._scope(thread), turn_id)).fetchone()
        if pair is None or tuple(pair) != recall._pair(user, assistant):
            return False
        count += 1
    return db.execute("SELECT count(*) FROM recall_pairs").fetchone()[0] == count


def _check_vectors(db, objects):
    if "embeddings" in objects:
        # V1 stored float64 embeddings in a separate table with no fingerprint.
        # Preserve these rows without admitting them to a current vector space.
        for turn_id, blob in db.execute("""
            SELECT t.id, e.vector FROM embeddings e LEFT JOIN turns t ON t.id=e.turn_id
        """):
            if (turn_id is None or not isinstance(blob, bytes) or len(blob) % 8
                    or not 8 <= len(blob) <= 8192 * 8
                    or not all(math.isfinite(value) for value, in struct.iter_unpack("<d", blob))):
                raise BackupError("A legacy embedding does not match its stored format or source turn.")
    if "vector_spaces" in objects:
        for fingerprint, dimensions in db.execute("SELECT space, dimensions FROM vector_spaces"):
            if (not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
                    or type(dimensions) is not int or not 1 <= dimensions <= 8192):
                raise BackupError("The restored vector space inventory is inconsistent.")
    if "vector_data" in objects:
        for user, assistant, digest, blob, dimensions in db.execute("""
            SELECT t.user, t.assistant, v.source_hash, v.vector, s.dimensions FROM vector_data v
            LEFT JOIN turns t ON t.thread=v.thread AND t.id=v.turn_id
            LEFT JOIN vector_spaces s ON s.space=v.space
        """):
            if (user is None or assistant is None or dimensions is None or not isinstance(blob, bytes)
                    or digest != semantic._source_hash(dict(user=user, assistant=assistant))
                    or len(blob) != dimensions * 4):
                raise BackupError("A restored vector does not match its source or dimensions.")
            if not all(math.isfinite(value) for value, in struct.iter_unpack("<f", blob)):
                raise BackupError("A restored vector contains a non-finite value.")
    if "vector_jobs" in objects:
        for fingerprint, through, done, attempts, retry_at, token in db.execute("""
            SELECT space, through_seq, done_seq, attempts, retry_at, token FROM vector_jobs
        """):
            if (not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
                    or any(type(x) is not int for x in (through, done, attempts))
                    or not 0 <= done <= through or attempts < 0
                    or type(retry_at) not in (int, float) or not math.isfinite(retry_at)
                    or not isinstance(token, bytes) or len(token) != 16):
                raise BackupError("A restored vector job is inconsistent.")


def check_derived(db, *, repair, checks=None):
    """Validate derived data in a writable transaction owned by the caller."""
    if not db.in_transaction:
        raise BackupError("Restore checks require a caller-owned transaction.")
    checks = {} if checks is None else checks
    objects = dict(db.execute("SELECT name, sql FROM main.sqlite_schema WHERE type='table'"))
    for index, definition in _FTS_DEFINITIONS.items():
        if index in objects and re.sub(r"\s+", "", objects[index].lower()) != definition:
            raise BackupError(f"{index} does not have the supported source-linked schema.")
    if "archive_fts" not in objects:
        checks["archive_fts"] = "absent"
    elif archive.check(db):
        checks["archive_fts"] = "verified"
    elif repair and archive.check(db, repair=True):
        checks["archive_fts"] = "rebuilt"
    else:
        raise BackupError("Archive FTS validation or repair failed.")
    if "recall" not in objects:
        checks["lexical"] = "absent"
    else:
        token_version = (db.execute("SELECT value FROM recall_meta WHERE key='token_version'").fetchone()
                         if "recall_meta" in objects else None)
        lex_current = (token_version and token_version[0] == "3" and "recall_pairs" in objects)
        valid_fts = _fts_check(db, "recall")
        if lex_current and (not valid_fts or not _lexical_matches(db)):
            if not repair or not valid_fts:
                raise BackupError("Lexical FTS validation failed.")
            db.execute("DELETE FROM recall")
            db.execute("DELETE FROM recall_pairs")
            for row in _cooled_rows(db):
                recall.index_turn(db, *row)
            if not _fts_check(db, "recall") or not _lexical_matches(db):
                raise BackupError("Lexical FTS repair failed.")
            checks["lexical"] = "rebuilt"
        elif valid_fts:
            checks["lexical"] = "verified" if lex_current else "legacy index structure verified"
        else:
            raise BackupError("Lexical FTS validation failed.")
    _check_vectors(db, objects)
    if "embeddings" in objects:
        checks["legacy_embeddings"] = "verified and preserved outside current vector spaces"
    checks["vectors_and_jobs"] = ("verified" if any(name in objects for name in
                                  ("vector_spaces", "vector_data", "vector_jobs")) else "absent")
    return checks


def _copy_snapshot(source, output):
    with _read_file(source) as data, os.fdopen(
            os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _OPEN_FLAGS, 0o600), "wb") as copy:
        shutil.copyfileobj(data, copy, length=1024 * 1024)
        copy.flush()
        os.fsync(copy.fileno())


def restore(source, fresh_path):
    """Verify a backup, repair only the new copy, and publish it without clobbering."""
    source, target = _canonical(source), _canonical(fresh_path)
    report_path = target.parent / "restore_report.json"
    if _name_identity(target) == _name_identity(report_path):
        raise BackupError("The restore database and its report must have different names.")
    _require_distinct(source, [*_artifacts(target), report_path])
    destinations = [target, *_sidecars(target), manifest_path(target), report_path]
    _require_absent(*destinations)
    record = verify(source)
    with lease(target) as admission:
        _require_absent(*destinations)
        return _restore_verified(source, admission, record, report_path, destinations)


def _restore_verified(source, admission, record, report_path, destinations):
    target = admission.path
    work = Path(tempfile.mkdtemp(prefix=".restore-", dir=target.parent))
    copy = work / "copy.sqlite3"
    report = dict(status="failed", pre_repair_sha256=None, post_repair_sha256=None,
                  checks={"backup": "verified"})
    staged_report = work / "report"
    try:
        _copy_snapshot(source, copy)
        report["pre_repair_sha256"] = _hash(copy)
        if report["pre_repair_sha256"] != record["sha256"]:
            raise BackupError("The backup snapshot changed during the restore copy.")
        with closing(memory.connect(copy)) as db:
            if db.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise BackupError("Could not make the restored archive standalone.")
            with db:
                db.execute("BEGIN IMMEDIATE")
                _foreign_keys(db)
                report["checks"]["foreign_keys_before"] = "verified"
                check_derived(db, repair=True, checks=report["checks"])
        _require_absent(*_sidecars(copy))
        _durable(copy)
        report["post_repair_sha256"] = _hash(copy)
        with closing(_reader(copy, immutable=True)) as db:
            _integrity(db)
            report["checks"]["integrity_after"] = "verified"
            _foreign_keys(db)
            report["checks"]["foreign_keys_after"] = "verified"
            if any(record[name] != value for name, value in inventory(db).items()):
                raise BackupError("Restored schema, vector fingerprints or source rows changed during repair.")
            report["checks"]["inventory_after"] = "verified"
        if verify(source) != record:
            raise BackupError("The original backup changed during restore.")
        report["status"] = "verified"
        _require_absent(*destinations)
        admission.assert_identity()
        _write_json(staged_report, report)
        admission.publish_new(copy, after_publish=lambda: _link(staged_report, report_path))
    except Exception as exc:
        with suppress(OSError):
            _retract(copy, target)
            _retract(staged_report, report_path)
        report["status"] = "failed"
        report["error"] = str(exc) if isinstance(exc, BackupError) else "Restore verification could not finish."
        if copy.exists():
            report["isolated_copy"] = str(copy.relative_to(target.parent))
        failure = work / "failure"
        try:
            _write_json(failure, report)
            _link(failure, report_path)
            failure.unlink()
            _sync_directory(target.parent)
        except (BackupError, OSError):
            report_path = failure if failure.exists() else None
        raise RestoreFailed(report["error"], report_path) from None
    else:
        shutil.rmtree(work)
        return report
