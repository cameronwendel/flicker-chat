"""Archive identity and explicit, fresh-path agent archive provisioning.

Callers retain the archive lease. Bundle creation also requires quiesced effects
and the application writer lock. These operations never replace a live archive.
"""
import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from contextlib import closing, suppress
from pathlib import Path

from . import audit, backup, memory

IDENTITY_DDL = """CREATE TABLE agent_archive_identity(
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    archive_id TEXT NOT NULL, epoch INTEGER NOT NULL,
    schema_version INTEGER NOT NULL, nonce TEXT NOT NULL
)"""


def _digest(archive_id, epoch, schema_version, nonce):
    data = json.dumps([archive_id, epoch, schema_version, nonce], separators=(",", ":"))
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def install_identity(db):
    """Install only in a fresh or explicitly adopted copy, inside its transaction."""
    from . import runs
    db.execute(IDENTITY_DDL)
    db.execute("INSERT INTO agent_archive_identity VALUES (1, ?, 1, ?, ?)",
               (uuid.uuid4().hex, db.execute("PRAGMA user_version").fetchone()[0], uuid.uuid4().hex))
    runs.install(db)


def _claim(db):
    try:
        rows = db.execute("SELECT singleton, archive_id, epoch, schema_version, nonce "
                          "FROM agent_archive_identity").fetchall()
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if len(rows) != 1:
            raise audit.AuditError("Archive identity is missing or ambiguous.")
        singleton, archive_id, epoch, schema, nonce = rows[0]
        if (singleton != 1 or type(nonce) is not str or len(nonce) != 32
                or any(c not in "0123456789abcdef" for c in nonce)
                or type(schema) is not int or schema != version):
            raise audit.AuditError("Archive identity is invalid.")
        return audit.ArchiveAssociation(archive_id, epoch, schema,
                                        _digest(archive_id, epoch, schema, nonce))
    except (sqlite3.Error, ValueError, TypeError):
        raise audit.AuditError("Archive identity could not be read.") from None


def association(admission):
    admission.assert_identity()
    with closing(memory.connect(admission.path.as_uri() + "?mode=ro", uri=True)) as db:
        claim = _claim(db)
    admission.assert_identity()
    return claim


class _Source:
    def __init__(self, admission):
        self.admission = admission

    def association(self):
        return association(self.admission)


def _audit_path(path):
    return path.with_name(path.name + ".audit.sqlite3")


def _audit_files(path):
    log = audit.AuditLog(_audit_path(path))
    return [log.path, log.head, log.intent, log.lock,
            *backup._sidecars(log.path)]


def _provision_log(path, claim):
    """Provision only a new store, never recreate a missing anchor."""
    backup._require_absent(*_audit_files(path))
    with tempfile.TemporaryDirectory(prefix=".audit-init-", dir=path.parent) as work:
        log = audit.AuditLog(Path(work) / "audit.sqlite3")
        log.path.touch(mode=0o600, exist_ok=False)
        log.bootstrap()
        log.bind_archive(claim)
        log.assert_association(claim)
        _publish_log(log, path)


def _publish_log(log, path):
    target = audit.AuditLog(_audit_path(path))
    backup._require_absent(*_audit_files(path))
    linked = []
    try:
        for src, dest in ((log.head, target.head), (log.path, target.path)):
            backup._link(src, dest)
            linked.append((src, dest))
        backup._sync_directory(path.parent)
        # Remove staging aliases before using AuditLog, which rejects hard links.
        for src, _ in linked:
            src.unlink()
        backup._sync_directory(path.parent)
    except Exception:
        for src, dest in reversed(linked):
            if src.exists():
                backup._retract(src, dest)
        raise


def publish_fresh(admission, staged):
    """Only a freshly staged database can receive its first audit anchor."""
    with closing(memory.connect(staged.as_uri() + "?mode=ro", uri=True)) as db:
        _provision_log(staged, _claim(db))
    _publish_pair(admission, staged)


def startup(admission):
    """Verify the existing pair on every start. Never recreate an anchor."""
    claim = association(admission)
    log = audit.AuditLog(_audit_path(admission.path))
    # Check existence before AuditLog creates its lock, and never bootstrap here.
    for path in (log.path, log.head):
        backup._identity(path)
    log.assert_startup_association(_Source(admission))
    admission.assert_identity()
    return log, claim


def backup_bundle(admission, destination_dir, *, writer):
    """Create a new private bundle. Caller must quiesce all dispatched effects."""
    destination = backup._canonical(destination_dir)
    if destination.exists():
        raise backup.BackupError("Choose an unused bundle directory.")
    with writer:
        log, claim = startup(admission)
        # Serialize audit transitions throughout the snapshot and anchor copy.
        with log._locked():
            with log._transaction() as db:
                state, _ = log._reconcile(db)
                log._gate(state, claim)
            destination.mkdir(mode=0o700)
            try:
                backup.create(admission.path, destination / "archive.sqlite3")
                out = destination / "audit.sqlite3"
                out.touch(mode=0o600, exist_ok=False)
                with closing(sqlite3.connect(log.path.as_uri() + "?mode=ro", uri=True)) as src:
                    with closing(sqlite3.connect(out)) as dst:
                        src.backup(dst)
                backup._durable(out)
                with backup._read_file(log.head) as stream:
                    head = stream.read()
                head_path = audit.AuditLog(out).head
                fd = os.open(head_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | backup._OPEN_FLAGS, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(head)
                    stream.flush()
                    os.fsync(stream.fileno())
                audit.AuditLog(out).assert_association(claim)
                names = ("archive.sqlite3", "archive.sqlite3.manifest.json",
                         "audit.sqlite3", "audit.sqlite3.audit.head")
                manifest = {"format": 1, "files": {name: backup._hash(destination / name) for name in names}}
                backup._write_json(destination / "bundle.json", manifest)
                backup._sync_directory(destination)
                backup._sync_directory(destination.parent)
                return manifest
            except Exception:
                # Incomplete directories lack a valid manifest and are never accepted.
                raise


def _verify_bundle(source):
    names = ("archive.sqlite3", "archive.sqlite3.manifest.json",
             "audit.sqlite3", "audit.sqlite3.audit.head")
    for name in (*names, "bundle.json"):
        backup._identity(source / name)
    with backup._read_file(source / "bundle.json") as stream:
        content = stream.read(16_385)
    if len(content) > 16_384:
        raise backup.BackupError("The agent bundle manifest exceeds its size limit.")
    try:
        manifest = json.loads(content)
    except (ValueError, UnicodeError):
        raise backup.BackupError("The agent bundle manifest is invalid.") from None
    if (not isinstance(manifest, dict) or manifest.get("format") != 1
            or manifest.get("files") != {name: backup._hash(source / name) for name in names}):
        raise backup.BackupError("The agent bundle did not verify.")
    backup.verify(source / "archive.sqlite3")
    return manifest


def _publish_pair(admission, staged):
    """Publish sidecars first, archive last. Interrupted publication fails closed."""
    backup._require_absent(admission.path, *_audit_files(admission.path))
    log = audit.AuditLog(_audit_path(staged))
    target = audit.AuditLog(_audit_path(admission.path))
    sources = [(log.head, target.head), (log.path, target.path)]
    linked = []
    try:
        for src, dest in sources:
            backup._link(src, dest)
            linked.append((src, dest))
        backup._sync_directory(admission.path.parent)
        # Remove staging aliases only after archive publication succeeds.
        admission.publish_new(staged)
    except Exception:
        for src, dest in reversed(linked):
            backup._retract(src, dest)
        raise
    for src, _ in linked:
        src.unlink()
    backup._sync_directory(admission.path.parent)


def restore_bundle(source_dir, fresh_path):
    """Restore a verified bundle to a fresh archive generation."""
    from .__main__ import _verify_current_archive
    source = Path(source_dir).resolve()
    manifest = _verify_bundle(source)
    destination = backup._canonical(fresh_path)
    with backup.lease(destination) as admission:
        backup._require_absent(destination, *_audit_files(destination))
        with tempfile.TemporaryDirectory(prefix=".agent-restore-", dir=destination.parent) as work:
            staged = Path(work) / "archive.sqlite3"
            backup.restore(source / "archive.sqlite3", staged)
            with closing(memory.connect(staged)) as db, db:
                old = _claim(db)
                db.execute("UPDATE agent_archive_identity SET epoch=epoch+1, nonce=? WHERE singleton=1",
                           (uuid.uuid4().hex,))
                new = _claim(db)
            _verify_current_archive(staged, agent_mode=True)
            log = audit.AuditLog(_audit_path(staged))
            for src, dest in ((source / "audit.sqlite3", log.path),
                              (source / "audit.sqlite3.audit.head", log.head)):
                backup._copy_snapshot(src, dest)
                os.chmod(dest, 0o600)
                backup._durable(dest)
            log.assert_association(old)
            log.rebind_archive(new)
            log.assert_association(new)
            if _verify_bundle(source) != manifest:
                raise backup.BackupError("The source bundle changed during restore.")
            _publish_pair(admission, staged)
        return new


def adopt_archive(source, fresh_path, *, recovery_backup):
    """Copy a verified chat archive. Stop older non-cooperating writers first."""
    from .__main__ import _verify_current_archive
    source = backup._canonical(source)
    destination = backup._canonical(fresh_path)
    recovery = backup._canonical(recovery_backup)
    backup._require_distinct(source, [*backup._artifacts(destination),
                                      *_audit_files(destination), *backup._artifacts(recovery)])
    backup._require_distinct(destination, backup._artifacts(recovery))
    if (destination.parent.samefile(recovery.parent)
            and backup._name_identity(recovery) in
            {backup._name_identity(p) for p in _audit_files(destination)}):
        raise backup.BackupError("The recovery backup overlaps the agent audit store.")
    with backup.lease(source) as original, backup.lease(destination) as admission:
        original.assert_identity()
        _verify_current_archive(source)
        backup._require_absent(destination, *_audit_files(destination))
        backup.create(source, recovery)
        original.assert_identity()
        with tempfile.TemporaryDirectory(prefix=".agent-adopt-", dir=destination.parent) as work:
            staged = Path(work) / "archive.sqlite3"
            backup.restore(recovery, staged)
            with closing(memory.connect(staged)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                install_identity(db)
                claim = _claim(db)
            _verify_current_archive(staged, agent_mode=True)
            _provision_log(staged, claim)
            # Legacy processes do not honor the lease. Detect changes observed
            # since the snapshot; operators must still stop those processes.
            with closing(backup._reader(source)) as db:
                db.execute("BEGIN")
                current = backup.inventory(db)
            snapshot = backup.verify(recovery)
            if any(snapshot[key] != value for key, value in current.items()):
                raise backup.BackupError("The chat archive changed during adoption.")
            original.assert_identity()
            _publish_pair(admission, staged)
        return claim
