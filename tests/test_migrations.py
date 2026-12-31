import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from flicker_chat import __main__ as app, backup, memory
from tests.test_backup import make_archive


class MigrationAdmissionTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()

    def test_fresh_claim_has_private_permissions_and_checks_identity(self):
        path = self.root / "fresh.sqlite3"
        with backup.lease(path) as admission:
            admission.claim_new()
            admission.assert_identity()
            self.assertEqual(0o600, path.stat().st_mode & 0o777)
            with self.assertRaisesRegex(backup.BackupError, "unused"):
                admission.claim_new()
            path.rename(self.root / "old.sqlite3")
            path.touch()
            with self.assertRaisesRegex(backup.BackupError, "changed"):
                admission.assert_identity()

    def test_process_lease_contends_across_canonical_parent_alias(self):
        real = self.root / "real"
        real.mkdir()
        link = self.root / "directory-alias"
        link.symlink_to(real, target_is_directory=True)
        code = """
import sys
from flicker_chat import backup
try:
    with backup.lease(sys.argv[1]):
        pass
except backup.DatabaseBusy:
    sys.exit(23)
"""
        command = [sys.executable, "-c", code, str(link / "database.sqlite3")]
        with backup.lease(real / "database.sqlite3"):
            second = subprocess.run(command, capture_output=True, text=True, timeout=5)
            self.assertEqual(23, second.returncode, second.stderr)
        second = subprocess.run(command, capture_output=True, text=True, timeout=5)
        self.assertEqual(0, second.returncode, second.stderr)

    def test_lease_rejects_database_hardlink_and_symlink(self):
        path = self.root / "live.sqlite3"
        make_archive(path)
        alias = self.root / "alias.sqlite3"
        alias.symlink_to(path)
        with self.assertRaisesRegex(backup.BackupError, "no aliases"), backup.lease(alias):
            self.fail("a symbolic link was admitted")
        hardlink = self.root / "hard-link.sqlite3"
        os.link(path, hardlink)
        with self.assertRaisesRegex(backup.BackupError, "no aliases"), backup.lease(path):
            self.fail("a hard-linked database was admitted")

    def test_writer_is_blocked_between_snapshot_and_schema_commit(self):
        # The raw writer deliberately bypasses the Flicker Chat process lease.
        code = """
import sqlite3, sys
with sqlite3.connect(sys.argv[1], timeout=0) as db:
    try:
        db.execute("INSERT INTO threads(id,title) VALUES ('new', 'Competing writer')")
    except sqlite3.OperationalError as exc:
        sys.exit(24 if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY else 1)
"""
        for journal in ("DELETE", "WAL"):
            with self.subTest(journal=journal):
                path = self.root / f"{journal}.sqlite3"
                make_archive(path, journal=journal)
                snapshot = self.root / f"{journal}.backup"
                target = self.root / journal / "fresh.sqlite3"
                target.parent.mkdir()
                command = [sys.executable, "-c", code, str(path)]
                with backup.lease(path) as adm, closing(memory.connect(path)) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    backup.create(path, snapshot)
                    self.assertEqual(24, subprocess.run(command, timeout=5).returncode)
                    backup.restore(snapshot, target)
                    self.assertEqual(24, subprocess.run(command, timeout=5).returncode)
                    adm.assert_identity()
                    db.execute("CREATE INDEX fixture_change ON threads(title)")
                    db.execute(f"PRAGMA user_version={app.SCHEMA_VERSION+1}")
                self.assertEqual(0, subprocess.run(command, timeout=5).returncode)
                with closing(memory.connect(path)) as db, closing(memory.connect(target)) as old:
                    self.assertEqual(app.SCHEMA_VERSION+1, db.execute("PRAGMA user_version").fetchone()[0])
                    self.assertEqual(app.SCHEMA_VERSION, old.execute("PRAGMA user_version").fetchone()[0])
                    self.assertIsNone(old.execute("SELECT id FROM threads WHERE id='new'").fetchone())
                    self.assertEqual(5, old.execute("SELECT count(*) FROM turns").fetchone()[0])

    def test_injected_failure_rolls_back_schema_during_reserved_transaction(self):
        path = self.root / "legacy.sqlite3"
        make_archive(path)
        snapshot = self.root / "snapshot.sqlite3"
        with self.assertRaisesRegex(RuntimeError, "fault"), backup.lease(path):
            with closing(memory.connect(path)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                backup.create(path, snapshot)
                db.execute("CREATE INDEX interrupted_upgrade ON threads(title)")
                db.execute(f"PRAGMA user_version={app.SCHEMA_VERSION+1}")
                raise RuntimeError("injected fault")
        with closing(memory.connect(path)) as db:
            self.assertEqual(app.SCHEMA_VERSION, db.execute("PRAGMA user_version").fetchone()[0])
            self.assertIsNone(db.execute("SELECT * FROM sqlite_schema WHERE name='interrupted_upgrade'").fetchone())
        self.assertEqual(app.SCHEMA_VERSION, backup.verify(snapshot)["schema_version"])

    def test_busy_lease_message_names_flicker_chat_and_flicker_chat(self):
        path = self.root / "live.sqlite3"
        make_archive(path)
        with backup.lease(path):
            with self.assertRaises(backup.DatabaseBusy) as busy:
                with backup.lease(path):
                    self.fail("a second lease was admitted")
        self.assertEqual(
            "This archive is already open in another Flicker Chat process.",
            str(busy.exception),
        )

    def test_replaced_lock_file_is_a_stale_identity_and_refuses_claim(self):
        """A legacy holder whose lock file was replaced is detected on reuse."""
        path = self.root / "fresh.sqlite3"
        lock = path.with_name(path.name + ".lock")
        with backup.lease(path) as admission:
            lock.unlink()
            lock.write_bytes(b"replacement lock")
            os.chmod(lock, 0o600)
            with self.assertRaisesRegex(backup.BackupError, "changed during admission"):
                admission.assert_identity()
            with self.assertRaisesRegex(backup.BackupError, "changed during admission"):
                admission.claim_new()
            self.assertFalse(path.exists())
        with backup.lease(path) as admission:
            admission.claim_new()
            admission.assert_identity()
            self.assertEqual(0o600, path.stat().st_mode & 0o777)
