"""Synthetic archive lifecycle tests. No user archives or network."""
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from flicker_chat import audit, backup, runtime_startup as runtime
from flicker_chat.__main__ import initialize


class RuntimeStartupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "agent.sqlite3"
        initialize(self.path, agent_mode=True)

    def provision(self):
        with backup.lease(self.path) as admission:
            return runtime.startup(admission)[1]

    def test_restart_requires_exact_anchor(self):
        claim = self.provision()
        with backup.lease(self.path) as admission:
            log, actual = runtime.startup(admission)
            self.assertEqual(actual, claim)
            log.head.unlink()
            with self.assertRaises((backup.BackupError, audit.AuditError)):
                runtime.startup(admission)
            initialize(self.path, admission=admission, agent_mode=True)
            self.assertFalse(log.head.exists())

    def test_fresh_archive_published_only_after_audit(self):
        target = self.root / "new.sqlite3"
        with patch.object(runtime, "_provision_log", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                initialize(target, agent_mode=True)
        self.assertFalse(target.exists())
        self.assertFalse(any(path.exists() for path in runtime._audit_files(target)))
        initialize(target, agent_mode=True)
        with backup.lease(target) as admission:
            runtime.startup(admission)

    def test_identity_tamper_rejected(self):
        self.provision()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE agent_archive_identity SET nonce=?", ("a" * 32,))
        with backup.lease(self.path) as admission:
            with self.assertRaises(audit.AuditError):
                runtime.startup(admission)

    def test_bundle_restore_advances_epoch_without_mutating_source(self):
        claim = self.provision()
        bundle = self.root / "bundle"
        target = self.root / "restored.sqlite3"
        with backup.lease(self.path) as admission:
            runtime.backup_bundle(admission, bundle, writer=threading.Lock())
        restored = runtime.restore_bundle(bundle, target)
        self.assertEqual(restored.archive_id, claim.archive_id)
        self.assertEqual(restored.epoch, claim.epoch + 1)
        with backup.lease(target) as admission:
            self.assertEqual(runtime.startup(admission)[1], restored)
        with backup.lease(self.path) as admission:
            self.assertEqual(runtime.startup(admission)[1], claim)
        with self.assertRaises(backup.BackupError):
            runtime.restore_bundle(bundle, target)

    def test_corrupt_bundle_never_publishes(self):
        self.provision()
        bundle = self.root / "bundle"
        with backup.lease(self.path) as admission:
            runtime.backup_bundle(admission, bundle, writer=threading.Lock())
        (bundle / "audit.sqlite3.audit.head").write_text("{}")
        target = self.root / "restored.sqlite3"
        with self.assertRaises(backup.BackupError):
            runtime.restore_bundle(bundle, target)
        self.assertFalse(target.exists())

    def test_adopt_keeps_chat_untouched(self):
        chat = self.root / "chat.sqlite3"
        initialize(chat)
        before = backup._hash(chat)
        target = self.root / "adopted.sqlite3"
        recovery = self.root / "recovery.sqlite3"
        claim = runtime.adopt_archive(chat, target, recovery_backup=recovery)
        self.assertEqual(backup._hash(chat), before)
        backup.verify(recovery)
        with backup.lease(target) as admission:
            self.assertEqual(runtime.startup(admission)[1], claim)

    def test_adoption_rejects_observed_legacy_writer(self):
        chat = self.root / "chat.sqlite3"
        initialize(chat)
        create = backup.create

        def racing_create(source, dest):
            result = create(source, dest)
            with closing(sqlite3.connect(source)) as db, db:
                db.execute("UPDATE threads SET title='changed'")
            return result

        target = self.root / "adopted.sqlite3"
        with patch.object(backup, "create", side_effect=racing_create):
            with self.assertRaises(backup.BackupError):
                runtime.adopt_archive(chat, target, recovery_backup=self.root / "recovery.sqlite3")
        self.assertFalse(target.exists())

    def test_missing_audit_database_never_bootstraps_on_restart(self):
        self.provision()
        with backup.lease(self.path) as admission:
            log, _ = runtime.startup(admission)
            log.path.unlink()
            with self.assertRaises(backup.BackupError):
                runtime.startup(admission)
            self.assertFalse(log.path.exists())

    def test_failed_pair_publication_does_not_leave_live_archive(self):
        self.provision()
        bundle = self.root / "bundle"
        with backup.lease(self.path) as admission:
            runtime.backup_bundle(admission, bundle, writer=threading.Lock())
        target = self.root / "restored.sqlite3"
        publish = backup.DatabaseLease.publish_new

        def fail_final(admission, staged, **kwargs):
            if admission.path == target.resolve():
                raise OSError("interrupted")
            return publish(admission, staged, **kwargs)

        with patch.object(backup.DatabaseLease, "publish_new", fail_final):
            with self.assertRaises(OSError):
                runtime.restore_bundle(bundle, target)
        self.assertFalse(target.exists())
        self.assertFalse(any(path.exists() for path in runtime._audit_files(target)))


if __name__ == "__main__":
    unittest.main()
