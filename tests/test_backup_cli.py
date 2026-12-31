import io
import json
import sys
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from flicker_chat import __main__ as app, backup, memory
from tests.test_backup import make_archive


class BackupCliTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(temporary).resolve()
        self.source = self.root / "live.sqlite3"
        self.snapshot = self.root / "backup.sqlite3"
        self.restored = self.root / "restore" / "archive.sqlite3"
        self.restored.parent.mkdir()
        make_archive(self.source)

    def cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", ["flicker_chat", *map(str, args)]),
            patch.object(app, "ThreadingHTTPServer", side_effect=AssertionError("maintenance bound HTTP")),
            patch.object(app, "initialize", side_effect=AssertionError("maintenance initialized an archive")),
            patch.object(app.Connection, "from_cli", side_effect=AssertionError("maintenance configured a model")),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            try:
                app.main()
            except SystemExit as exc:
                return exc.code, stdout.getvalue(), stderr.getvalue()
        return 0, stdout.getvalue(), stderr.getvalue()

    def test_backup_and_restore_exit_before_app_startup(self):
        before = self.source.read_bytes()
        status, out, error = self.cli("--db", self.source, "--backup-to", self.snapshot,
                                      "--omlx", "--embedding-model", "synthetic fixture")
        self.assertEqual((status, error), (0, ""))
        self.assertIn("Verified unencrypted backup", out)
        self.assertEqual(app.SCHEMA_VERSION, backup.verify(self.snapshot)["schema_version"])

        status, out, error = self.cli("--restore-from", self.snapshot, "--db", self.restored)
        self.assertEqual((status, error), (0, ""))
        self.assertIn("Verified restore", out)
        self.assertIn("restore_report.json", out)
        self.assertTrue(self.restored.is_file())
        self.assertEqual(before, self.source.read_bytes())

    def test_requires_an_explicit_database_and_a_single_operation(self):
        for args in (("--backup-to", self.snapshot), ("--restore-from", self.snapshot),
                     ("--db", self.source, "--backup-to", self.snapshot, "--restore-from", self.snapshot)):
            with self.subTest(args=args):
                status, out, error = self.cli(*args)
                self.assertEqual((status, out), (2, ""))
                self.assertIn("error:", error)
        self.assertFalse(self.snapshot.exists())

    def test_backup_refuses_a_busy_database(self):
        with backup.lease(self.source):
            status, out, error = self.cli("--db", self.source, "--backup-to", self.snapshot)
        self.assertEqual((status, out), (1, ""))
        self.assertIn("already open in another Flicker Chat process", error)
        self.assertFalse(self.snapshot.exists())

    def test_backup_preflights_source_and_destination_before_creating_lease(self):
        lock = self.source.with_name(self.source.name + ".lock")
        occupied = self.root / "occupied.sqlite3"
        occupied.write_bytes(b"preserve")
        for path in (lock, self.source, occupied):
            with self.subTest(path=path):
                status, out, error = self.cli("--db", self.source, "--backup-to", path)
                self.assertEqual((status, out), (1, ""))
                self.assertIn("Backup failed", error)
                self.assertFalse(lock.exists())
        missing = self.root / "missing.sqlite3"
        status, out, error = self.cli("--db", missing, "--backup-to", self.snapshot)
        self.assertEqual((status, out), (1, ""))
        self.assertIn("missing", error)
        self.assertFalse(missing.with_name(missing.name + ".lock").exists())
        self.assertEqual(b"preserve", occupied.read_bytes())

    def test_restore_refuses_an_occupied_path_and_reports_failed_validation(self):
        backup.create(self.source, self.snapshot)
        self.restored.write_bytes(b"preserve")
        status, out, error = self.cli("--restore-from", self.snapshot, "--db", self.restored)
        self.assertEqual((status, out), (1, ""))
        self.assertIn("Restore failed", error)
        self.assertEqual(b"preserve", self.restored.read_bytes())

        self.restored.unlink()
        with patch.object(backup, "check_derived", side_effect=backup.BackupError("Invalid fixture index.")):
            status, out, error = self.cli("--restore-from", self.snapshot, "--db", self.restored)
        self.assertEqual((status, out), (1, ""))
        self.assertFalse(self.restored.exists())
        report = self.restored.with_name("restore_report.json")
        self.assertIn("Invalid fixture index.", error)
        self.assertIn(str(report), error)
        self.assertTrue(report.is_file())

    def test_upgrade_creates_verified_outputs_without_starting_the_app(self):
        with closing(memory.connect(self.source)) as db, db:
            db.execute("DROP INDEX archive_dates")
        before = self.source.read_bytes()

        status, out, error = self.cli("--upgrade-from", self.source, "--db", self.restored,
                                      "--recovery-backup", self.snapshot, "--omlx")

        self.assertEqual((status, error), (0, ""))
        self.assertIn(f"Verified upgraded archive at {self.restored}", out)
        self.assertIn(f"Verified unencrypted recovery backup at {self.snapshot}", out)
        report = self.restored.with_name(self.restored.name + ".upgrade_report.json")
        self.assertIn(str(report), out)
        self.assertEqual("verified", json.loads(report.read_text())["status"])
        self.assertIs(backup.verify(self.snapshot)["encrypted"], False)
        self.assertEqual(before, self.source.read_bytes())
        app._verify_current_archive(self.restored)

    def test_upgrade_requires_all_paths_and_recovery_backup_requires_upgrade(self):
        for args, message in (
            (("--upgrade-from", self.source, "--recovery-backup", self.snapshot), "explicit --db"),
            (("--upgrade-from", self.source, "--db", self.restored), "requires --recovery-backup"),
            (("--recovery-backup", self.snapshot), "requires --upgrade-from"),
            (("--upgrade-from", self.source, "--backup-to", self.snapshot,
              "--db", self.restored, "--recovery-backup", self.snapshot), "not allowed with"),
        ):
            with self.subTest(args=args):
                status, out, error = self.cli(*args)
                self.assertEqual((status, out), (2, ""))
                self.assertIn(message, error)
        self.assertFalse(self.snapshot.exists())
        self.assertFalse(self.restored.exists())

    def test_upgrade_refuses_occupied_or_overlapping_outputs(self):
        occupied = self.root / "occupied.sqlite3"
        occupied.write_bytes(b"preserve")
        for target, recovery in ((occupied, self.snapshot), (self.restored, occupied),
                                 (self.restored, self.restored), (self.source, self.snapshot)):
            with self.subTest(target=target, recovery=recovery):
                status, out, error = self.cli("--upgrade-from", self.source, "--db", target,
                                              "--recovery-backup", recovery)
                self.assertEqual((status, out), (1, ""))
                self.assertIn("Upgrade failed", error)
        self.assertEqual(b"preserve", occupied.read_bytes())
        self.assertFalse(self.snapshot.exists())
        self.assertFalse(self.restored.exists())

    def test_upgrade_prints_failure_report_and_preserves_recovery_backup(self):
        with closing(memory.connect(self.source)) as db, db:
            db.execute("DROP INDEX archive_dates")

        with patch.object(backup, "restore", side_effect=backup.BackupError("Fixture restore failed.")):
            status, out, error = self.cli("--upgrade-from", self.source, "--db", self.restored,
                                          "--recovery-backup", self.snapshot)

        self.assertEqual((status, out), (1, ""))
        self.assertIn("Upgrade failed. Fixture restore failed.", error)
        report, = self.restored.parent.glob(".upgrade-*/upgrade_failure.json")
        self.assertIn(str(report), error)
        self.assertFalse(self.restored.exists())
        self.assertIs(backup.verify(self.snapshot)["encrypted"], False)
