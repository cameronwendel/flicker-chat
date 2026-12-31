import hashlib
import json
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from flicker_chat import __main__ as app, archive, backup, memory, recall, upgrade
from tests.test_backup import make_archive


class ArchiveUpgradeTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temporary).resolve()
        self.source = self.root / "old.sqlite3"
        self.recovery = self.root / "recovery.sqlite3"
        self.target = self.root / "new.sqlite3"
        self.report = self.root / "new.sqlite3.upgrade_report.json"

    def legacy(self, journal="DELETE"):
        with closing(memory.connect(self.source)) as db, db:
            db.execute(f"PRAGMA journal_mode={journal}")
            db.execute("BEGIN IMMEDIATE")
            db.execute(upgrade._ORIGINAL_CORE["threads"])
            db.execute(upgrade._ORIGINAL_CORE["turns"])
            db.execute(app._LEGACY_EMBEDDINGS)
            recall.install(db)
            db.execute("DROP TABLE recall_meta")
            db.execute("INSERT INTO threads(id,title,trace) VALUES ('legacy', 'Original title', '{\"synthetic\":true}')")
            db.execute("INSERT INTO turns VALUES (1, 'legacy', 1, 'original source', 'original answer', 'offline')")
            db.execute("INSERT INTO embeddings VALUES (1, 'legacy fixture', 1234, ?)",
                       (struct.pack("<2d", 1.0, 0.0),))
            db.execute("PRAGMA user_version=1")

    def test_legacy_upgrade_preserves_source_and_verifies_new_archive(self):
        self.legacy()
        before = self.source.read_bytes()
        report = upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])
        self.assertEqual("verified", report["restore"]["status"])
        self.assertEqual(report, json.loads(self.report.read_text()))
        self.assertEqual(report["upgraded_sha256"], hashlib.sha256(self.target.read_bytes()).hexdigest())
        for path in (self.target, self.recovery, self.report):
            self.assertEqual(0o600, path.stat().st_mode & 0o777)
        app.initialize(self.target)
        with closing(memory.connect(self.target)) as db:
            self.assertEqual(app.SCHEMA_VERSION, db.execute("PRAGMA user_version").fetchone()[0])
            self.assertEqual(0, db.execute("SELECT count(*) FROM threads WHERE sample=1").fetchone()[0])
            hit, = archive.search(db, "legacy", query="source")["results"]
            self.assertEqual("original source", hit["excerpt"])
            self.assertIsNone(hit["started_ms"])
            self.assertEqual(struct.pack("<2d", 1.0, 0.0), db.execute("SELECT vector FROM embeddings").fetchone()[0])

    def test_v2_add_only_drift_preserves_receipts_corrections_vectors_and_jobs(self):
        make_archive(self.source)
        with closing(memory.connect(self.source)) as db, db:
            db.execute("DROP INDEX archive_dates")
            db.execute("UPDATE recall_meta SET value='2' WHERE key='token_version'")
        before = self.source.read_bytes()
        upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        app.initialize(self.target)
        self.assertEqual(before, self.source.read_bytes())
        with closing(memory.connect(self.target)) as db:
            upgraded = backup.inventory(db)
        snapshot = backup.verify(self.recovery)
        for key in ("vector_fingerprints", "vector_job_fingerprints", "preserved_rows"):
            self.assertEqual(snapshot[key], upgraded[key])

    def test_unknown_schema_is_refused_before_backup_or_install(self):
        make_archive(self.source)
        with closing(memory.connect(self.source)) as db, db:
            db.execute("DROP INDEX archive_dates")
            db.execute("CREATE INDEX archive_dates ON turns(seq)")
        before = self.source.read_bytes()
        with patch.object(backup, "create", side_effect=AssertionError("unknown schema was snapshotted")):
            with self.assertRaisesRegex(backup.BackupError, "unknown or ambiguous"):
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertEqual(before, self.source.read_bytes())
        self.assertFalse(self.target.exists())

    def test_current_archive_uses_regular_backup_and_restore(self):
        make_archive(self.source)
        with self.assertRaisesRegex(backup.BackupError, "archive is current"):
            upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertFalse(self.recovery.exists())
        self.assertFalse(self.target.exists())

    def test_occupied_paths_and_reserved_aliases_are_refused_preflight(self):
        self.legacy()
        aliases = (self.source, self.source.with_name("OLD.SQLITE3-WAL"), self.recovery,
                   self.recovery.with_name(self.recovery.name + ".lock"))
        for target in aliases:
            with self.subTest(target=target.name):
                with self.assertRaisesRegex(backup.BackupError, "overlaps"):
                    upgrade.migrate(self.source, target, backup_to=self.recovery)
                self.assertFalse(self.recovery.exists())
        occupied = self.root / "occupied.sqlite3"
        occupied.write_bytes(b"preserve")
        with self.assertRaises(backup.BackupError):
            upgrade.migrate(self.source, occupied, backup_to=self.recovery)
        self.assertEqual(b"preserve", occupied.read_bytes())
        self.assertFalse(self.recovery.exists())

    def test_restore_drill_failure_keeps_recovery_backup_and_no_live_copy(self):
        self.legacy()
        before = self.source.read_bytes()
        with (patch.object(backup, "restore", side_effect=backup.BackupError("fixture restore failure")),
              patch.object(upgrade, "_upgrade_copy", side_effect=AssertionError("installed without verified restore"))):
            with self.assertRaisesRegex(upgrade.UpgradeFailed, "fixture restore failure") as fault:
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual("failed", json.loads(fault.exception.report_path.read_text())["status"])
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])

    def test_source_record_mutation_during_upgrade_aborts_publication(self):
        self.legacy()
        install = memory.install
        app._current_schema()

        def mutate(db):
            install(db)
            db.execute("UPDATE turns SET user='injected source change'")

        with patch.object(memory, "install", side_effect=mutate):
            with self.assertRaisesRegex(upgrade.UpgradeFailed, "changed archived source records"):
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertFalse(self.target.exists())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])

    def test_an_external_source_path_replacement_aborts_before_publication(self):
        self.legacy()
        real = upgrade._upgrade_copy
        moved = self.root / "original-moved.sqlite3"
        before = self.source.read_bytes()

        def replace(*args):
            result = real(*args)
            self.source.rename(moved)
            self.source.write_bytes(b"external replacement")
            return result

        with patch.object(upgrade, "_upgrade_copy", side_effect=replace):
            with self.assertRaisesRegex(upgrade.UpgradeFailed, "changed during admission"):
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertEqual(before, moved.read_bytes())
        self.assertEqual(b"external replacement", self.source.read_bytes())
        self.assertFalse(self.target.exists())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])

    def test_late_source_rename_retracts_new_archive_before_success_report(self):
        self.legacy()
        link = backup._link
        moved = self.root / "renamed.sqlite3"
        before = self.source.read_bytes()

        def rename_after_link(staged, destination):
            link(staged, destination)
            if destination == self.target:
                self.source.rename(moved)

        with patch.object(backup, "_link", side_effect=rename_after_link):
            with self.assertRaises(upgrade.UpgradeFailed):
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertEqual(before, moved.read_bytes())
        self.assertFalse(self.target.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])

    def test_interrupted_publication_preserves_backups_for_fresh_path_retry(self):
        self.legacy()
        before = self.source.read_bytes()
        interrupt = """
import os, sys
from pathlib import Path
from unittest.mock import patch
from flicker_chat import backup, upgrade

source, target, snapshot, report = map(Path, sys.argv[1:])
link = backup._link

def exit_before_report(staged, destination):
    if destination == report:
        os._exit(91)
    link(staged, destination)

with patch.object(backup, '_link', side_effect=exit_before_report):
    upgrade.migrate(source, target, backup_to=snapshot)
"""
        command = [sys.executable, "-c", interrupt, str(self.source), str(self.target),
                   str(self.recovery), str(self.report)]
        self.assertEqual(91, subprocess.run(command, timeout=10).returncode)
        self.assertTrue(self.target.is_file())
        self.assertFalse(self.report.exists())
        with self.assertRaisesRegex(backup.BackupError, "no aliases"):
            app.initialize(self.target)
        snapshot = backup.verify(self.recovery)
        self.assertEqual(1, snapshot["schema_version"])

        retry_target = self.root / "retry.sqlite3"
        retry_backup = self.root / "retry-backup.sqlite3"
        for target, recovery in ((self.target, retry_backup), (retry_target, self.recovery)):
            with self.subTest(target=target.name, recovery=recovery.name):
                with self.assertRaisesRegex(backup.BackupError, "unused --db and --recovery-backup"):
                    upgrade.migrate(self.source, target, backup_to=recovery)

        self.assertEqual("verified", upgrade.migrate(self.source, retry_target, backup_to=retry_backup)["status"])
        app.initialize(retry_target)
        self.assertTrue(self.target.is_file())
        self.assertFalse(self.report.exists())
        self.assertEqual(snapshot, backup.verify(self.recovery))
        self.assertEqual(before, self.source.read_bytes())

    def test_source_write_reservation_holds_during_copy_migration_in_both_modes(self):
        writer = """
import sqlite3, sys
with sqlite3.connect(sys.argv[1], timeout=0) as db:
    try:
        db.execute("INSERT INTO threads(id,title) VALUES ('other-writer', 'Other writer')")
    except sqlite3.OperationalError as exc:
        sys.exit(24 if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY else 1)
"""
        real = upgrade._upgrade_copy
        for journal in ("DELETE", "WAL"):
            with self.subTest(journal=journal):
                self.source = self.root / f"old-{journal}.sqlite3"
                self.legacy(journal)
                target = self.root / f"new-{journal}.sqlite3"
                snapshot = self.root / f"backup-{journal}.sqlite3"
                command = [sys.executable, "-c", writer, str(self.source)]

                def compete(*args):
                    self.assertEqual(24, subprocess.run(command, timeout=5).returncode)
                    return real(*args)

                with patch.object(upgrade, "_upgrade_copy", side_effect=compete):
                    upgrade.migrate(self.source, target, backup_to=snapshot)
                self.assertEqual(0, subprocess.run(command, timeout=5).returncode)
                with closing(memory.connect(target)) as upgraded, closing(memory.connect(self.source)) as original:
                    self.assertIsNone(upgraded.execute("SELECT id FROM threads WHERE id='other-writer'").fetchone())
                    self.assertIsNotNone(original.execute("SELECT id FROM threads WHERE id='other-writer'").fetchone())
                    self.assertEqual(1, original.execute("PRAGMA user_version").fetchone()[0])

    def test_committed_uncheckpointed_wal_is_included_without_rewriting_original(self):
        self.legacy("WAL")
        writer = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("INSERT INTO threads(id,title) VALUES ('wal-commit', 'Committed only in the WAL')")
db.commit()
os._exit(0)
"""
        subprocess.run([sys.executable, "-c", writer, str(self.source)], timeout=5, check=True)
        wal = self.source.with_name(self.source.name + "-wal")
        before, wal_before = self.source.read_bytes(), wal.read_bytes()
        upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(wal_before, wal.read_bytes())
        with closing(memory.connect(self.target)) as db:
            self.assertEqual("Committed only in the WAL", memory.thread(db, "wal-commit")["title"])

    def test_source_with_a_hot_rollback_journal_is_not_recovered_in_place(self):
        self.legacy()
        writer = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA cache_size=1")
db.execute("BEGIN IMMEDIATE")
db.execute("UPDATE turns SET user=?", ('synthetic' * 20000,))
os._exit(0)
"""
        subprocess.run([sys.executable, "-c", writer, str(self.source)], timeout=5, check=True)
        journal = self.source.with_name(self.source.name + "-journal")
        before, journal_before = self.source.read_bytes(), journal.read_bytes()
        with self.assertRaises(backup.BackupError):
            upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(journal_before, journal.read_bytes())
        self.assertFalse(self.recovery.exists())
        self.assertFalse(self.target.exists())

    def test_foreign_sidecar_appearing_during_publication_aborts_upgrade(self):
        self.legacy()
        before = self.source.read_bytes()
        wal = self.target.with_name(self.target.name + "-wal")
        link = backup._link

        def race(staged, destination):
            link(staged, destination)
            if destination == self.target:
                wal.write_bytes(b"foreign wal")

        with patch.object(backup, "_link", side_effect=race):
            with self.assertRaisesRegex(upgrade.UpgradeFailed, "unused destination") as fault:
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertEqual(b"foreign wal", wal.read_bytes())
        self.assertFalse(self.target.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual("failed", json.loads(fault.exception.report_path.read_text())["status"])
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])
        with self.assertRaisesRegex(backup.BackupError, "unused --db and --recovery-backup"):
            upgrade.migrate(self.source, self.target, backup_to=self.root / "again-backup.sqlite3")
        self.assertEqual(b"foreign wal", wal.read_bytes())

        retry_target = self.root / "retry.sqlite3"
        retry_backup = self.root / "retry-backup.sqlite3"
        report = upgrade.migrate(self.source, retry_target, backup_to=retry_backup)
        self.assertEqual("verified", report["status"])
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(b"foreign wal", wal.read_bytes())

    def test_successful_upgrade_accounts_for_every_preserved_record(self):
        self.legacy()
        before = self.source.read_bytes()
        report = upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        snapshot = backup.verify(self.recovery)
        self.assertEqual("verified", report["status"])
        self.assertEqual(snapshot["sha256"], report["snapshot_sha256"])
        self.assertEqual(hashlib.sha256(self.target.read_bytes()).hexdigest(), report["upgraded_sha256"])
        self.assertEqual(report, json.loads(self.report.read_text()))
        self.assertEqual(before, self.source.read_bytes())
        # Every preserved table's archived rows project identically from the
        # recovery backup onto the upgraded archive, even where the upgrade
        # added empty columns, and every source record is accounted for.
        with closing(backup._reader(self.recovery, immutable=True)) as recovery_db:
            columns = {name: upgrade._columns(recovery_db, name) for name in snapshot["preserved_rows"]}
        with closing(memory.connect(self.target)) as db:
            upgraded = backup.inventory(db)
            for table, digest in snapshot["preserved_rows"].items():
                self.assertEqual(digest, upgrade._projection_hash(db, table, columns[table]), table)
            counts = {table: db.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
                      for table in ("threads", "turns", "embeddings")}
            self.assertEqual(snapshot["vector_fingerprints"], upgraded["vector_fingerprints"])
            self.assertEqual(snapshot["vector_job_fingerprints"], upgraded["vector_job_fingerprints"])
        self.assertEqual({"threads": 1, "turns": 1, "embeddings": 1}, counts)
        app.initialize(self.target)
        with backup.lease(self.target) as admission:
            admission.assert_identity()

    def test_raw_writer_is_blocked_during_the_migrate_backup_window(self):
        """A lease-bypassing writer is refused SQLITE_BUSY while migrate reserves the source."""
        self.legacy()
        before = self.source.read_bytes()
        writer = """
import sqlite3, sys
with sqlite3.connect(sys.argv[1], timeout=0) as db:
    try:
        db.execute("INSERT INTO threads(id,title) VALUES ('other-writer', 'Other writer')")
    except sqlite3.OperationalError as exc:
        sys.exit(24 if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY else 1)
"""
        command = [sys.executable, "-c", writer, str(self.source)]
        real_create = backup.create

        def compete(*args, **kwargs):
            self.assertEqual(24, subprocess.run(command, timeout=5).returncode)
            return real_create(*args, **kwargs)

        with patch.object(backup, "create", side_effect=compete):
            upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(0, subprocess.run(command, timeout=5).returncode)
        with closing(memory.connect(self.target)) as upgraded, closing(memory.connect(self.source)) as original:
            self.assertIsNone(upgraded.execute("SELECT id FROM threads WHERE id='other-writer'").fetchone())
            self.assertIsNotNone(original.execute("SELECT id FROM threads WHERE id='other-writer'").fetchone())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])

    def test_interrupted_upgrade_before_target_link_preserves_recovery_backup(self):
        self.legacy()
        before = self.source.read_bytes()
        code = f"""
import os
from pathlib import Path
from unittest.mock import patch
from flicker_chat import backup, upgrade
target = Path({str(self.target)!r})
real_link = backup._link

def exit_before_target(staged, destination):
    if destination == target:
        os._exit(94)
    return real_link(staged, destination)

with patch.object(backup, "_link", side_effect=exit_before_target):
    upgrade.migrate({str(self.source)!r}, target, backup_to={str(self.recovery)!r})
"""
        self.assertEqual(94, subprocess.run([sys.executable, "-c", code], timeout=15).returncode)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])
        staged = list(self.root.glob(".upgrade-*/archive.sqlite3"))
        self.assertEqual(1, len(staged))
        self.assertEqual(before, self.source.read_bytes())
        # The target was never published, so its name is reusable with a
        # fresh recovery-backup path; the interrupted outputs stay preserved.
        retry_backup = self.root / "retry-backup.sqlite3"
        self.assertEqual("verified", upgrade.migrate(self.source, self.target, backup_to=retry_backup)["status"])
        app.initialize(self.target)
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])
        self.assertEqual(before, self.source.read_bytes())

    def test_upgrade_staged_report_write_failure_retracts_and_allows_retry(self):
        self.legacy()
        before = self.source.read_bytes()
        real_write_json = backup._write_json

        def fail_report_write(path, data):
            if Path(path).name == "upgrade_report.json":
                raise OSError("injected upgrade report write failure")
            return real_write_json(path, data)

        with patch.object(backup, "_write_json", side_effect=fail_report_write):
            with self.assertRaises(upgrade.UpgradeFailed) as fault:
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual("failed", json.loads(fault.exception.report_path.read_text())["status"])
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])
        retry_backup = self.root / "retry-backup.sqlite3"
        self.assertEqual("verified", upgrade.migrate(self.source, self.target, backup_to=retry_backup)["status"])

    def test_upgrade_report_link_failure_retracts_published_database(self):
        self.legacy()
        before = self.source.read_bytes()
        real_link = backup._link

        def fail(staged, destination):
            if destination == self.report:
                raise OSError("injected upgrade report link failure")
            return real_link(staged, destination)

        with patch.object(backup, "_link", side_effect=fail):
            with self.assertRaises(upgrade.UpgradeFailed) as fault:
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual("failed", json.loads(fault.exception.report_path.read_text())["status"])
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])
        retry_backup = self.root / "retry-backup.sqlite3"
        self.assertEqual("verified", upgrade.migrate(self.source, self.target, backup_to=retry_backup)["status"])

    def test_upgrade_publish_sync_failure_retracts_published_database(self):
        self.legacy()
        before = self.source.read_bytes()
        real_sync = backup._sync_directory
        failed = []

        def fail_once(directory):
            if self.target.exists() and not failed:
                failed.append(True)
                raise OSError("injected publish sync failure")
            return real_sync(directory)

        with patch.object(backup, "_sync_directory", side_effect=fail_once):
            with self.assertRaises(upgrade.UpgradeFailed):
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertEqual([True], failed)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])
        retry_backup = self.root / "retry-backup.sqlite3"
        self.assertEqual("verified", upgrade.migrate(self.source, self.target, backup_to=retry_backup)["status"])

    def test_upgrade_failure_report_write_failure_still_preserves_outputs(self):
        self.legacy()
        before = self.source.read_bytes()
        real_write_json = backup._write_json

        def fail_failure_write(path, data):
            if Path(path).name == "upgrade_failure.json":
                raise OSError("injected failure report write failure")
            return real_write_json(path, data)

        with (patch.object(backup, "_write_json", side_effect=fail_failure_write),
              patch.object(backup, "restore", side_effect=backup.BackupError("fixture drill failure"))):
            with self.assertRaisesRegex(upgrade.UpgradeFailed, "fixture drill failure") as fault:
                upgrade.migrate(self.source, self.target, backup_to=self.recovery)
        self.assertIsNone(fault.exception.report_path)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.report.exists())
        self.assertEqual(before, self.source.read_bytes())
        self.assertEqual(1, backup.verify(self.recovery)["schema_version"])
        retry_backup = self.root / "retry-backup.sqlite3"
        self.assertEqual("verified", upgrade.migrate(self.source, self.target, backup_to=retry_backup)["status"])
