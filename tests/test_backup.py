import hashlib
import json
import os
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from flicker_chat import __main__ as app, archive, backup, evidence, ledger, memory, semantic


def make_archive(path, journal="DELETE"):
    with closing(memory.connect(path)) as db, db:
        db.execute(f"PRAGMA journal_mode={journal}")
        db.execute("BEGIN IMMEDIATE")
        memory.install(db)
        db.execute(f"PRAGMA user_version={app.SCHEMA_VERSION}")
        thread = memory.create(db, "Fixture")
        for seq in range(1, 6):
            memory.append(db, thread, f"synthetic question {seq}", f"synthetic reply {seq}",
                          {"seq": seq}, "offline")
        first, second = db.execute("SELECT * FROM turns WHERE seq IN (1, 2) ORDER BY seq").fetchall()
        ledger.supersede(db, thread, first["id"], second["id"])
        evidence.save(db, thread, 5, [evidence.reference(second, "assistant", 0, 9, "active", "fixture")])
        settings = {"model": "offline fixture", "port": 1234}
        semantic.enqueue(db, thread, settings)
        semantic._store(db, thread, semantic.fingerprint(**settings), [first], [(1.0, 0.0)])
        return thread


class BackupTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.db_path = self.root / "live.sqlite3"
        self.snapshot = self.root / "snapshot.sqlite3"
        self.restored = self.root / "restore" / "archive.sqlite3"
        self.restored.parent.mkdir()
        self.report = self.restored.with_name("restore_report.json")
        self.thread = make_archive(self.db_path, journal="WAL")

    def test_round_trip_preserves_sources_and_wal_commits(self):
        with closing(memory.connect(self.db_path)) as writer:
            with writer:
                memory.append(writer, self.thread, "dedicated wal token", "committed", {"seq": 6}, "offline")
            self.assertTrue(self.db_path.with_name(self.db_path.name + "-wal").exists())
            record = backup.create(self.db_path, self.snapshot)
            report = backup.restore(self.snapshot, self.restored)
            self.assertEqual(backup.inventory(writer), {key: record[key] for key in backup.inventory(writer)})
        self.assertIs(record["encrypted"], False)
        for path in (self.snapshot, backup.manifest_path(self.snapshot), self.report, self.restored):
            self.assertEqual(0o600, path.stat().st_mode & 0o777)
        self.assertEqual(record, backup.verify(self.snapshot))
        self.assertEqual(report, json.loads(self.report.read_text()))
        self.assertEqual("verified", report["status"])
        self.assertEqual(record["sha256"], report["pre_repair_sha256"])
        self.assertEqual(hashlib.sha256(self.restored.read_bytes()).hexdigest(), report["post_repair_sha256"])
        with closing(memory.connect(self.restored)) as db:
            hits = archive.search(db, self.thread, query="dedicated")["results"]
            self.assertEqual([6], [hit["seq"] for hit in hits])
            self.assertEqual(1, db.execute("SELECT count(*) FROM supersessions").fetchone()[0])
            self.assertEqual(1, db.execute("SELECT count(*) FROM answer_evidence").fetchone()[0])
            self.assertEqual(1, db.execute("SELECT count(*) FROM vector_data").fetchone()[0])
            self.assertEqual(1, db.execute("SELECT count(*) FROM vector_jobs").fetchone()[0])

    def test_source_digests_are_preserved_without_table_list_pragma(self):
        class OlderSQLite(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                if sql == "PRAGMA main.table_list":
                    return iter(())
                return super().execute(sql, parameters)

        with (closing(sqlite3.connect(self.db_path)) as current,
              closing(sqlite3.connect(self.db_path, factory=OlderSQLite)) as older):
            self.assertEqual(backup.inventory(current), backup.inventory(older))

    def test_repairs_stale_indexes_only_in_fresh_copy(self):
        with closing(memory.connect(self.db_path)) as db, db:
            db.execute("INSERT INTO archive_fts(archive_fts) VALUES ('delete-all')")
            db.execute("UPDATE recall SET user_terms='badcue'")
        live = self.db_path.read_bytes()
        snapshot = backup.create(self.db_path, self.snapshot)
        report = backup.restore(self.snapshot, self.restored)
        self.assertEqual("rebuilt", report["checks"]["archive_fts"])
        self.assertEqual("rebuilt", report["checks"]["lexical"])
        self.assertEqual(live, self.db_path.read_bytes())
        self.assertEqual(snapshot, backup.verify(self.snapshot))
        self.assertNotEqual(report["pre_repair_sha256"], report["post_repair_sha256"])

    def test_corrupt_snapshot_is_refused_before_restore(self):
        backup.create(self.db_path, self.snapshot)
        with self.snapshot.open("ab") as stream:
            stream.write(b"bad snapshot")
        with self.assertRaisesRegex(backup.BackupError, "hash"):
            backup.restore(self.snapshot, self.restored)
        self.assertEqual([], list(self.restored.parent.iterdir()))

    def test_restore_failure_is_recorded_and_copy_is_isolated(self):
        source = self.db_path.read_bytes()
        record = backup.create(self.db_path, self.snapshot)
        with patch.object(backup, "check_derived", side_effect=sqlite3.OperationalError):
            with self.assertRaises(backup.RestoreFailed) as error:
                backup.restore(self.snapshot, self.restored)
        self.assertEqual(self.report, error.exception.report_path)
        report = json.loads(self.report.read_text())
        self.assertEqual("failed", report["status"])
        self.assertTrue((self.restored.parent / report["isolated_copy"]).is_file())
        self.assertFalse(self.restored.exists())
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(record, backup.verify(self.snapshot))

    def test_post_repair_verification_rejects_source_changes(self):
        backup.create(self.db_path, self.snapshot)

        def alter_source(db, **options):
            db.execute("UPDATE turns SET user='irreversible damage' WHERE seq=1")

        with patch.object(backup, "check_derived", side_effect=alter_source):
            with self.assertRaisesRegex(backup.RestoreFailed, "source rows changed"):
                backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())
        report = json.loads(self.report.read_text())
        self.assertEqual("verified", report["checks"]["integrity_after"])
        self.assertEqual("failed", report["status"])

    def test_foreign_key_mismatch_is_refused_without_repair(self):
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("UPDATE turns SET thread='missing thread' WHERE seq=1")
        backup.create(self.db_path, self.snapshot)
        with self.assertRaisesRegex(backup.RestoreFailed, "foreign key"):
            backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())

    def test_legacy_missing_indexes_are_verified_without_schema_changes(self):
        legacy = self.root / "legacy.sqlite3"
        with closing(sqlite3.connect(legacy)) as db:
            db.executescript("""
                CREATE TABLE threads(id TEXT PRIMARY KEY, title TEXT, trace TEXT, sample INTEGER);
                CREATE TABLE turns(id INTEGER PRIMARY KEY, thread TEXT, seq INTEGER, user TEXT,
                                   assistant TEXT, mode TEXT, UNIQUE(thread, seq));
                INSERT INTO threads VALUES ('old', 'Fixture', NULL, 0);
                INSERT INTO turns VALUES (1, 'old', 1, 'original', 'legacy', 'offline');
                CREATE TABLE embeddings(turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
                                        model TEXT NOT NULL, port INTEGER NOT NULL, vector BLOB NOT NULL,
                                        PRIMARY KEY(turn_id, model, port));
                PRAGMA user_version=1;
            """)
            db.execute("INSERT INTO embeddings VALUES (1, 'float64 fixture', 1234, ?)",
                       (struct.pack("<2d", 1.0, 0.0),))
            db.commit()
        record = backup.create(legacy, self.snapshot)
        report = backup.restore(self.snapshot, self.restored)
        self.assertEqual(1, record["schema_version"])
        self.assertEqual(["embeddings", "threads", "turns"], record["tables"])
        self.assertEqual("absent", report["checks"]["archive_fts"])
        self.assertEqual("absent", report["checks"]["lexical"])
        self.assertEqual("verified and preserved outside current vector spaces", report["checks"]["legacy_embeddings"])

    def test_independent_fts_cannot_pose_as_archive_index(self):
        with closing(memory.connect(self.db_path)) as db, db:
            db.execute("DROP TABLE archive_fts")
            db.execute("CREATE VIRTUAL TABLE archive_fts USING fts5(user, assistant)")
        backup.create(self.db_path, self.snapshot)
        with self.assertRaisesRegex(backup.RestoreFailed, "source-linked schema"):
            backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())

    def test_legacy_float64_bytes_are_rejected_in_a_current_vector_space(self):
        with closing(memory.connect(self.db_path)) as db, db:
            db.execute("UPDATE vector_data SET vector=?", (struct.pack("<2d", 1.0, 0.0),))
        backup.create(self.db_path, self.snapshot)
        with self.assertRaisesRegex(backup.RestoreFailed, "does not match.*dimensions"):
            backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())

    def test_destination_paths_cannot_clobber_files_aliases_or_sidecars(self):
        occupied = self.root / "occupied.sqlite3"
        occupied.write_bytes(b"preserve")
        alias = self.root / "alias.sqlite3"
        alias.symlink_to(self.db_path)
        dangling = self.root / "dangling.sqlite3"
        dangling.symlink_to(self.root / "missing.sqlite3")
        hard_link = self.root / "hard-link.sqlite3"
        os.link(occupied, hard_link)
        sidecar = self.root / "with-sidecar.sqlite3-wal"
        sidecar.touch()
        for dest in (self.db_path, occupied, alias, dangling, hard_link, self.root / "with-sidecar.sqlite3"):
            with self.subTest(dest=dest.name):
                with self.assertRaises(backup.BackupError):
                    backup.create(self.db_path, dest)
        backup.create(self.db_path, self.snapshot)
        for dest in (self.db_path, self.snapshot, occupied, dangling):
            with self.subTest(dest=dest.name):
                with self.assertRaises(backup.BackupError):
                    backup.restore(self.snapshot, dest)
        self.assertEqual(b"preserve", occupied.read_bytes())

    def test_restore_never_clobbers_a_file_created_during_publication(self):
        backup.create(self.db_path, self.snapshot)
        link = backup._link

        def race(staged, destination):
            if destination == self.restored:
                self.restored.write_bytes(b"concurrent writer")
            return link(staged, destination)

        with patch.object(backup, "_link", side_effect=race):
            with self.assertRaises(backup.RestoreFailed):
                backup.restore(self.snapshot, self.restored)
        self.assertEqual(b"concurrent writer", self.restored.read_bytes())
        self.assertEqual("failed", json.loads(self.report.read_text())["status"])

    def test_backup_cannot_publish_at_reserved_live_database_sidecar_names(self):
        # Neither the WAL nor the lock currently exists. The path remains reserved.
        for suffix in ("-wal", "-WAL", "-journal", "-shm", ".lock", ".manifest.json"):
            with self.subTest(suffix=suffix):
                target = self.db_path.with_name(self.db_path.name + suffix)
                self.assertFalse(target.exists())
                with self.assertRaisesRegex(backup.BackupError, "overlaps"):
                    backup.create(self.db_path, target)
                self.assertFalse(target.exists())

    def test_restore_cannot_publish_at_reserved_snapshot_sidecar_names(self):
        record = backup.create(self.db_path, self.snapshot)
        for suffix in ("-wal", "-WAL", "-journal", "-shm", ".lock"):
            with self.subTest(suffix=suffix):
                target = self.snapshot.with_name(self.snapshot.name + suffix)
                with self.assertRaisesRegex(backup.BackupError, "overlaps"):
                    backup.restore(self.snapshot, target)
                self.assertFalse(target.exists())
                self.assertEqual(record, backup.verify(self.snapshot))

    def test_restore_target_cannot_alias_its_report(self):
        backup.create(self.db_path, self.snapshot)
        for name in ("restore_report.json", "RESTORE_REPORT.JSON"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(backup.BackupError, "different names"):
                    backup.restore(self.snapshot, self.restored.with_name(name))
        self.assertEqual([], list(self.restored.parent.iterdir()))

    def test_restore_respects_a_held_destination_lease(self):
        backup.create(self.db_path, self.snapshot)
        with backup.lease(self.restored):
            with self.assertRaises(backup.DatabaseBusy):
                backup.restore(self.snapshot, self.restored)
            self.assertFalse(self.restored.exists())
            self.assertFalse(self.report.exists())
        self.assertEqual("verified", backup.restore(self.snapshot, self.restored)["status"])

    def test_final_verification_failure_retracts_published_backup_and_allows_retry(self):
        def fail(path):
            self.assertTrue(path.is_file())
            self.assertTrue(backup.manifest_path(path).is_file())
            raise backup.BackupError("injected verification failure")

        with patch.object(backup, "verify", side_effect=fail):
            with self.assertRaisesRegex(backup.BackupError, "injected verification failure"):
                backup.create(self.db_path, self.snapshot)
        self.assertFalse(self.snapshot.exists())
        self.assertFalse(backup.manifest_path(self.snapshot).exists())
        self.assertEqual(app.SCHEMA_VERSION, backup.create(self.db_path, self.snapshot)["schema_version"])

    def test_restore_publishes_a_success_report_only_after_database_and_retracts_on_error(self):
        backup.create(self.db_path, self.snapshot)
        link = backup._link

        def fail(staged, destination):
            if destination == self.report and staged.name == "report":
                self.assertTrue(self.restored.is_file())
                self.assertFalse(self.report.exists())
                raise OSError("injected report publication failure")
            return link(staged, destination)

        with patch.object(backup, "_link", side_effect=fail):
            with self.assertRaises(backup.RestoreFailed):
                backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())
        report = json.loads(self.report.read_text())
        self.assertEqual("failed", report["status"])
        self.assertTrue((self.restored.parent / report["isolated_copy"]).is_file())

    def test_restore_refuses_foreign_sidecar_appearing_during_publication(self):
        source = self.db_path.read_bytes()
        record = backup.create(self.db_path, self.snapshot)
        wal = self.restored.with_name(self.restored.name + "-wal")
        link = backup._link

        def race(staged, destination):
            link(staged, destination)
            if destination == self.restored:
                wal.write_bytes(b"foreign wal")

        with patch.object(backup, "_link", side_effect=race):
            with self.assertRaisesRegex(backup.RestoreFailed, "unused destination"):
                backup.restore(self.snapshot, self.restored)
        self.assertEqual(b"foreign wal", wal.read_bytes())
        self.assertFalse(self.restored.exists())
        report = json.loads(self.report.read_text())
        self.assertEqual("failed", report["status"])
        self.assertTrue((self.restored.parent / report["isolated_copy"]).is_file())
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(record, backup.verify(self.snapshot))
        with self.assertRaisesRegex(backup.BackupError, "unused destination"):
            backup.restore(self.snapshot, self.restored)
        self.assertEqual(b"foreign wal", wal.read_bytes())

        retry = self.root / "retry" / "archive.sqlite3"
        retry.parent.mkdir()
        self.assertEqual("verified", backup.restore(self.snapshot, retry)["status"])

    def test_restore_refuses_foreign_manifest_appearing_during_publication(self):
        """A manifest created at the destination during publication is refused.

        The recheck in ``publish_new`` narrows but cannot eliminate the
        same-user check-then-act window: a reserved name created after the
        recheck passes could still appear beside the published archive.
        There is no atomic multi-name publish, so that residual is accepted;
        this test covers a manifest appearing before the recheck.
        """
        source = self.db_path.read_bytes()
        record = backup.create(self.db_path, self.snapshot)
        manifest = backup.manifest_path(self.restored)
        link = backup._link

        def race(staged, destination):
            link(staged, destination)
            if destination == self.restored:
                manifest.write_bytes(b"foreign manifest")

        with patch.object(backup, "_link", side_effect=race):
            with self.assertRaisesRegex(backup.RestoreFailed, "unused destination"):
                backup.restore(self.snapshot, self.restored)
        self.assertEqual(b"foreign manifest", manifest.read_bytes())
        self.assertFalse(self.restored.exists())
        report = json.loads(self.report.read_text())
        self.assertEqual("failed", report["status"])
        self.assertTrue((self.restored.parent / report["isolated_copy"]).is_file())
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(record, backup.verify(self.snapshot))
        with self.assertRaisesRegex(backup.BackupError, "unused destination"):
            backup.restore(self.snapshot, self.restored)
        self.assertEqual(b"foreign manifest", manifest.read_bytes())
        self.assertFalse(self.restored.exists())

        retry = self.root / "retry" / "archive.sqlite3"
        retry.parent.mkdir()
        self.assertEqual("verified", backup.restore(self.snapshot, retry)["status"])
        self.assertEqual(b"foreign manifest", manifest.read_bytes())

    def test_create_manifest_link_failure_retracts_pair_and_allows_retry(self):
        source = self.db_path.read_bytes()
        real_link = backup._link

        def fail(staged, destination):
            if destination == backup.manifest_path(self.snapshot):
                raise OSError("injected manifest link failure")
            return real_link(staged, destination)

        with patch.object(backup, "_link", side_effect=fail):
            with self.assertRaises(backup.BackupError):
                backup.create(self.db_path, self.snapshot)
        self.assertFalse(self.snapshot.exists())
        self.assertFalse(backup.manifest_path(self.snapshot).exists())
        self.assertEqual([], list(self.root.glob(".backup-*")))
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(app.SCHEMA_VERSION, backup.create(self.db_path, self.snapshot)["schema_version"])
        self.assertEqual(app.SCHEMA_VERSION, backup.verify(self.snapshot)["schema_version"])

    def test_create_temp_write_failures_leave_no_destination_and_allow_retry(self):
        source = self.db_path.read_bytes()
        real_write_json = backup._write_json

        def fail_manifest_write(path, data):
            if Path(path).name == "manifest":
                raise OSError("injected manifest write failure")
            return real_write_json(path, data)

        faults = (
            ("durable", patch.object(backup, "_durable", side_effect=OSError("injected fsync failure"))),
            ("manifest-write", patch.object(backup, "_write_json", side_effect=fail_manifest_write)),
        )
        for label, fault in faults:
            with self.subTest(label=label):
                snapshot = self.root / f"{label}.sqlite3"
                with fault:
                    with self.assertRaises(backup.BackupError):
                        backup.create(self.db_path, snapshot)
                self.assertFalse(snapshot.exists())
                self.assertFalse(backup.manifest_path(snapshot).exists())
                self.assertEqual([], list(self.root.glob(".backup-*")))
                self.assertEqual(source, self.db_path.read_bytes())
                self.assertEqual(app.SCHEMA_VERSION, backup.create(self.db_path, snapshot)["schema_version"])

    def test_create_staged_unlink_failure_retracts_pair_and_allows_retry(self):
        source = self.db_path.read_bytes()
        real_unlink = Path.unlink
        failed = []

        def flaky(path, *args, **kwargs):
            if path.name == "snapshot" and not failed:
                failed.append(True)
                raise OSError("injected staged unlink failure")
            return real_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", flaky):
            with self.assertRaises(backup.BackupError):
                backup.create(self.db_path, self.snapshot)
        self.assertEqual([True], failed)
        self.assertFalse(self.snapshot.exists())
        self.assertFalse(backup.manifest_path(self.snapshot).exists())
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(app.SCHEMA_VERSION, backup.create(self.db_path, self.snapshot)["schema_version"])

    def test_create_detects_source_identity_change_during_backup(self):
        source = self.db_path.read_bytes()
        moved = self.root / "moved.sqlite3"
        real_identity = backup._identity
        checks = []

        def replace_source(path, **options):
            if path == self.db_path and options.get("required", True):
                checks.append(True)
                if len(checks) == 2:
                    self.db_path.rename(moved)
                    self.db_path.write_bytes(b"external replacement")
            return real_identity(path, **options)

        with patch.object(backup, "_identity", side_effect=replace_source):
            with self.assertRaisesRegex(backup.BackupError, "changed identity during backup"):
                backup.create(self.db_path, self.snapshot)
        self.assertFalse(self.snapshot.exists())
        self.assertFalse(backup.manifest_path(self.snapshot).exists())
        self.assertEqual([], list(self.root.glob(".backup-*")))
        self.assertEqual(source, moved.read_bytes())
        self.assertEqual(b"external replacement", self.db_path.read_bytes())

    def test_create_refuses_destination_appearing_during_backup(self):
        source = self.db_path.read_bytes()
        real_durable = backup._durable

        def occupy(path):
            self.snapshot.write_bytes(b"foreign destination")
            return real_durable(path)

        with patch.object(backup, "_durable", side_effect=occupy):
            with self.assertRaisesRegex(backup.BackupError, "unused destination"):
                backup.create(self.db_path, self.snapshot)
        self.assertEqual(b"foreign destination", self.snapshot.read_bytes())
        self.assertFalse(backup.manifest_path(self.snapshot).exists())
        self.assertEqual(source, self.db_path.read_bytes())
        self.snapshot.unlink()
        self.assertEqual(app.SCHEMA_VERSION, backup.create(self.db_path, self.snapshot)["schema_version"])

    def test_restore_temp_copy_failure_records_failed_report_and_fresh_retry(self):
        source = self.db_path.read_bytes()
        record = backup.create(self.db_path, self.snapshot)

        def partial_copy(source_path, output):
            Path(output).write_bytes(b"partial copy")
            raise OSError("injected copy failure")

        with patch.object(backup, "_copy_snapshot", side_effect=partial_copy):
            with self.assertRaises(backup.RestoreFailed) as error:
                backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())
        report = json.loads(self.report.read_text())
        self.assertEqual("failed", report["status"])
        self.assertTrue((self.restored.parent / report["isolated_copy"]).is_file())
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(record, backup.verify(self.snapshot))
        # The preserved failure report occupies the same parent, so the
        # retry must use a fresh destination directory.
        with self.assertRaisesRegex(backup.BackupError, "unused destination"):
            backup.restore(self.snapshot, self.restored)
        self.assertEqual("failed", json.loads(self.report.read_text())["status"])
        retry = self.root / "retry" / "archive.sqlite3"
        retry.parent.mkdir()
        self.assertEqual("verified", backup.restore(self.snapshot, retry)["status"])

    def test_restore_staged_report_write_failure_publishes_no_database(self):
        source = self.db_path.read_bytes()
        record = backup.create(self.db_path, self.snapshot)
        real_write_json = backup._write_json

        def fail_report_write(path, data):
            if Path(path).name == "report":
                raise OSError("injected report write failure")
            return real_write_json(path, data)

        with patch.object(backup, "_write_json", side_effect=fail_report_write):
            with self.assertRaises(backup.RestoreFailed):
                backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())
        self.assertEqual("failed", json.loads(self.report.read_text())["status"])
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(record, backup.verify(self.snapshot))
        retry = self.root / "retry" / "archive.sqlite3"
        retry.parent.mkdir()
        self.assertEqual("verified", backup.restore(self.snapshot, retry)["status"])

    def test_restore_publish_sync_failure_retracts_database(self):
        source = self.db_path.read_bytes()
        record = backup.create(self.db_path, self.snapshot)
        real_sync = backup._sync_directory
        attempts = []

        def fail_first(directory):
            attempts.append(directory)
            if len(attempts) == 1:
                raise OSError("injected directory sync failure")
            return real_sync(directory)

        with patch.object(backup, "_sync_directory", side_effect=fail_first):
            with self.assertRaises(backup.RestoreFailed):
                backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())
        self.assertEqual("failed", json.loads(self.report.read_text())["status"])
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(record, backup.verify(self.snapshot))
        retry = self.root / "retry" / "archive.sqlite3"
        retry.parent.mkdir()
        self.assertEqual("verified", backup.restore(self.snapshot, retry)["status"])

    def test_restore_staged_unlink_failure_retracts_database(self):
        source = self.db_path.read_bytes()
        record = backup.create(self.db_path, self.snapshot)
        real_unlink = Path.unlink
        failed = []

        def flaky(path, *args, **kwargs):
            if path.name == "copy.sqlite3" and not failed:
                failed.append(True)
                raise OSError("injected staged unlink failure")
            return real_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", flaky):
            with self.assertRaises(backup.RestoreFailed):
                backup.restore(self.snapshot, self.restored)
        self.assertEqual([True], failed)
        self.assertFalse(self.restored.exists())
        report = json.loads(self.report.read_text())
        self.assertEqual("failed", report["status"])
        self.assertTrue((self.restored.parent / report["isolated_copy"]).is_file())
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(record, backup.verify(self.snapshot))
        retry = self.root / "retry" / "archive.sqlite3"
        retry.parent.mkdir()
        self.assertEqual("verified", backup.restore(self.snapshot, retry)["status"])

    def test_restore_lock_replacement_during_publication_retracts_database(self):
        """A stale lock identity appearing mid-publication refuses the publish."""
        source = self.db_path.read_bytes()
        record = backup.create(self.db_path, self.snapshot)
        lock = self.restored.with_name(self.restored.name + ".lock")
        real_link = backup._link

        def replace_lock(staged, destination):
            result = real_link(staged, destination)
            if destination == self.report:
                lock.unlink()
                lock.write_bytes(b"foreign lock")
                os.chmod(lock, 0o600)
            return result

        with patch.object(backup, "_link", side_effect=replace_lock):
            with self.assertRaisesRegex(backup.RestoreFailed, "changed during admission"):
                backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())
        self.assertEqual(b"foreign lock", lock.read_bytes())
        self.assertEqual("failed", json.loads(self.report.read_text())["status"])
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(record, backup.verify(self.snapshot))
        retry = self.root / "retry" / "archive.sqlite3"
        retry.parent.mkdir()
        self.assertEqual("verified", backup.restore(self.snapshot, retry)["status"])

    def test_restore_failure_report_link_failure_falls_back_to_isolated_report(self):
        record = backup.create(self.db_path, self.snapshot)
        real_link = backup._link

        def fail(staged, destination):
            if Path(staged).name == "failure":
                raise OSError("injected failure report link failure")
            return real_link(staged, destination)

        with (patch.object(backup, "_link", side_effect=fail),
              patch.object(backup, "check_derived", side_effect=backup.BackupError("fixture failure"))):
            with self.assertRaises(backup.RestoreFailed) as error:
                backup.restore(self.snapshot, self.restored)
        self.assertFalse(self.restored.exists())
        self.assertFalse(self.report.exists())
        isolated = Path(error.exception.report_path)
        self.assertTrue(isolated.is_file())
        self.assertEqual("failed", json.loads(isolated.read_text())["status"])
        self.assertEqual(record, backup.verify(self.snapshot))

    def test_interrupted_create_after_snapshot_link_leaves_refused_partial(self):
        source = self.db_path.read_bytes()
        manifest = backup.manifest_path(self.snapshot)
        code = f"""
import os
from pathlib import Path
from unittest.mock import patch
from flicker_chat import backup
manifest = Path({str(manifest)!r})
real_link = backup._link

def exit_before_manifest(staged, destination):
    if destination == manifest:
        os._exit(93)
    return real_link(staged, destination)

with patch.object(backup, "_link", side_effect=exit_before_manifest):
    backup.create({str(self.db_path)!r}, {str(self.snapshot)!r})
"""
        completed = subprocess.run([sys.executable, "-c", code], timeout=15)
        self.assertEqual(93, completed.returncode)
        self.assertTrue(self.snapshot.is_file())
        self.assertFalse(manifest.exists())
        self.assertEqual(1, len(list(self.root.glob(".backup-*/snapshot"))))
        self.assertEqual(2, self.snapshot.stat().st_nlink)
        partial = self.snapshot.read_bytes()
        self.assertGreater(len(partial), 0)
        with self.assertRaises(backup.BackupError):
            backup.verify(self.snapshot)
        with self.assertRaisesRegex(backup.BackupError, "no aliases"):
            app.initialize(self.snapshot)
        # Startup refused the partial instead of seeding or rewriting it.
        self.assertEqual(partial, self.snapshot.read_bytes())
        with self.assertRaises(backup.BackupError):
            backup.create(self.db_path, self.snapshot)
        self.assertEqual(source, self.db_path.read_bytes())
        retry = self.root / "retry.sqlite3"
        self.assertEqual(app.SCHEMA_VERSION, backup.create(self.db_path, retry)["schema_version"])

    def test_interrupted_restore_after_database_link_leaves_refused_partial(self):
        source = self.db_path.read_bytes()
        record = backup.create(self.db_path, self.snapshot)
        code = f"""
import os
from pathlib import Path
from unittest.mock import patch
from flicker_chat import backup
report = Path({str(self.report)!r})
real_link = backup._link

def exit_before_report(staged, destination):
    if destination == report and staged.name == "report":
        os._exit(95)
    return real_link(staged, destination)

with patch.object(backup, "_link", side_effect=exit_before_report):
    backup.restore({str(self.snapshot)!r}, {str(self.restored)!r})
"""
        completed = subprocess.run([sys.executable, "-c", code], timeout=15)
        self.assertEqual(95, completed.returncode)
        self.assertTrue(self.restored.is_file())
        self.assertFalse(self.report.exists())
        self.assertTrue(list(self.restored.parent.glob(".restore-*")))
        self.assertEqual(2, self.restored.stat().st_nlink)
        partial = self.restored.read_bytes()
        self.assertGreater(len(partial), 0)
        with self.assertRaisesRegex(backup.BackupError, "no aliases"):
            app.initialize(self.restored)
        # No silent empty-init trap: the partial is refused byte-for-byte.
        self.assertEqual(partial, self.restored.read_bytes())
        self.assertEqual(source, self.db_path.read_bytes())
        self.assertEqual(record, backup.verify(self.snapshot))
        retry = self.root / "retry" / "archive.sqlite3"
        retry.parent.mkdir()
        self.assertEqual("verified", backup.restore(self.snapshot, retry)["status"])
