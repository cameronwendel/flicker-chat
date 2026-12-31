import io
import sqlite3
import sys
import tempfile
import threading
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from flicker_chat import __main__ as app, backup, memory
from tests.test_backup import make_archive


class StartupAdmissionTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temporary).resolve()
        self.path = self.root / "archive.sqlite3"

    def test_initialize_fresh_archive_and_reopen_without_writes_or_reseeding(self):
        app.initialize(self.path)
        self.assertEqual(0o600, self.path.stat().st_mode & 0o777)
        with closing(memory.connect(self.path)) as db, db:
            self.assertEqual(app.SCHEMA_VERSION, db.execute("PRAGMA user_version").fetchone()[0])
            sample, = db.execute("SELECT id FROM threads WHERE sample=1").fetchone()
            memory.delete(db, sample)
        app._current_schema()
        before = self.path.read_bytes()
        with patch.object(memory, "install", side_effect=AssertionError("ran an installer on reopen")):
            app.initialize(self.path)
        self.assertEqual(before, self.path.read_bytes())

    def test_failed_fresh_initialization_leaves_the_path_unoccupied_and_retryable(self):
        def fail(db):
            memory.create(db, "synthetic rolled-back row")
            raise RuntimeError("injected failure")

        with patch.object(memory, "seed", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                app.initialize(self.path)
        self.assertFalse(self.path.exists())
        self.assertFalse(list(self.root.glob(".initialize-*")))
        app.initialize(self.path)
        self.assertTrue(self.path.is_file())

    def test_failed_fresh_publication_durably_retracts_its_database(self):
        sync = backup._sync_directory
        published = []

        def fail_once(path):
            self.assertEqual(self.root, path)
            published.append(self.path.exists())
            if len(published) == 1:
                raise OSError("injected sync failure")
            sync(path)

        with patch.object(backup, "_sync_directory", side_effect=fail_once):
            with self.assertRaisesRegex(OSError, "injected sync failure"):
                app.initialize(self.path)
        self.assertEqual([True, False], published)
        self.assertFalse(self.path.exists())
        app.initialize(self.path)

    def test_initialize_refuses_foreign_reserved_name_appearing_during_publication(self):
        """A sidecar or manifest appearing mid-``initialize`` publication is refused.

        ``publish_new`` rechecks reserved names after linking, but that
        cannot eliminate the residual same-user check-then-act window after
        the recheck passes; no atomic multi-name publish exists. This test
        covers names appearing before the recheck, inherited via publish_new.
        """
        link = backup._link
        for label, suffix in (("wal", "-wal"), ("manifest", ".manifest.json")):
            with self.subTest(label=label):
                root = self.root / label
                root.mkdir()
                path = root / "archive.sqlite3"
                foreign = path.with_name(path.name + suffix)

                def race(staged, destination, _path=path, _foreign=foreign):
                    link(staged, destination)
                    if destination == _path:
                        _foreign.write_bytes(b"foreign reserved name")

                with patch.object(backup, "_link", side_effect=race):
                    with self.assertRaisesRegex(backup.BackupError, "unused destination"):
                        app.initialize(path)
                self.assertFalse(path.exists())
                self.assertEqual(b"foreign reserved name", foreign.read_bytes())
                self.assertFalse(list(root.glob(".initialize-*")))
                with self.assertRaisesRegex(backup.BackupError, "unused destination"):
                    app.initialize(path)
                self.assertFalse(path.exists())
                self.assertEqual(b"foreign reserved name", foreign.read_bytes())
                self.assertFalse(list(root.glob(".initialize-*")))

    def test_prior_receipts_open_without_migration_until_cross_chat_requested(self):
        app.initialize(self.path)
        with closing(memory.connect(self.path)) as db, db:
            db.execute("DROP TABLE cross_answer_evidence")
            key = db.execute("SELECT id FROM threads").fetchone()[0]
            self.assertTrue(memory.history(db, key)[-1]["evidence"])
        before = self.path.read_bytes()
        app.initialize(self.path)
        with self.assertRaises(backup.BackupRequired):
            app.initialize(self.path, cross_chat=True)
        self.assertEqual(before, self.path.read_bytes())

    def test_current_schema_drift_and_lexical_migration_are_refused_immutably(self):
        variants = (
            ("missing index", "DROP INDEX archive_dates"),
            ("changed trigger", "DROP TRIGGER vector_edit; CREATE TRIGGER vector_edit AFTER UPDATE ON turns "
                                "BEGIN SELECT 1; END"),
            ("stale lexical version", "UPDATE recall_meta SET value='2' WHERE key='token_version'"),
        )
        for ordinal, (name, script) in enumerate(variants):
            with self.subTest(name=name):
                path = self.root / f"drift-{ordinal}.sqlite3"
                make_archive(path)
                with closing(sqlite3.connect(path)) as db:
                    db.executescript(script)
                before = path.read_bytes()
                with self.assertRaisesRegex(backup.BackupRequired, "fresh copy"):
                    app.initialize(path)
                self.assertEqual(before, path.read_bytes())

    def test_old_writer_can_resume_against_original_after_upgrade_is_refused(self):
        make_archive(self.path)
        with closing(sqlite3.connect(self.path)) as older:
            older.execute("PRAGMA user_version=1")
            before = self.path.read_bytes()
            with self.assertRaisesRegex(backup.BackupRequired, r"Stop any older Flicker Chat process"):
                app.initialize(self.path)
            self.assertEqual(before, self.path.read_bytes())
            with older:
                older.execute("INSERT INTO threads(id,title) VALUES ('old-process', 'Still using the old archive')")
            self.assertEqual(1, older.execute("PRAGMA user_version").fetchone()[0])
        with closing(memory.connect(self.path)) as db:
            self.assertEqual("Still using the old archive", memory.thread(db, "old-process")["title"])

    def test_rejects_newer_archive_and_never_seeds_existing_empty_file(self):
        make_archive(self.path)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(f"PRAGMA user_version={app.SCHEMA_VERSION + 1}")
        before = self.path.read_bytes()
        with self.assertRaisesRegex(backup.BackupError, "newer version"):
            app.initialize(self.path)
        self.assertEqual(before, self.path.read_bytes())
        empty = self.root / "empty.sqlite3"
        empty.touch()
        with self.assertRaises(backup.BackupRequired):
            app.initialize(empty)
        self.assertEqual(b"", empty.read_bytes())

    def test_cli_busy_or_legacy_archive_stops_before_http_bind(self):
        make_archive(self.path)

        def run():
            with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exit_code:
                app.main()
            self.assertEqual(1, exit_code.exception.code)
            return stderr.getvalue()

        with (patch.object(sys, "argv", ["flicker_chat", "--db", str(self.path), "--port", "0"]),
              patch.object(app, "ThreadingHTTPServer", side_effect=AssertionError("HTTP bound before admission"))):
            with backup.lease(self.path):
                self.assertIn("already open in another Flicker Chat process", run())
            with closing(sqlite3.connect(self.path)) as db:
                db.execute("PRAGMA user_version=1")
            self.assertIn("--upgrade-from OLD --db NEW --recovery-backup BACKUP", run())

    def test_serving_open_cannot_recreate_a_missing_archive_during_open(self):
        app.initialize(self.path)
        with backup.lease(self.path) as admission:
            original_open = memory.connect

            def remove_then_open(*args, **kwargs):
                self.path.rename(self.root / "moved.sqlite3")
                return original_open(*args, **kwargs)

            with patch.object(memory, "connect", side_effect=remove_then_open):
                with self.assertRaises(sqlite3.OperationalError), app._open_archive(admission):
                    self.fail("archive was recreated after it disappeared")
            self.assertFalse(self.path.exists())

    def test_serving_open_checks_identity_after_open_before_use(self):
        app.initialize(self.path)
        replacement = self.root / "replacement.sqlite3"
        make_archive(replacement)
        with backup.lease(self.path) as admission:
            original_open = memory.connect

            def replace_then_open(*args, **kwargs):
                replacement.replace(self.path)
                return original_open(*args, **kwargs)

            with patch.object(memory, "connect", side_effect=replace_then_open):
                with self.assertRaisesRegex(backup.BackupError, "changed"), app._open_archive(admission):
                    self.fail("a changed archive was admitted")

    def test_slow_request_body_has_an_absolute_deadline(self):
        handler = object.__new__(app.Handler)
        handler.connection = Mock()
        handler.connection.gettimeout.return_value = 30
        handler.rfile = Mock()
        handler.rfile.read1.return_value = b"x"
        with patch.object(app.time, "monotonic", side_effect=(10, 10, 25, 40)):
            with self.assertRaises(TimeoutError):
                handler.read_body(3)
        self.assertEqual(2, handler.rfile.read1.call_count)
        self.assertEqual([30, 15, 30], [args[0] for args, _ in handler.connection.settimeout.call_args_list])

    def test_lease_is_held_during_http_bind_worker_join_and_http_close(self):
        bind_checked = threading.Event()
        worker_entered, release_worker = threading.Event(), threading.Event()
        serve_returned = threading.Event()
        close_entered, release_http = threading.Event(), threading.Event()
        errors = []
        fixture = self

        class Server:
            server_port = 0

            def __init__(self, address, handler):
                fixture.assertTrue(fixture.path.is_file())
                with fixture.assertRaises(backup.DatabaseBusy), backup.lease(fixture.path):
                    fixture.fail("HTTP bound without the process lease")
                bind_checked.set()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                fixture.assertFalse(self.daemon_threads)
                close_entered.set()
                fixture.assertTrue(release_http.wait(5))

            def serve_forever(self):
                fixture.assertTrue(worker_entered.wait(5))
                serve_returned.set()

        def work(db, settings):
            worker_entered.set()
            if not release_worker.wait(5):
                errors.append("embedding worker was not released")
            return 0

        def start():
            try:
                app.main()
            except BaseException as exc:
                errors.append(exc)

        argv = ["flicker_chat", "--db", str(self.path), "--port", "0", "--embedding-model", "fixture"]
        with (patch.object(app, "ThreadingHTTPServer", Server), patch.object(app.semantic, "run_pending", work),
              patch.object(sys, "argv", argv), redirect_stdout(io.StringIO())):
            thread = threading.Thread(target=start)
            thread.start()
            try:
                self.assertTrue(bind_checked.wait(5))
                self.assertTrue(serve_returned.wait(5))
                self.assertFalse(close_entered.is_set())
                with self.assertRaises(backup.DatabaseBusy), backup.lease(self.path):
                    self.fail("startup lease released before its worker stopped")
                release_worker.set()
                self.assertTrue(close_entered.wait(5))
                with self.assertRaises(backup.DatabaseBusy), backup.lease(self.path):
                    self.fail("startup lease released before HTTP close finished")
            finally:
                release_worker.set()
                release_http.set()
                thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertEqual([], errors)
        with backup.lease(self.path):
            pass
