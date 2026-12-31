"""Exercise maintenance admission with disposable archives and no listener."""

import argparse
import io
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from pathlib import Path
from socketserver import ThreadingMixIn
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import __main__ as app, backup, memory
from tests.support.faults import FaultCheckpoint
from tests.test_backup import make_archive


class AdmissionFaultTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(temporary).resolve()
        self.source = self.root / "source.sqlite3"
        self.snapshot = self.root / "backup.sqlite3"
        make_archive(self.source)

    def competing_cli(self, *args):
        code = """
from unittest.mock import patch
from flicker_chat import __main__ as app
with patch.object(app, 'ThreadingHTTPServer', side_effect=AssertionError('CLI unexpectedly bound HTTP')):
    app.main()
"""
        return subprocess.run(
            [sys.executable, "-c", code, "--db", str(self.source), *map(str, args)],
            capture_output=True, text=True, timeout=5,
        )

    def test_backup_holds_admission_until_publication_finishes(self):
        manifest = backup.manifest_path(self.snapshot)
        checkpoint = FaultCheckpoint("before manifest")
        link = backup._link

        def link_at_checkpoint(staged, destination):
            if destination == manifest:
                checkpoint("before manifest")
            link(staged, destination)

        def backup_archive():
            options = SimpleNamespace(db=self.source, backup_to=self.snapshot, restore_from=None,
                                      upgrade_from=None, recovery_backup=None)
            with redirect_stdout(io.StringIO()) as output:
                app.run_maintenance(argparse.ArgumentParser(), options)
            return output.getvalue()

        self.enterContext(patch.object(backup, "_link", side_effect=link_at_checkpoint))
        pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.addCleanup(checkpoint.release)
        first = pool.submit(backup_archive)
        checkpoint.wait_until_reached()
        self.assertTrue(self.snapshot.is_file())
        self.assertFalse(manifest.exists())

        second_snapshot = self.root / "second.sqlite3"
        result = self.competing_cli("--backup-to", second_snapshot)
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("already open in another Flicker Chat process", result.stderr)
        self.assertFalse(second_snapshot.exists())
        self.assertFalse(backup.manifest_path(second_snapshot).exists())

        checkpoint.release()
        self.assertIn("Verified unencrypted backup", first.result(timeout=5))
        self.assertEqual(app.SCHEMA_VERSION, backup.verify(self.snapshot)["schema_version"])
        with backup.lease(self.source) as admission:
            admission.assert_identity()

    def test_publication_sync_failure_retracts_the_pair_and_allows_retry(self):
        source_bytes = self.source.read_bytes()
        manifest = backup.manifest_path(self.snapshot)
        sync_directory = backup._sync_directory
        sync_attempts = []

        def fail_sync(directory):
            self.assertEqual(self.root, directory)
            sync_attempts.append((self.snapshot.is_file(), manifest.is_file()))
            if len(sync_attempts) == 1:
                raise OSError("synthetic directory sync failure")
            sync_directory(directory)

        with backup.lease(self.source), patch.object(backup, "_sync_directory", side_effect=fail_sync):
            with self.assertRaises(backup.BackupError):
                backup.create(self.source, self.snapshot)
        self.assertEqual([(True, True), (False, False)], sync_attempts)
        self.assertFalse(self.snapshot.exists())
        self.assertFalse(manifest.exists())
        self.assertEqual(source_bytes, self.source.read_bytes())

        with backup.lease(self.source):
            record = backup.create(self.source, self.snapshot)
        self.assertEqual(record, backup.verify(self.snapshot))

    def test_second_startup_is_refused_until_a_request_thread_drains(self):
        checkpoint = FaultCheckpoint("request before commit")
        closing_server = Event()
        source = self.source

        class SocketlessServer:
            server_port = 0

            def __init__(self, _address, _handler):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                self.server_close()

            def server_close(self):
                closing_server.set()

            def finish_request(self, _request, _address):
                with closing(memory.connect(source)) as db, db:
                    memory.create(db, "Synthetic in-flight request")
                    checkpoint("request before commit")

            def shutdown_request(self, _request):
                pass

            def serve_forever(self):
                self.process_request(None, None)
                checkpoint.wait_until_reached()
                raise KeyboardInterrupt

        class ThreadedServer(ThreadingMixIn, SocketlessServer):
            daemon_threads = True  # Match ThreadingHTTPServer's defaults.

        def start():
            with redirect_stdout(io.StringIO()):
                app.main()

        self.enterContext(patch.object(app, "ThreadingHTTPServer", ThreadedServer))
        self.enterContext(patch.object(sys, "argv", ["flicker_chat", "--db", str(source)]))
        pool = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.addCleanup(checkpoint.release)
        first = pool.submit(start)
        self.assertTrue(closing_server.wait(5))

        result = self.competing_cli()
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("already open in another Flicker Chat process", result.stderr)

        checkpoint.release()
        first.result(timeout=5)
        with backup.lease(source), closing(memory.connect(source)) as db:
            self.assertIsNotNone(db.execute(
                "SELECT id FROM threads WHERE title='Synthetic in-flight request'"
            ).fetchone())
