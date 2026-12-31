"""Independent watchdog tests using temporary SQLite and synthetic workers."""
import tempfile
import threading
import unittest
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

from flicker_chat import memory, runs, watchdog, worker


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "runs.sqlite3"
        with self.open_db() as db:
            runs.install(db)

    @contextmanager
    def open_db(self):
        with closing(memory.connect(self.path)) as db:
            yield db

    def test_reconciles_while_worker_is_stuck(self):
        entered, release, swept = threading.Event(), threading.Event(), threading.Event()
        targets = []
        with self.open_db() as db:
            run = runs.submit(db, worker.KIND, "stuck")

        def stuck(db, verify, *, run=None):
            job = runs.claim_next(db, worker.KIND, admit=lambda _: True, lease_ms=20)
            if job is None:
                return False
            entered.set()
            release.wait(5)
            return False

        original_sweep = runs.sweep
        def observe_sweep(db, **kwargs):
            count = original_sweep(db, **kwargs)
            if targets and all(runs.get(db, target)["state"] in ("uncertain", "cancelled")
                               for target in targets):
                swept.set()
            return count

        service = worker.Worker(self.open_db, lambda: None)
        service.watchdog.interval = 0.01
        with patch.object(worker, "advance", side_effect=stuck), patch.object(runs, "sweep", side_effect=observe_sweep):
            try:
                service.start()
                self.assertTrue(entered.wait(3))
                with self.open_db() as db:
                    queued = runs.submit(db, "queued-test", "expired-queued", clock=lambda: 1, timeout_ms=1)
                    waiting = runs.submit(db, "waiting-test", "expired-wait")
                    job = runs.claim_next(db, "waiting-test", admit=lambda _: True)
                    runs.pause(db, job, {"wait": True})
                    with runs.transaction(db):
                        db.execute("UPDATE runs SET deadline_ms=2 WHERE id=?", (waiting,))
                    targets.extend((run, queued, waiting))
                self.assertTrue(swept.wait(3))
                with self.open_db() as db:
                    self.assertEqual(runs.get(db, run)["state"], "uncertain")
                    self.assertEqual(runs.get(db, queued)["state"], "cancelled")
                    self.assertEqual(runs.get(db, waiting)["state"], "cancelled")
            finally:
                release.set()
                service.close()
        self.assertFalse(service.thread.is_alive())
        self.assertFalse(service.watchdog.thread.is_alive())
        self.assertFalse(service.failure)

    def test_failed_verification_does_not_sweep(self):
        failed = threading.Event()
        with self.open_db() as db:
            run = runs.submit(db, "test", "expired", clock=lambda: 1, timeout_ms=1)

        def verify():
            raise RuntimeError("Archive association mismatch")

        dog = watchdog.Watchdog(self.open_db, verify, failed.set, interval=0.01)
        try:
            dog.start()
            self.assertTrue(failed.wait(3))
        finally:
            dog.close()
        with self.open_db() as db:
            self.assertEqual(runs.get(db, run)["state"], "queued")
        self.assertFalse(dog.thread.is_alive())

    def test_watchdog_failure_stops_worker(self):
        broken = threading.Event()
        def verify():
            if broken.is_set():
                raise RuntimeError("Archive association mismatch")
        service = worker.Worker(self.open_db, verify)
        service.watchdog.interval = 0.01
        try:
            service.start()
            broken.set()
            self.assertTrue(service.stopped.wait(3))
            # The worker may also observe the failure; either path must stop it.
            service.watchdog.thread.join(3)
            self.assertFalse(service.watchdog.thread.is_alive())
        finally:
            service.close()
        self.assertTrue(service.failure)


if __name__ == "__main__":
    unittest.main()
