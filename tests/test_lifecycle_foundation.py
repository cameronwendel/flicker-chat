"""Exercise the synchronization fixture against synthetic transaction state."""

import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.support.faults import FaultCheckpoint, InjectedFault


class FaultCheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "fixture.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE fixture (value TEXT NOT NULL)")
            db.execute("INSERT INTO fixture VALUES ('before')")

    def write(self, checkpoint):
        with closing(sqlite3.connect(self.path)) as db, db:
            checkpoint("before write")
            db.execute("UPDATE fixture SET value = 'after'")
            checkpoint("before commit")

    def read(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT value FROM fixture").fetchone()[0]

    def start_write(self, checkpoint):
        workers = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.addCleanup(checkpoint.release)
        return workers.submit(self.write, checkpoint)

    def test_released_operation_commits(self):
        checkpoint = FaultCheckpoint("before commit")
        writer = self.start_write(checkpoint)
        checkpoint.wait_until_reached()

        checkpoint("before commit")  # A competing callback does not block.
        self.assertFalse(writer.done())
        self.assertEqual(self.read(), "before")

        checkpoint.release()
        writer.result(timeout=5)
        self.assertEqual(self.read(), "after")

    def test_injected_fault_rolls_back_and_allows_a_later_write(self):
        checkpoint = FaultCheckpoint("before commit", fail=True)
        writer = self.start_write(checkpoint)
        checkpoint.wait_until_reached()
        checkpoint.release()

        with self.assertRaisesRegex(InjectedFault, "before commit"):
            writer.result(timeout=5)
        self.assertEqual(self.read(), "before")

        self.write(checkpoint)
        self.assertEqual(self.read(), "after")

    def test_missing_and_unreleased_checkpoints_time_out(self):
        checkpoint = FaultCheckpoint("before commit", timeout=0)
        checkpoint("before write")
        with self.assertRaisesRegex(TimeoutError, "did not reach"):
            checkpoint.wait_until_reached()
        with self.assertRaisesRegex(TimeoutError, "did not release"):
            checkpoint("before commit")
