"""Integer reservations against temporary synthetic run stores."""
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from flicker_chat import memory, runs, spend


class SpendTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "db"
        self.db = memory.connect(self.path)
        self.addCleanup(self.db.close)
        runs.install(self.db)
        self.run = runs.submit(self.db, "fake", "submission")
        self.a = "USD:run"
        self.b = "USD:project"
        spend.create_envelope(self.db, self.a, 100)
        spend.create_envelope(self.db, self.b, 60)

    def test_atomic_multi_envelope_and_duplicate(self):
        with self.assertRaises(spend.SpendDenied):
            spend.reserve(self.db, self.run, "a", [self.a, self.b], upper_bound=61)
        self.assertEqual(self.db.execute("SELECT count(*) FROM run_reservations").fetchone()[0], 0)
        spend.reserve(self.db, self.run, "a", [self.a, self.b], upper_bound=60)
        with self.assertRaises(spend.SpendDenied):
            spend.reserve(self.db, self.run, "a", [self.a], upper_bound=0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM run_reservations").fetchone()[0], 2)

    def test_unknown_cost_and_currency_fail_closed(self):
        for bound in (None, -1, 1.5, True, 2**63):
            with self.subTest(bound=bound), self.assertRaises(spend.SpendDenied):
                spend.reserve(self.db, self.run, "a", [self.a], upper_bound=bound)
        spend.create_envelope(self.db, "EUR:project", 100)
        for env in ([self.a, "EUR:project"], [self.a, self.a], [], ["USD:missing"]):
            with self.subTest(env=env), self.assertRaises(spend.SpendDenied):
                spend.reserve(self.db, self.run, "a", env, upper_bound=0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM run_reservations").fetchone()[0], 0)

    def test_uncertain_remains_charged_across_reopen(self):
        spend.reserve(self.db, self.run, "a", [self.a, self.b], upper_bound=60)
        self.assertEqual(spend.mark_uncertain(self.db, self.run, "a"), "uncertain_charged")
        with closing(memory.connect(self.path)) as reopened:
            with self.assertRaises(spend.SpendDenied):
                spend.reserve(reopened, self.run, "b", [self.b], upper_bound=1)
            with self.assertRaises(spend.SpendDenied):
                spend.release(reopened, self.run, "a", known_not_dispatched=False)
            self.assertEqual(spend.settle(reopened, self.run, "a", 20), "settled")
            spend.reserve(reopened, self.run, "b", [self.b], upper_bound=40)
        with self.assertRaises(spend.SpendDenied):
            spend.settle(self.db, self.run, "a", 0)

    def test_release_and_overage(self):
        spend.reserve(self.db, self.run, "a", [self.a, self.b], upper_bound=50)
        spend.release(self.db, self.run, "a", known_not_dispatched=True)
        spend.reserve(self.db, self.run, "b", [self.a, self.b], upper_bound=40)
        self.assertEqual(spend.settle(self.db, self.run, "b", 41), "overage")
        with self.assertRaises(spend.SpendDenied):
            spend.reserve(self.db, self.run, "c", [self.b], upper_bound=0)
        with self.assertRaises(spend.SpendDenied):
            spend.reserve(self.db, self.run, "a", [self.a], upper_bound=1)

    def test_contenders_cannot_both_reserve_last_units(self):
        barrier = threading.Barrier(2)

        def contend(action):
            with closing(memory.connect(self.path)) as db:
                barrier.wait(timeout=5)
                try:
                    spend.reserve(db, self.run, action, [self.a, self.b], upper_bound=60)
                    return True
                except spend.SpendDenied:
                    return False

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(contend, ("one", "two")))
        self.assertEqual(sorted(results), [False, True])


if __name__ == "__main__":
    unittest.main()
