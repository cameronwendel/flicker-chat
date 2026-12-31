"""Run a full archive growth check without network access or a model."""

from contextlib import closing
import unittest

from flicker_chat import memory


class ScaleTests(unittest.TestCase):
    def test_delayed_recall_through_ten_thousand(self):
        with closing(memory.connect(":memory:")) as db, db:
            memory.install(db)
            key = memory.create(db)
            sizes = []
            for number in range(1, 10_001):
                user = "The ferry is named Silverleaf." if number == 1 else f"Entry-{number:05}"
                request = memory.build(db, key, user)
                self.assertLessEqual(request["used"], memory.BUDGET)
                memory.append(db, key, user, "", request, "offline")
                if number in (100, 1000, 10_000):
                    trace = memory.build(db, key, "What did we name the ferry?")
                    self.assertEqual([1], [h["seq"] for h in trace["active"]])
                    self.assertIn("Silverleaf", str(trace["messages"]))
                    sizes.append(trace["used"])
            self.assertEqual(len(set(sizes)), 1)
