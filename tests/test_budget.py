import unittest

from flicker_chat import memory
from flicker_chat.budget import Budget


class BudgetTests(unittest.TestCase):
    def test_fallback_auto_and_override(self):
        self.assertEqual(Budget().public(), dict(context=0, max_output=512, target=0,
                                                 limit=8192, unit="bytes"))
        self.assertEqual(512, Budget(context=2048).limit)
        self.assertEqual(819, Budget(context=8192).limit)
        self.assertEqual(4096, Budget(context=128000).limit)
        self.assertEqual(600, Budget(context=8192, max_output=7592).limit)
        self.assertEqual(7680, Budget(context=8192, target=7680).limit)

    def test_invalid_options(self):
        for options in (dict(context=2047), dict(context=-1), dict(context=4096.0),
                        dict(max_output=63), dict(max_output="512"), dict(target=False),
                        dict(target=512), dict(context=2048, target=511),
                        dict(context=2048, max_output=1537), dict(context=2048, target=1537)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Budget(**options)

    def test_estimate_includes_utf8_and_template_allowance(self):
        data = "abcd💡船".encode()
        self.assertEqual(11, Budget().measure(data, 2))
        self.assertEqual(2 + 7 + 32 + 16, Budget(4096).measure(data, 2))


class PackingTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)

    def pack(self, text, budget):
        result = memory.build(self.db, self.key, text, budget=budget)
        messages = result["messages"]
        data = memory.encode(messages)
        self.assertTrue(messages[-1]["content"].endswith(text))
        self.assertEqual(len(data), result["bytes"])
        self.assertEqual(budget.unit, result["unit"])
        self.assertEqual(budget.limit, result["budget"])
        self.assertEqual(budget.measure(data, len(messages)), result["used"])
        self.assertEqual(result["base"] + result["hot_size"] + result["active_size"],
                         result["used"])
        self.assertLessEqual(result["used"], budget.limit)
        return result

    def test_large_input_requires_sufficient_window(self):
        text = "Archive notes. " * 1000
        for budget in (Budget(), Budget(context=128000)):
            with self.assertRaisesRegex(ValueError, "Message too long"):
                self.pack(text, budget)
        result = self.pack(text, Budget(context=128000, target=8192))
        self.assertGreater(result["bytes"], 8192)
        self.assertEqual("estimated tokens", result["unit"])
        self.assertEqual([], memory.history(self.db, self.key))

    def test_unicode_clipping_and_exact_fit(self):
        budget = Budget(context=2048, max_output=64, target=512)
        for i in range(6):
            text = f"Skylark {i} " + '🌒船"\\\n' * 10
            trace = self.pack(text, budget)
            memory.append(self.db, self.key, text, "αβγ" * 120, trace, "model")
        result = self.pack("Skylark?", budget)
        self.assertTrue(result["hot"])
        self.assertTrue(all(h["clipped"] for h in result["hot"]))
        self.assertTrue(result["skipped"])
        # Leave no room for even one extra message.
        remaining = budget.limit - result["base"]
        exact = self.pack("Skylark?" + " " * (3 * remaining), budget)
        self.assertEqual(512, exact["base"])
        self.assertEqual([], exact["hot"])
        self.assertEqual([], exact["active"])
        self.assertEqual(2, len(exact["messages"]))
        with self.assertRaisesRegex(ValueError, "estimated tokens"):
            self.pack("Skylark?" + " " * (3 * remaining) + "💡", budget)

    def test_short_evidence_returns_space_to_recent_turn(self):
        budget = Budget(context=8192)
        for text in ("The ferry is Silverleaf.", "First", "Second", "Third"):
            trace = self.pack(text, budget)
            reply = "Noted." if trace["seq"] == 1 else "waves " * 500
            memory.append(self.db, self.key, text, reply, trace, "model")
        # A short note should release most of the evidence reservation.
        result = self.pack("Ferry?", budget)
        self.assertTrue(result["active"])
        self.assertGreater(result["hot_size"], (budget.limit - result["base"]) * 2 // 3)
