"""Inspect the actual packed request and isolate feedback by receipt kind."""
import json
import unittest
from unittest.mock import patch

from flicker_chat import knowledge, ledger, memory, recall
from flicker_chat.budget import Budget


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)

    def build(self, query="Anything else?", **kw):
        return memory.build(self.db, self.key, query, **kw)

    def add(self, text, key=None, **options):
        key = key or self.key
        trace = memory.build(self.db, key, text, **options)
        memory.append(self.db, key, text, "OK", trace, "model")
        return trace

    def test_window_preserves_index_and_deduplicates(self):
        for i in range(10):
            self.add(f"Orbit{i} memo")
        for half_life, window in ((2, 3), (3, 4), (4, 6), (6, 8)):
            result = self.build("Orbit4?", half_life=half_life)
            self.assertEqual(window, len(result["hot"]))
            self.assertAlmostEqual(.5, result["hot"][half_life]["retention"])
            self.assertEqual(1, str(result["messages"]).count("Orbit4 memo"))
            self.assertEqual(window, result["plan"]["window"])
        self.assertEqual([5], [h["seq"] for h in self.build("Orbit4?")["active"]])
        for bad in (True, 2.0, 1, 100, "2"):
            with self.assertRaises(ValueError):
                self.build(half_life=bad)

    def test_correction_records_both_attempts_without_text(self):
        self.add("Keep shipment TC-514 near the library")
        self.add("Send it to Milwaukee instead. " + "Ω" * 1000)
        ledger.supersede(self.db, self.key, 1, 2)
        for t in ("pause", "break", "later"):
            self.add(t)
        for budget in (Budget(8192, target=1200), Budget(8192, target=1024)):
            result = self.build("Where does TC-514 go?", budget=budget)
            plan = result["plan"]
            self.assertEqual(result["used"], sum(plan["allocation"].values()))
            self.assertEqual(budget.limit, plan["used"] + plan["remaining"])
            self.assertNotIn("Milwaukee", json.dumps(plan))
            self.assertNotIn("TC-514", json.dumps(plan))
            attempts = [d for d in plan["decisions"] if d["stage"] == "correction"]
            self.assertEqual(["over budget", "kept"], [d["action"] for d in attempts])
            self.assertGreater(attempts[0]["cost"], attempts[0]["room"])
            self.assertLessEqual(attempts[1]["cost"], attempts[1]["room"])
            self.assertIn("Milwaukee", str(result["messages"]))
            self.assertNotIn("replacement excerpt", str(result["messages"]))

    def test_fusion_checks_visible_identifier_after_clipping(self):
        # Simulate a vector-only result whose matching code is far beyond its excerpt.
        self.add("Dispatch PX-123 to Denver. " + "filler " * 100 + "PX-124 went to Oslo.")
        for text in ("pause", "later", "yes"):
            self.add(text)
        row = memory.source(self.db, self.key, 1)
        hit = dict(recall.excerpt_card(row, [], .92), semantic=True)
        with patch.object(recall, "search", return_value=([], [])):
            result = self.build("Destination PX-124?", vector_hits=[hit])
        self.assertNotIn("Denver", str(result["messages"]))
        self.assertIn("Oslo", str(result["messages"]))
        self.assertEqual("semantic", result["active"][0]["match"])
        self.assertGreater(result["evidence"][-2]["start"], 0)

    def test_separated_identifiers_cannot_be_shown_together(self):
        self.add("PX-123 starts here. " + "filler " * 100 + "PX-124 ends here.")
        for text in ("pause", "later", "yes"):
            self.add(text)
        row = memory.source(self.db, self.key, 1)
        hit = dict(recall.excerpt_card(row, [], .92), semantic=True)
        with patch.object(recall, "search", return_value=([], [])):
            trace = self.build("Compare PX-123 and PX-124", vector_hits=[hit])
        self.assertFalse(trace["active"])
        self.assertFalse(trace["skipped"])
        self.assertTrue(any(d["reason"] == "identifiers cannot fit together"
                            for d in trace["plan"]["decisions"]))

    def test_partial_vector_identifier_cannot_outvote_complete_match(self):
        for text in ("RX-11 and RX-12 are both green", "RX-11 and RX-19 are red",
                     "pause", "later", "yes"):
            self.add(text)
        hits = [dict(recall.excerpt_card(memory.source(self.db, self.key, i), [], .95), semantic=True)
                for i in (2, 1)]
        result = self.build("Compare RX-11 and RX-12", vector_hits=hits)
        self.assertEqual([1], [h["seq"] for h in result["active"]])
        self.assertEqual("lexical and semantic", result["active"][0]["match"])
        self.assertNotIn("RX-19", str(result["messages"]))

    def test_association_vote_only_changes_eligible_links(self):
        for text in ("Orchid launch needs amber approval", "The cap is 42 credits", "Close on Friday",
                     "pause", "later", "yes"):
            self.add(text)
        a = knowledge.add(self.db, self.key, 1, "decision", "amber approval")
        b = knowledge.add(self.db, self.key, 2, "constraint", "42 credits")
        c = knowledge.add(self.db, self.key, 3, "constraint", "Friday")
        knowledge.link(self.db, self.key, a, b, "supports")
        knowledge.link(self.db, self.key, a, c, "supports")
        query = "Orchid launch amber approval?"
        trace = self.add(query, associations=True)
        self.assertEqual(2, trace["active"][-1]["seq"])
        vote = dict(answer=trace["seq"], turn=2, useful=False)
        result = self.build(query, associations=True, ratings=[vote])
        self.assertEqual(3, result["active"][-1]["seq"])
        self.assertTrue(any(d.get("rating") == "not useful" and d["action"] == "held"
                            for d in result["plan"]["decisions"]))
        self.assertFalse(any(h.get("association") for h in self.build(query, ratings=[vote])["active"]))

    def test_cross_vote_needs_verified_receipt_and_cannot_expand_scope(self):
        matches = []
        for text in ("Cedar Bay uses yellow", "Cedar Bay closes in June"):
            foreign = memory.create(self.db)
            self.add(text, key=foreign)
            row = memory.history(self.db, foreign)[0]
            matches.append(dict(row=row, reason="Matching words"))
        query = "Cedar Bay?"
        trace = self.add(query, other_chats=lambda _: matches)
        vote = dict(answer=trace["seq"], turn=matches[1]["row"]["id"], useful=True)
        result = self.build(query, other_chats=lambda _: matches, ratings=[vote])
        self.assertEqual(vote["turn"], result["active"][0]["turn_id"])
        self.assertEqual("useful", result["active"][0]["feedback"])
        self.assertFalse(self.build(query, ratings=[vote])["active"])
        self.db.execute("UPDATE turns SET user='changed' WHERE id=?", (vote["turn"],))
        stale = self.build(query, other_chats=lambda _: matches, ratings=[vote])
        self.assertNotIn("feedback", str(stale["active"]))
