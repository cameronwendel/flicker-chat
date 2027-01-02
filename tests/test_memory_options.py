"""Budget pressure, short exchanges and opt-in tab ratings."""
import threading
import unittest

from flicker_chat import ledger, memory, recall, send
from flicker_chat.budget import Budget
from flicker_chat.settings import Connection, EmbeddingConnection


class MemoryOptionsTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)

    def insert(self, user, reply="OK"):
        trace = self.build(user)
        memory.append(self.db, self.key, user, reply, trace, "model")
        return trace

    def build(self, query="What else?", **kwargs):
        return memory.build(self.db, self.key, query, **kwargs)

    def test_floor_reuses_actual_room_and_protects_older_cues(self):
        self.insert("Atlas contract " + "A" * 450, "B" * 290)
        self.insert("What changed?", "Testing is complete.")
        self.insert("New plan " + "🌱" * 21, "C" * 187)
        budget = Budget(4096, target=512)
        trace = self.build(budget=budget)
        self.assertEqual([False, False], [h["clipped"] for h in trace["hot"][:2]])
        self.assertEqual(trace["used"], budget.measure(memory.encode(trace["messages"]), len(trace["messages"])))
        self.assertLessEqual(trace["used"], budget.limit)
        self.assertEqual(trace["used"], sum(trace[k] for k in ("system_size","input_size","hot_size","active_size")))
        self.assertIn("Atlas contract", str(self.build("Atlas contract?", budget=budget)["messages"]))

    def test_oversize_last_exchange_preserves_clipping_fallback(self):
        self.insert("A" * 1600, "B" * 1800)
        trace = self.build(budget=Budget(4096, target=512))
        self.assertTrue(trace["hot"][0]["clipped"])
        self.assertTrue(all(ref["clipped"] for ref in trace["evidence"]))
        self.assertLessEqual(trace["used"], 512)

    def test_extension_is_opt_in_and_never_duplicates_or_replaces_a_source(self):
        for msg in ("Zircon shelf", "Done", "Going", "Bye"):
            self.insert(msg)
        basic = self.build()
        self.assertFalse(basic["expanded"])
        extra = self.build(extend_recent=True)
        self.assertTrue(extra["expanded"])
        self.assertEqual([4,3,2,1], [h["seq"] for h in extra["hot"]])
        self.assertEqual(["user","assistant"], [r["role"] for r in extra["evidence"] if r["seq"] == 1])
        self.assertEqual(extra["messages"][1]["content"], "Zircon shelf")
        self.assertFalse(self.build(extend_recent=True, recent_only=True)["expanded"])
        match = self.build("Zircon shelf?", extend_recent=True)
        self.assertEqual(1, str(match["messages"]).count("Zircon shelf\""))
        self.assertFalse(match["expanded"])
        ledger.supersede(self.db, self.key, 1, 2)
        self.assertFalse(self.build(extend_recent=True)["expanded"])

    def test_extension_respects_density_and_exact_remaining_budget(self):
        for msg in ("earlier", "A", "B", "C"):
            self.insert(msg)
        query = "X" * 755
        trace = self.build(query, extend_recent=True, budget=Budget(4096, target=512))
        self.assertFalse(trace["expanded"])
        self.assertLessEqual(trace["used"], 512)
        self.insert("D" * 600)
        self.assertFalse(self.build(extend_recent=True)["expanded"])

    def test_feedback_requires_a_receipt_and_shared_terms(self):
        for text in ("Sable route uses red.", "Sable route uses blue.", "pause", "okay", "later"):
            self.insert(text)
        original = self.insert("Sable route?")
        order = [h["turn_id"] for h in original["active"]]
        self.assertEqual(2, len(order))
        vote = dict(answer=6, turn=order[-1], useful=True)
        ranked = self.build("Which Sable route?", ratings=[vote])
        self.assertEqual(order[-1], ranked["active"][0]["turn_id"])
        self.assertEqual("useful", ranked["active"][0]["feedback"])
        self.assertNotIn("feedback", str(ranked["messages"]))
        down = self.build("Sable route?", ratings=[dict(vote, turn=order[0], useful=False)])
        self.assertEqual(order[0], down["active"][-1]["turn_id"])
        self.assertEqual(order, [h["turn_id"] for h in self.build("Sable route?")["active"]])
        for q, prior in (("Sable?",vote), ("Sable route?",dict(vote,answer=2)),
                         ("Sable route?",dict(vote,turn=555))):
            self.assertFalse(any("feedback" in h for h in self.build(q, ratings=[prior])["active"]))
        for invalid in ([vote]*33, [dict(vote,useful=1)], [dict(vote,answer=True)], ["bad"]):
            with self.assertRaises(ValueError):
                self.build("Sable route?",ratings=invalid)

    def test_rating_does_not_follow_reindexed_text(self):
        for text in ("Sable route uses red.", "Sable route uses blue.", "pause", "okay", "later"):
            self.insert(text)
        prior = self.insert("Sable route?")
        ident = prior["active"][-1]["turn_id"]
        vote = dict(answer=prior["seq"], turn=ident, useful=True)
        self.db.execute("UPDATE turns SET assistant='different reply' WHERE id=?", (ident,))
        row = memory.source(self.db, self.key, ident)
        recall.index_turn(self.db, self.key, ident, row["user"], row["assistant"])
        hits = self.build("Sable route?", ratings=[vote])["active"]
        self.assertIn(ident, [h["turn_id"] for h in hits])
        self.assertFalse(any("feedback" in h for h in hits))

    def test_send_propagates_extension_and_saves_receipts(self):
        for text in ("first", "next", "then", "last"):
            self.insert(text)
        self.db.commit()
        config, embedding = Connection(), EmbeddingConnection()
        payload = dict(text="unrelated", revision=config.revision,
                       embedding_revision=embedding.revision, extend_recent=True)
        trace = {}
        send.perform(self.db, threading.Lock(), lambda: (config, embedding), self.key, payload, live_preview=trace)
        self.assertTrue(trace["expanded"])
        latest = memory.history(self.db, self.key)[-1]
        self.assertEqual(2, sum(e["seq"] == 1 for e in latest["evidence"]))


if __name__ == "__main__":
    unittest.main()
