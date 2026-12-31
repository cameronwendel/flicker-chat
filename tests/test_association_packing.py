import unittest

from flicker_chat import knowledge, ledger, memory, recall
from flicker_chat.budget import Budget


class TightBudget:
    context = 0
    unit = "bytes"
    count = Budget().count
    measure = Budget().measure

    def __init__(self, limit):
        self.limit = limit


class AssociationPackingTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)
        self.other = memory.create(self.db)
        self.add_turn(self.key, 1, "Orchid launch requires amber approval.")
        self.add_turn(self.key, 2, "The budget cap is 42 credits.")
        self.add_turn(self.key, 3, "The audit runs on Friday.")
        for seq in range(4, 9):
            self.add_turn(self.key, seq, "Unrelated recent exchange.")
        self.add_turn(self.other, 1, "Private unrelated passage.")
        self.a = knowledge.add(self.db, self.key, 1, "decision", "amber approval")
        self.b = knowledge.add(self.db, self.key, 2, "constraint", "42 credits.")
        self.c = knowledge.add(self.db, self.key, 3, "idea", "audit runs on Friday.")
        knowledge.link(self.db, self.key, self.a, self.b, "supports")
        knowledge.link(self.db, self.key, self.b, self.c, "related")

    def add_turn(self, key, seq, user):
        cur = self.db.execute(
            "INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,?,?,'','offline')",
            (key, seq, user))
        row = memory.source(self.db, key, cur.lastrowid)
        recall.index_turn(self.db, key, row["id"], user, "")
        return row["id"]

    def build(self, **kwargs):
        return memory.build(self.db, self.key, "Orchid launch amber approval?", **kwargs)

    def test_opt_in_exact_span_one_hop_and_provenance(self):
        default = self.build()
        result = self.build(associations=True)
        self.assertNotIn("42 credits.", str(default["messages"]))
        self.assertIn("42 credits.", str(result["messages"]))
        self.assertNotIn("audit runs on Friday.", str(result["messages"]))
        self.assertIn("read with turn 1", result["messages"][-1]["content"])
        self.assertNotIn("turn 1 supports turn 2", result["messages"][-1]["content"])
        self.assertIn("Compare the contents of linked notes", result["messages"][-1]["content"])
        self.assertNotIn("Compare the contents of linked notes", default["messages"][-1]["content"])
        linked = [h for h in result["active"] if "association" in h]
        self.assertEqual(len(linked), 1)
        self.assertEqual(linked[0]["association"]["anchor_id"], 1)
        self.assertEqual(linked[0]["association"]["link_type"], "supports")
        ref = next(r for r in result["evidence"] if r["reason"].startswith("Linked"))
        self.assertEqual((ref["seq"], ref["role"], ref["start"], ref["end"]),
                         (2, "user", 18, 29))
        self.assertLessEqual(result["used"], result["budget"])
        self.assertEqual(default, self.build(associations=False))

    def test_superseded_and_changed_sources_are_not_promoted(self):
        ledger.supersede(self.db, self.key, 2, 3)
        self.assertNotIn("42 credits.", str(self.build(associations=True)["messages"]))
        ledger.undo(self.db, self.key, 2)
        self.db.execute("UPDATE turns SET user='Changed budget' WHERE id=2")
        self.assertFalse(any("association" in h for h in self.build(associations=True)["active"]))

    def test_assistant_span_keeps_speaker_and_offsets(self):
        knowledge.remove(self.db, self.key, self.b)
        self.db.execute("UPDATE turns SET assistant='Estimate: 42 credits.' WHERE id=2")
        b = knowledge.add(self.db, self.key, 2, "constraint", "42 credits.",
                          role="assistant", start=10, end=21)
        knowledge.link(self.db, self.key, self.a, b, "resolves")
        result = self.build(associations=True)
        ref = next(r for r in result["evidence"] if r["reason"].startswith("Linked"))
        self.assertEqual((ref["seq"], ref["role"], ref["start"], ref["end"]),
                         (2, "assistant", 10, 21))
        self.assertIn('Assistant: "42 credits."', str(result["messages"]).replace('\\"', '"'))

    def test_supersedes_link_is_not_a_correction(self):
        knowledge.unlink(self.db, self.key, self.a, self.b, "supports")
        knowledge.link(self.db, self.key, self.a, self.b, "supersedes")
        self.assertFalse(any("association" in h for h in self.build(associations=True)["active"]))

    def test_related_is_inspector_only_and_does_not_reverse_support(self):
        knowledge.unlink(self.db, self.key, self.a, self.b, "supports")
        knowledge.link(self.db, self.key, self.a, self.b, "related")
        result = self.build(associations=True)
        self.assertNotIn("42 credits.", str(result["messages"]))
        suggestion = next(h for h in result["related"] if h.get("association", {}).get("link_type") == "related")
        self.assertEqual(suggestion["association"]["from_id"], self.a)
        self.assertEqual(suggestion["association"]["to_id"], self.b)
        knowledge.unlink(self.db, self.key, self.a, self.b, "related")
        knowledge.link(self.db, self.key, self.b, self.a, "supports")
        linked = next(h for h in self.build(associations=True)["active"] if "association" in h)
        self.assertEqual((linked["association"]["from_turn"], linked["association"]["to_turn"]), (2, 1))

    def test_tight_budget_does_not_evict_normal_evidence(self):
        baseline = self.build()
        budget = TightBudget(baseline["used"])
        normal = self.build(budget=budget)
        linked = self.build(budget=budget, associations=True)
        self.assertEqual(normal["hot"], linked["hot"])
        self.assertLessEqual(linked["used"], budget.limit)
        self.assertEqual(normal["messages"], linked["messages"])

    def test_callback_is_scoped_and_saved_links_take_priority(self):
        other_id = self.db.execute("SELECT id FROM turns WHERE thread=?", (self.other,)).fetchone()[0]
        calls = []
        def neighbors(anchors, excluded):
            calls.append((anchors, excluded))
            row = memory.source(self.db, self.key, 3)
            valid = recall.excerpt_card(row, (), 0.9)
            valid["anchor_id"] = 1
            return [dict(valid, turn_id=other_id), valid]
        result = self.build(associations=True, association_neighbors=neighbors)
        self.assertEqual(calls[0][0], (1,))
        self.assertIn(2, calls[0][1])
        self.assertTrue(any(h.get("association", {}).get("link_type") == "similarity"
                            for h in result["related"]))
        self.assertNotIn("audit runs on Friday.", str(result["messages"]))
        self.assertFalse(any(h["turn_id"] == other_id for h in result["related"]))
        self.build(association_neighbors=neighbors)
        self.assertEqual(len(calls), 1)

    def test_unannotated_direct_hit_seeds_similarity(self):
        for item in (self.a, self.b, self.c):
            knowledge.remove(self.db, self.key, item)
        calls = []
        def neighbors(anchors, excluded):
            calls.append((anchors, excluded))
            row = memory.source(self.db, self.key, 2)
            return [dict(recall.excerpt_card(row, (), 0.9), anchor_id=1)]
        result = self.build(associations=True, association_neighbors=neighbors)
        self.assertIn(1, calls[0][0])
        self.assertTrue(any(h["turn_id"] == 2 and
                            h.get("association", {}).get("link_type") == "similarity"
                            for h in result["related"]))
        self.assertNotIn("42 credits.", str(result["messages"]))

    def test_similarity_needs_a_shared_entity_and_a_new_requested_detail(self):
        query = "What size limit applies to the archive delivery?"
        origin = "The archive delivery uses lift TX-321."
        other = "Lift TX-321 has a size limit of 40 cm."
        cues = recall.association_cues(query, origin, other)
        self.assertEqual(cues, {"entity": "tx-321", "details": ["limit", "size"]})
        self.assertIsNone(recall.association_cues(query, origin, other.replace("321", "312")))
        self.assertIsNone(recall.association_cues(query, "The archive delivery uses Silver Hall lift TX321.",
                                                "Silver Hall lift TX312 has a size limit of 40 cm."))
        self.assertIsNone(recall.association_cues(query + " TX-312", origin, other))
        self.assertIsNone(recall.association_cues(query, origin, "Lift TX-321 is being serviced."))
        self.assertIsNone(recall.association_cues(query, "The archive delivery uses the lift.",
                                                "The lift has a size limit of 40 cm."))

    def test_similarity_cannot_supply_an_assistant_claim_or_choose_between_conflicts(self):
        key = memory.create(self.db)
        first = self.add_turn(key, 1, "The orchestra plays at Gold Hall.")
        second = self.add_turn(key, 2, "Gold Hall admission costs five dollars.")
        third = self.add_turn(key, 3, "Gold Hall admission costs ten dollars.")
        self.db.execute("UPDATE turns SET assistant='Unverified waiver.' WHERE id=?", (second,))
        for seq in range(4, 7):
            self.add_turn(key, seq, "Filler.")

        def pack(ids, budget=None):
            def neighbors(anchors, excluded):
                return [dict(recall.excerpt_card(memory.source(self.db, key, ident), (), 0.9),
                             anchor_id=first, semantic=True, association_similarity=0.9) for ident in ids]
            return memory.build(self.db, key, "What is the admission when the orchestra plays?",
                                associations=True, association_neighbors=neighbors, budget=budget)

        self.assertFalse(any("association" in h for h in pack([second, third])["active"]))
        result = pack([second])
        self.assertIn("five dollars", str(result["messages"]))
        self.assertIn("Turn 2 (possible connection) — User", result["messages"][-1]["content"])
        self.assertNotIn("Unverified waiver", str(result["messages"]))
        self.assertEqual(["user"], [r["role"] for r in result["evidence"] if r["seq"] == 2])
        self.assertNotIn(second, [h["turn_id"] for h in result["related"]])
        baseline = pack([])
        tight = pack([second], TightBudget(baseline["used"]))
        self.assertEqual(tight["messages"], baseline["messages"])
        self.assertIn(second, [h["turn_id"] for h in tight["related"]])
        ledger.supersede(self.db, key, second, third)
        self.assertFalse(any("association" in h for h in pack([second])["active"]))

    def test_similarity_rejects_questions_and_clipped_conditions(self):
        key = memory.create(self.db)
        first = self.add_turn(key, 1, "The orchestra plays at Gold Hall.")
        question = self.add_turn(key, 2, "Does Gold Hall admission cost five dollars?")
        long_note = self.add_turn(key, 3, "Gold Hall admission costs five dollars " + "usually " * 30
                                  + "except during musical performances.")
        for seq in range(4, 7):
            self.add_turn(key, seq, "Filler.")
        for ident in (question, long_note):
            with self.subTest(ident=ident):
                candidate = recall.excerpt_card(memory.source(self.db, key, ident), (), 0.9)
                candidate.update(anchor_id=first, semantic=True, association_similarity=0.9)
                trace = memory.build(self.db, key, "What is the admission when the orchestra plays?",
                                     associations=True, association_neighbors=lambda *_: [candidate])
                self.assertIn(ident, [h["turn_id"] for h in trace["related"] if "association" in h])
                self.assertFalse(any("association" in h for h in trace["active"]))


if __name__ == "__main__":
    unittest.main()
