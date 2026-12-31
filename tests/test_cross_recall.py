import sqlite3
import unittest

from flicker_chat import cross_recall, ledger, memory, semantic


class CrossRecallTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        memory.install(self.db)
        self.current = memory.create(self.db)
        self.foreign = memory.create(self.db)
        self.sample = memory.create(self.db, sample=True)

    def tearDown(self):
        self.db.close()

    def turn(self, thread, text, assistant="", mode="local"):
        seq = self.db.execute("SELECT count(*)+1 FROM turns WHERE thread=?", (thread,)).fetchone()[0]
        return self.db.execute(
            "INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,?,?,?,?)",
            (thread, seq, text, assistant, mode),
        ).lastrowid

    def test_first_send_short_foreign_and_isolation(self):
        source = self.turn(self.foreign, "The Juniper Marsh access requires a ranger escort.")
        self.turn(self.current, "The Juniper Marsh access requires a different escort.")
        self.turn(self.sample, "The Juniper Marsh access requires a sample escort.")
        rows = cross_recall.find(self.db, self.current, "What does Juniper Marsh access require?", [])
        self.assertEqual([r["row"]["id"] for r in rows], [source])
        self.assertEqual(cross_recall.find(self.db, None, "What does Juniper Marsh access require?", []), [])

    def test_hot_anchor_and_foreign_detail(self):
        source = self.turn(self.foreign, "Juniper Marsh access requires a ranger escort.")
        rows = cross_recall.find(self.db, self.current, "What access is needed?",
                                 ["The deck uses Juniper Marsh."])
        self.assertEqual([r["row"]["id"] for r in rows], [source])

    def test_foreign_anchor_one_hop(self):
        assignment = self.turn(self.foreign, "The relief shipment is assigned LF-217.")
        another = memory.create(self.db)
        limit = self.turn(another, "LF-217 has a limit of 340 kg.")
        rows = cross_recall.find(self.db, self.current, "What limit applies to the relief shipment?", [])
        self.assertEqual([r["row"]["id"] for r in rows], [assignment, limit])

    def test_wrong_id_questions_assistant_and_supersession(self):
        old = self.turn(self.foreign, "LF-217 has a limit of 100 kg.")
        new = self.turn(self.foreign, "LF-217 has a limit of 340 kg.")
        ledger.supersede(self.db, self.foreign, old, new)
        self.turn(self.foreign, "Does LF-218 have a limit?", "LF-218 has a limit of 800 kg.")
        rows = cross_recall.find(self.db, self.current, "What is the LF-217 limit?", [])
        self.assertEqual([r["row"]["id"] for r in rows], [new])
        self.assertEqual(cross_recall.find(self.db, self.current, "What is the LF-218 limit?", []), [])

    def test_conflicting_sources_abstain(self):
        self.turn(self.foreign, "LF-217 has a limit of 100 kg.")
        self.turn(memory.create(self.db), "LF-217 has a limit of 340 kg.")
        self.assertEqual(cross_recall.find(self.db, self.current, "What is the LF-217 limit?", []), [])

    def test_vector_paraphrase_checks_space_and_source(self):
        ident = self.turn(self.foreign, "The vessel needs a licensed pilot.")
        settings = dict(model="test", port=1234)
        space = semantic.archive_space(settings)
        row = self.db.execute("SELECT * FROM turns WHERE id=?", (ident,)).fetchone()
        semantic._store(self.db, self.foreign, space, [row], [(1.0, 0.0)])
        def find(**kw):
            return cross_recall.find(self.db, self.current, "Who steers the boat?", [], **kw)
        self.assertEqual(find(embedding=settings, vector=[1, 0])[0]["row"]["id"], ident)
        self.assertEqual(find(embedding=dict(settings, port=1235), vector=[1, 0]), [])
        self.db.execute("UPDATE turns SET user='The vessel needs a captain.' WHERE id=?", (ident,))
        self.assertEqual(find(embedding=settings, vector=[1, 0]), [])

    def test_vector_cannot_override_named_id(self):
        ident = self.turn(self.foreign, "LF-218 has a limit of 340 kg.")
        settings = dict(model="test", port=1234)
        row = self.db.execute("SELECT * FROM turns WHERE id=?", (ident,)).fetchone()
        semantic._store(self.db, self.foreign, semantic.archive_space(settings), [row], [(1., 0.)])
        self.assertEqual(cross_recall.find(self.db, self.current, "What is the LF-217 limit?", [],
                                          embedding=settings, vector=[1, 0]), [])

    def test_archive_vectors_require_clear_margin_and_user_only_space(self):
        settings = dict(model="test", port=1234, threshold=0.8)
        self.turn(self.foreign, "The vessel needs a licensed pilot.", "A boat.")
        self.turn(self.foreign, "The ferry requires a captain.")
        rows = self.db.execute("SELECT * FROM turns ORDER BY id").fetchall()
        def find():
            return cross_recall.find(self.db, None, "Who steers the boat?", [],
                                     embedding=settings, vector=[1, 0])
        semantic._store(self.db, self.foreign, semantic.fingerprint(**settings), rows, [(1., 0.), (0., 1.)])
        self.assertEqual([], find())
        semantic._store(self.db, self.foreign, semantic.archive_space(settings), rows,
                        [(0.8, 0.6), (0.76, (1 - 0.76 ** 2) ** 0.5)])
        self.assertEqual([], find())

    def test_tight_budget_drops_whole_pair(self):
        self.turn(self.foreign, "The relief shipment is assigned LF-217.")
        self.turn(self.foreign, "LF-217 has a weight limit of 340 kg. " + "Extra " * 1600)
        query = "What weight limit applies to the relief shipment?"
        pair = cross_recall.find(self.db, self.current, query, [])
        self.assertEqual(len(pair), 2)
        trace = memory.build(self.db, self.current, query, other_chats=lambda anchors: pair)
        self.assertEqual([], trace["evidence"])
        self.assertNotIn("LF-217", str(trace["messages"]))


if __name__ == "__main__":
    unittest.main()
