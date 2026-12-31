import unittest

from flicker_chat import ledger, memory


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        ledger.install(self.db)
        self.key = memory.create(self.db)
        self.other = memory.create(self.db)
        self.add_turn(self.key, 12, 1)
        self.add_turn(self.key, 9, 2)
        self.add_turn(self.key, 20, 3)
        self.add_turn(self.other, 15, 1)
        self.add_turn(self.other, 16, 2)
        self.db.commit()

    def add_turn(self, key, turn_id, seq):
        self.db.execute("""
            INSERT INTO turns (id, thread, seq, user, assistant, mode)
            VALUES (?, ?, ?, ?, '', 'offline')
        """, (turn_id, key, seq, f"Decision {seq}"))

    def test_follow_and_undo_chain_in_sequence_order(self):
        self.assertEqual(12, ledger.current(self.db, self.key, 12))
        ledger.supersede(self.db, self.key, 12, 9)
        ledger.supersede(self.db, self.key, 9, 20)
        self.assertEqual({12: 9, 9: 20}, ledger.links(self.db, self.key))
        self.assertEqual(20, ledger.current(self.db, self.key, 12))
        self.assertEqual(20, ledger.current(self.db, self.key, 9))
        ledger.undo(self.db, self.key, 9)
        ledger.undo(self.db, self.key, 9)
        self.assertEqual(9, ledger.current(self.db, self.key, 12))
        self.assertEqual("Decision 1", memory.source(self.db, self.key, 12)["user"])

    def test_invalid_links_leave_other_conversations_alone(self):
        for older, newer in ((12, 12), (9, 12), (True, 9), (12, 9.0), ("12", 9), (12, 2**63)):
            with self.subTest(older=older, newer=newer), self.assertRaises(ValueError):
                ledger.supersede(self.db, self.key, older, newer)
        for older, newer in ((12, 15), (15, 20), (12, 200)):
            with self.subTest(older=older, newer=newer), self.assertRaises(LookupError):
                ledger.supersede(self.db, self.key, older, newer)
        with self.assertRaises(LookupError):
            ledger.current(self.db, self.key, 15)
        ledger.supersede(self.db, self.other, 15, 16)
        ledger.undo(self.db, self.key, 15)
        self.assertEqual({}, ledger.links(self.db, self.key))
        self.assertEqual({15: 16}, ledger.links(self.db, self.other))

    def test_overwrite_rolls_back_and_turn_deletion_cascades(self):
        ledger.supersede(self.db, self.key, 12, 9)
        self.db.commit()
        ledger.supersede(self.db, self.key, 12, 20)
        self.assertEqual(20, ledger.current(self.db, self.key, 12))
        self.db.rollback()
        self.assertEqual(9, ledger.current(self.db, self.key, 12))
        ledger.supersede(self.db, self.key, 9, 20)
        self.db.execute("DELETE FROM turns WHERE id = ?", (9,))
        self.assertEqual({}, ledger.links(self.db, self.key))
        self.assertEqual(12, ledger.current(self.db, self.key, 12))
        ledger.supersede(self.db, self.key, 12, 20)
        memory.delete(self.db, self.key)
        self.assertEqual({}, ledger.links(self.db, self.key))
