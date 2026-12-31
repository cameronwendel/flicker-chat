import unittest

from flicker_chat import evidence, ledger, memory


class CrossEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.source = memory.create(self.db, 'Source')
        self.dest = memory.create(self.db, 'Destination')
        self.add_turn(self.source, 1, 'The 🐋 is at east pier.')
        self.add_turn(self.source, 2, 'Correction: west pier.')
        self.add_turn(self.dest, 1, 'Local note.')

    def add_turn(self, thread, seq, user, refs=(), mode='offline'):
        memory.append(self.db, thread, user, 'Reply', dict(seq=seq, evidence=refs), mode)

    def ref(self, thread=None, seq=1):
        row = self.db.execute('SELECT * FROM turns WHERE thread=? AND seq=?',
                              (thread or self.source, seq)).fetchone()
        return evidence.reference(row, 'user', 0, len(row['user']), 'cross', 'Explicit search')

    def test_mixed_order_history_and_deletion(self):
        local = self.db.execute('SELECT * FROM turns WHERE thread=? AND seq=1', (self.dest,)).fetchone()
        local = evidence.reference(local, 'user', 0, len(local['user']), 'hot', 'Recent')
        foreign = self.ref()
        evidence.check_cross(self.db, foreign)
        self.add_turn(self.dest, 2, 'Question', [foreign, local])
        rows = memory.history(self.db, self.dest)[-1]['evidence']
        self.assertEqual([r['thread'] for r in rows], [self.source, self.dest])
        self.assertEqual(rows[0]['turn_id'], foreign['turn_id'])
        self.assertEqual(rows[0]['seq'], 1)
        self.assertFalse(rows[0]['stale'])
        memory.delete(self.db, self.source)
        self.assertEqual(self.db.execute('SELECT count(*) FROM cross_answer_evidence').fetchone()[0], 0)
        self.assertIsNone(memory.thread(self.db, self.dest)['trace'])
        self.assertEqual(memory.history(self.db, self.dest)[-1]['assistant'], 'Reply')
        self.assertEqual(len(memory.history(self.db, self.dest)[-1]['evidence']), 1)

    def test_reject_invalid_sample_changed_and_superseded(self):
        original = self.ref()
        for changes in ({'role': 'assistant'}, {'tier': 'active'}, {'start': 1},
                        {'end': 1}, {'turn_id': -1}, {'clipped': True},
                        {'source_hash': 'bad'}, {'thread': self.dest}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evidence.check_cross(self.db, dict(original, **changes))
        sample = memory.create(self.db, 'Sample', sample=True)
        self.add_turn(sample, 1, 'Sample', mode='sample')
        with self.assertRaises(ValueError):
            evidence.check_cross(self.db, self.ref(sample))
        ledger.supersede(self.db, self.source, original['turn_id'], self.ref(seq=2)['turn_id'])
        with self.assertRaises(ValueError):
            evidence.check_cross(self.db, original)
        ledger.undo(self.db, self.source, original['turn_id'])
        self.db.execute('UPDATE turns SET user=? WHERE id=?', ('Changed', original['turn_id']))
        with self.assertRaises(ValueError):
            evidence.check_cross(self.db, original)

    def test_history_marks_changed_and_superseded_sources_stale(self):
        original = self.ref()
        self.add_turn(self.dest, 2, 'Question', [original])
        ledger.supersede(self.db, self.source, original['turn_id'], self.ref(seq=2)['turn_id'])
        item = memory.history(self.db, self.dest)[-1]['evidence'][0]
        self.assertTrue(item['stale'])
        self.assertIsNone(item['start'])
        ledger.undo(self.db, self.source, original['turn_id'])
        self.db.execute('UPDATE turns SET user=? WHERE id=?', ('Changed', original['turn_id']))
        self.assertTrue(memory.history(self.db, self.dest)[-1]['evidence'][0]['stale'])

    def test_destination_delete_cascades_without_deleting_source(self):
        self.add_turn(self.dest, 2, 'Question', [self.ref()])
        memory.delete(self.db, self.dest)
        self.assertEqual(self.db.execute('SELECT count(*) FROM cross_answer_evidence').fetchone()[0], 0)
        self.assertEqual(len(memory.history(self.db, self.source)), 2)
        self.assertEqual(self.db.execute('PRAGMA foreign_key_check').fetchall(), [])
