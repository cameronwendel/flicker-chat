import unittest
from flicker_chat import memory, ledger, recall


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)

    def send(self, text, reply=''):
        trace = memory.build(self.db, self.key, text)
        memory.append(self.db, self.key, text, reply, trace, 'offline')
        return trace

    def test_receipts_survive_later_messages_and_corrections(self):
        self.send('The 🐋 beacon is at east pier.', 'East pier confirmed')
        self.send('unrelated one')
        self.send('unrelated two')
        self.send('unrelated three')
        trace = self.send('Where is the beacon?')
        records = memory.history(self.db, self.key)[-1]['evidence']
        target = next(item for item in records if item['seq'] == 1 and item['role'] == 'user')
        self.assertEqual('The 🐋 beacon is at east pier.',
                         memory.history(self.db, self.key)[0]['user'][target['start']:target['end']])
        self.assertIsNotNone(target['started_ms'])
        self.assertEqual(trace['evidence'][0]['thread'], self.key)
        older = memory.history(self.db, self.key)[0]['id']
        newer = memory.history(self.db, self.key)[-1]['id']
        ledger.supersede(self.db, self.key, older, newer)
        self.send('another message')
        self.assertEqual(records, memory.history(self.db, self.key)[4]['evidence'])
        memory.delete(self.db, self.key)
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM answer_evidence').fetchone()[0])

    def test_hot_clipping_matches_original_prefix(self):
        original = '🐋' * 700
        self.send(original)
        self.send('filler ' * 425)
        self.send('filler ' * 425)
        trace = self.send('continue')
        item = next(e for e in trace['evidence'] if e['seq'] == 1 and e['role'] == 'user')
        supplied = next(m['content'] for m in trace['messages'] if m['role'] == 'user')
        self.assertEqual(original[item['start']:item['end']], supplied.removesuffix('…'))
        self.assertTrue(item['clipped'])

    def test_changed_source_disables_saved_excerpt_range(self):
        self.send('Original note about a lighthouse')
        self.send('follow up')
        before = memory.history(self.db, self.key)[-1]['evidence'][0]
        self.assertFalse(before['stale'])
        self.db.execute('UPDATE turns SET user=? WHERE thread=? AND seq=1',
                        ('Edited lighthouse note', self.key))
        after = memory.history(self.db, self.key)[-1]['evidence'][0]
        self.assertTrue(after['stale'])
        self.assertIsNone(after['start'])
        self.assertIsNone(after['end'])
        self.assertEqual(1, after['seq'])

    def test_stale_index_cannot_supply_either_speaker_until_reindexed(self):
        self.send('The orchid ferry departs at noon.', 'Take the east pier.')
        for text in ('one', 'two', 'three'):
            self.send(text)
        for role, replacement in [('assistant', 'Take the west pier.'), ('user', 'Hi')]:
            with self.subTest(role=role):
                self.db.execute(f'UPDATE turns SET {role}=? WHERE seq=1', (replacement,))
                trace = memory.build(self.db, self.key, 'orchid ferry')
                self.assertEqual([], trace['active'])
                self.assertFalse(any(ref['seq'] == 1 for ref in trace['evidence']))
                self.assertNotIn('east pier', str(trace['messages']))
                self.assertIsNone(recall.pair(self.db, self.key, 1))
        recall.index_turn(self.db, self.key, 1, 'Hi', 'Take the west pier.')
        self.assertEqual([1], [hit['seq'] for hit in self.send('west pier')['active']])

    def test_source_change_during_generation_keeps_original_receipt(self):
        original = 'Orchid ferry departs at noon.'
        self.send(original)
        for text in ('one', 'two', 'three'):
            self.send(text)
        trace = memory.build(self.db, self.key, 'orchid ferry')
        self.assertIn(original, trace['messages'][-1]['content'])
        self.db.execute("UPDATE turns SET user='Hi' WHERE seq=1")
        memory.append(self.db, self.key, 'orchid ferry', 'reply', trace, 'offline')
        def receipt():
            return next(ref for ref in memory.history(self.db, self.key)[-1]['evidence'] if ref['seq'] == 1)
        self.assertTrue(receipt()['stale'])
        self.assertIsNone(receipt()['end'])
        self.db.execute('UPDATE turns SET user=? WHERE seq=1', (original,))
        self.assertFalse(receipt()['stale'])
        self.assertEqual(len(original), receipt()['end'])

    def test_clipped_active_excerpt_has_exact_nonzero_unicode_offsets(self):
        import json
        original = 'prefix ' * 80 + '🐋' * 100 + ' beacon ' + '🐋' * 110
        self.send(original)
        for text in ('one', 'two', 'three'):
            self.send(text)
        trace = self.send('Where is the beacon?')
        item = next(e for e in trace['evidence'] if e['seq'] == 1 and e['role'] == 'user')
        self.assertGreater(item['start'], 0)
        self.assertTrue(item['clipped'])
        content = trace['messages'][-1]['content']
        encoded = content.split(' — User: ', 1)[1]
        supplied, _ = json.JSONDecoder().raw_decode(encoded)
        self.assertEqual(original[item['start']:item['end']], supplied.removeprefix('…').removesuffix('…'))
