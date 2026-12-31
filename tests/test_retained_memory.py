import hashlib
import unittest

from flicker_chat import ledger, memory
from flicker_chat.budget import Budget


class RetainedMemoryTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)
        self.old = self.add('Orchid venue is Geneva; secret obsolete budget is nine.')
        self.new = self.add('The budget is now twelve.')
        ledger.supersede(self.db, self.key, self.old, self.new)
        old = memory.source(self.db, self.key, self.old)['user']
        new = memory.source(self.db, self.key, self.new)['user']
        text = 'Orchid venue is Geneva'
        self.selection = dict(source_id=self.old, replacement_id=self.new, start=0, end=len(text), text=text,
                              source_hash=hashlib.sha256(old.encode()).hexdigest(),
                              replacement_hash=hashlib.sha256(new.encode()).hexdigest())

    def add(self, text):
        trace = memory.build(self.db, self.key, text)
        memory.append(self.db, self.key, text, '', trace, 'offline')
        return self.db.execute('SELECT id FROM turns WHERE thread=? ORDER BY seq DESC LIMIT 1', (self.key,)).fetchone()[0]

    def test_confirmed_recall_has_exact_receipts_and_no_superseded_remainder(self):
        memory.confirm_passage(self.db, self.key, self.selection)
        for i in range(5): self.add('unrelated filler ' + str(i))
        trace = memory.build(self.db, self.key, 'Where is the Orchid venue?')
        text = str(trace['messages'])
        self.assertIn('Orchid venue is Geneva', text)
        self.assertIn('The budget is now twelve.', text)
        self.assertNotIn('secret obsolete budget', text)
        self.assertEqual([(1, 0, len(self.selection['text'])), (2, 0, len('The budget is now twelve.'))],
                         [(r['seq'], r['start'], r['end']) for r in trace['evidence'] if r['seq'] in (1, 2)])

    def test_revoke_and_chain_changes_do_not_restore_confirmation(self):
        record = memory.confirm_passage(self.db, self.key, self.selection)
        memory.revoke_passage(self.db, self.key, record)
        self.assertEqual([], memory.retained_passages(self.db, self.key))
        memory.confirm_passage(self.db, self.key, self.selection)
        later = self.add('A later correction.')
        ledger.supersede(self.db, self.key, self.new, later)
        ledger.undo(self.db, self.key, self.new)
        self.assertEqual([], memory.retained_passages(self.db, self.key))

    def test_exact_identifier_for_automatic_recall_but_allow_explicit_inclusion(self):
        original = 'UL-108 Orchid venue is Geneva; outdated budget.'
        self.db.execute('UPDATE turns SET user=? WHERE id=?', (original, self.old))
        text = original.split(';')[0]
        selection = dict(self.selection, text=text, end=len(text),
                         source_hash=hashlib.sha256(original.encode()).hexdigest())
        memory.confirm_passage(self.db, self.key, selection)
        for filler in ('one', 'two', 'three'):
            self.add(filler)
        query = 'Where is the UL-109 Orchid venue?'
        self.assertEqual([], memory.build(self.db, self.key, query)['active'])
        for question, options in [(query.replace('109', '108'), {}), (query, dict(preserved_passage=selection))]:
            trace = memory.build(self.db, self.key, question, **options)
            self.assertEqual([1, 2], [item['seq'] for item in trace['active']])
            self.assertIn(text, trace['messages'][-1]['content'])

    def test_matching_replacement_id_cannot_admit_another_id_in_retained_text(self):
        original = 'UL-108 Orchid venue is Geneva; outdated budget.'
        correction = 'UL-109 timing is now 17:00.'
        self.db.execute('UPDATE turns SET user=? WHERE id=?', (original, self.old))
        self.db.execute('UPDATE turns SET user=? WHERE id=?', (correction, self.new))
        text = original.split(';')[0]
        selection = dict(self.selection, text=text, end=len(text),
                         source_hash=hashlib.sha256(original.encode()).hexdigest(),
                         replacement_hash=hashlib.sha256(correction.encode()).hexdigest())
        memory.confirm_passage(self.db, self.key, selection)
        for filler in ('one', 'two', 'three'):
            self.add(filler)
        trace = memory.build(self.db, self.key, 'Where is the UL-109 Orchid venue?')
        self.assertEqual([2], [item['seq'] for item in trace['active']])
        self.assertNotIn('UL-108', str(trace['messages']))

    def test_stale_and_foreign_records_are_not_recalled(self):
        memory.confirm_passage(self.db, self.key, self.selection)
        other = memory.create(self.db)
        self.assertEqual([], memory.retained_passages(self.db, other))
        self.db.execute('UPDATE turns SET user=? WHERE id=?', ('changed', self.old))
        self.assertEqual([], memory.retained_passages(self.db, self.key))
        self.assertNotIn('Orchid venue is Geneva', str(memory.build(self.db, self.key, 'Orchid venue')['messages']))

    def test_unconfirmed_and_unrelated_queries_do_not_recall(self):
        self.assertEqual([], memory.retained_passages(self.db, self.key))
        memory.confirm_passage(self.db, self.key, self.selection)
        trace = memory.build(self.db, self.key, 'Explain quantum physics')
        self.assertFalse(any(c.get('label') == 'user-confirmed surviving passage' for c in trace['active']))

    def test_deletion_removes_confirmation(self):
        memory.confirm_passage(self.db, self.key, self.selection)
        memory.delete(self.db, self.key)
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM retained_passages').fetchone()[0])

    def _committed_confirmed_baseline(self):
        memory.confirm_passage(self.db, self.key, self.selection)
        self.db.commit()
        validated = memory.validate_passage(self.db, self.key, self.selection)
        return dict(
            links=ledger.links(self.db, self.key),
            raw=[tuple(row) for row in self.db.execute(
                'SELECT id, thread, source_id, replacement_id, selection '
                'FROM retained_passages ORDER BY id')],
            retained=memory.retained_passages(self.db, self.key),
            validated=(dict(validated[0]), dict(validated[1]), *validated[2:]),
        )

    def _assert_matches_baseline(self, baseline):
        self.assertEqual(baseline['links'], ledger.links(self.db, self.key))
        self.assertEqual(baseline['raw'], [tuple(row) for row in self.db.execute(
            'SELECT id, thread, source_id, replacement_id, selection '
            'FROM retained_passages ORDER BY id')])
        self.assertEqual(baseline['retained'], memory.retained_passages(self.db, self.key))
        validated = memory.validate_passage(self.db, self.key, self.selection)
        self.assertEqual(baseline['validated'],
                         (dict(validated[0]), dict(validated[1]), *validated[2:]))

    def test_failed_undo_rolls_back_confirmation_invalidation(self):
        baseline = self._committed_confirmed_baseline()
        with self.assertRaisesRegex(RuntimeError, 'injected failure after undo'):
            with self.db:
                ledger.undo(self.db, self.key, self.old)
                raise RuntimeError('injected failure after undo')
        self._assert_matches_baseline(baseline)

    def test_successful_undo_permanently_invalidates_confirmation(self):
        self._committed_confirmed_baseline()
        with self.db:
            ledger.undo(self.db, self.key, self.old)
        self.assertEqual({}, ledger.links(self.db, self.key))
        self.assertEqual([], [tuple(row) for row in self.db.execute(
            'SELECT id, thread, source_id, replacement_id, selection '
            'FROM retained_passages ORDER BY id')])
        self.assertEqual([], memory.retained_passages(self.db, self.key))
        with self.assertRaises(ValueError):
            memory.validate_passage(self.db, self.key, self.selection)

    def test_undo_invalidation_spans_chunk_boundary(self):
        # Selection payload is irrelevant to the invalidation predicate; raw
        # rows stand in for many distinct confirmations of the same chain.
        self.db.executemany(
            'INSERT INTO retained_passages(thread, source_id, replacement_id, selection) '
            'VALUES (?, ?, ?, ?)',
            [(self.key, self.old, self.new, '{}') for _ in range(501)])
        self.db.commit()
        with self.db:
            ledger.undo(self.db, self.key, self.old)
        self.assertEqual({}, ledger.links(self.db, self.key))
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM retained_passages').fetchone()[0])
