import hashlib
import unittest

from flicker_chat import knowledge, ledger, memory, privacy, native_portability
from flicker_chat.budget import Budget


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class TurnPinTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key, self.other = memory.create(self.db), memory.create(self.db)
        for i in range(1, 9):
            self.db.execute("INSERT INTO turns(id,thread,seq,user,assistant,mode) VALUES(?,?,?,?,?,'offline')",
                            (i, self.key, i, f'question {i} blue sky', f'answer {i} blue sky'))
        self.db.execute("INSERT INTO turns(id,thread,seq,user,assistant,mode) VALUES(9,?,1,'other','secret','offline')", (self.other,))

    def pin(self, i):
        row = memory.source(self.db, self.key, i)
        knowledge.pin(self.db, self.key, i, digest(row['user']), digest(row['assistant']))

    def test_full_evidence_is_reserved_and_not_duplicated(self):
        self.pin(8)
        result = memory.build(self.db, self.key, 'blue sky question 8')
        content = result['messages'][-1]['content']
        self.assertEqual(1, content.count('question 8 blue sky'))
        self.assertEqual(1, content.count('answer 8 blue sky'))
        self.assertEqual(1, sum(x['turn_id'] == 8 for x in result['active']))
        self.assertFalse(any(x['turn_id'] == 8 for x in result['hot']))
        refs = [r for r in result['evidence'] if r['seq'] == 8]
        self.assertEqual({'user', 'assistant'}, {r['role'] for r in refs})
        self.assertTrue(all(not r['clipped'] for r in refs))

    def test_disabled_and_budget_failure(self):
        self.db.execute("UPDATE turns SET user=?, assistant=? WHERE id=1", ('x' * 4500, 'y' * 4500))
        self.pin(1)
        with self.assertRaisesRegex(ValueError, 'Pinned exchanges do not fit'):
            memory.build(self.db, self.key, 'hello', budget=Budget())
        result = memory.build(self.db, self.key, 'hello', recent_only=True)
        self.assertFalse(any(x['turn_id'] == 1 for x in result['active']))

    def test_scope_changes_replacements_limit_and_removal(self):
        with self.assertRaises(LookupError):
            knowledge.pin(self.db, self.key, 9, digest('other'), digest('secret'))
        with self.assertRaisesRegex(ValueError, 'changed'):
            knowledge.pin(self.db, self.key, 1, digest('wrong'), digest('answer 1 blue sky'))
        for i in range(1, 6): self.pin(i)
        self.pin(1)
        with self.assertRaisesRegex(ValueError, 'up to 5'): self.pin(6)
        self.db.execute("UPDATE turns SET assistant='edited' WHERE id=1")
        self.assertNotIn(1, [p['source_id'] for p in knowledge.pins(self.db, self.key)])
        ledger.supersede(self.db, self.key, 2, 8)
        self.assertNotIn(2, [p['source_id'] for p in knowledge.pins(self.db, self.key)])
        with self.assertRaisesRegex(ValueError, 'up to 5'): self.pin(6)
        self.assertEqual(5, len(knowledge.pins(self.db, self.key, include_inactive=True)))
        knowledge.unpin(self.db, self.key, 2)
        ledger.undo(self.db, self.key, 2)
        self.pin(6)
        knowledge.unpin(self.db, self.key, 6)
        self.assertNotIn(6, [p['source_id'] for p in knowledge.pins(self.db, self.key)])
        with self.assertRaises(LookupError): knowledge.unpin(self.db, self.other, 3)
        self.db.execute('DELETE FROM turns WHERE id=3')
        self.assertNotIn(3, [p['source_id'] for p in knowledge.pins(self.db, self.key)])

    def test_explicit_followup_conflict_fails(self):
        self.pin(1)
        ledger.track(self.db, self.key, 1, 'question')
        with self.assertRaisesRegex(ValueError, 'already pinned'):
            memory.build(self.db, self.key, 'hello', followup_id=1)

    def test_native_export_keeps_pin_as_read_only_provenance(self):
        self.pin(1)
        chat = privacy.export_chat(self.db, self.key)
        record, = chat['notes']
        self.assertEqual(knowledge.PIN_KIND, record['kind'])
        self.assertFalse(record['span_verified'])
        imported = native_portability.conversation(chat)
        self.assertEqual(record, imported['native_chat']['notes'][0])
        self.assertIn('not active recall', imported['warnings'][0])

    def test_optional_retained_passage_does_not_crowd_out_pin(self):
        old, new = 'blue sky ' + 'a' * 3000, 'blue sky ' + 'b' * 3000
        self.db.execute('UPDATE turns SET user=? WHERE id=1', (old,))
        self.db.execute('UPDATE turns SET user=? WHERE id=2', (new,))
        self.db.execute('UPDATE turns SET user=?,assistant=? WHERE id=3', ('p' * 3000, 'q' * 3000))
        ledger.supersede(self.db, self.key, 1, 2)
        selection = dict(source_id=1, replacement_id=2, start=0, end=len(old)-1, text=old[:-1],
                         source_hash=digest(old), replacement_hash=digest(new))
        memory.confirm_passage(self.db, self.key, selection)
        self.pin(3)
        result = memory.build(self.db, self.key, 'blue sky')
        self.assertTrue(any(x['turn_id'] == 3 for x in result['active']))
        self.assertFalse(any(x['turn_id'] in (1, 2) for x in result['active']))
