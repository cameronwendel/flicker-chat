import hashlib
import unittest
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flicker_chat import ledger, memory
from flicker_chat.budget import Budget
from flicker_chat.__main__ import Handler
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


class PreservedPassageTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)
        self.old = self.add('Keep 😀 this; change that.')
        self.new = self.add('Use a new plan.')
        ledger.supersede(self.db, self.key, self.old, self.new)
        old = memory.source(self.db, self.key, self.old)['user']
        new = memory.source(self.db, self.key, self.new)['user']
        self.selection = dict(source_id=self.old, replacement_id=self.new, start=5, end=11,
                              text=old[5:11], source_hash=hashlib.sha256(old.encode()).hexdigest(),
                              replacement_hash=hashlib.sha256(new.encode()).hexdigest())

    def add(self, text):
        trace = memory.build(self.db, self.key, text)
        memory.append(self.db, self.key, text, 'assistant secret', trace, 'offline')
        return self.db.execute('SELECT id FROM turns WHERE thread=? ORDER BY seq DESC LIMIT 1', (self.key,)).fetchone()[0]

    def test_hot_and_cold_exact_receipts(self):
        for cold in (False, True):
            if cold:
                for i in range(5): self.add('Filler ' + str(i))
            trace = memory.build(self.db, self.key, 'What plan?', preserved_passage=self.selection)
            cards = trace['active'][:2]
            self.assertEqual([self.old, self.new], [c['turn_id'] for c in cards])
            self.assertTrue(cards[0]['clipped'])
            self.assertFalse(cards[1]['clipped'])
            self.assertEqual(1, str(trace['messages']).count(self.selection['text']))
            self.assertNotIn('assistant secret', str(trace['messages']) if not cold else str(trace['messages'][-1]))
            refs = [r for r in trace['evidence'] if r['seq'] in (1, 2)]
            self.assertEqual([(1, 5, 11), (2, 0, 15)], [(r['seq'], r['start'], r['end']) for r in refs])
            self.assertFalse(any(c['turn_id'] in (self.old, self.new) for c in trace['hot'] + trace['related']))

    def test_invalid_selections_and_stale_chain(self):
        for change in ({'start': True}, {'start': 6}, {'end': 999}, {'text': 'wrong'},
                       {'source_hash': 'bad'}, {'replacement_hash': 'bad'},
                       {'start': 0, 'end': 25, 'text': 'Keep 😀 this; change that.'}):
            with self.subTest(change=change), self.assertRaises((ValueError, LookupError)):
                memory.build(self.db, self.key, 'Question', preserved_passage={**self.selection, **change})
        with self.assertRaises(ValueError):
            memory.build(self.db, self.key, 'Question', preserved_passage=self.selection, followup_id=self.new)
        later = self.add('Another correction')
        ledger.supersede(self.db, self.key, self.new, later)
        with self.assertRaises(ValueError): memory.build(self.db, self.key, 'Question', preserved_passage=self.selection)
        ledger.undo(self.db, self.key, self.old)
        with self.assertRaises(ValueError): memory.build(self.db, self.key, 'Question', preserved_passage=self.selection)

    def test_foreign_source_and_replacement_are_rejected(self):
        other = memory.create(self.db)
        foreign_trace = memory.build(self.db, other, 'Foreign source')
        memory.append(self.db, other, 'Foreign source', '', foreign_trace, 'offline')
        foreign = self.db.execute('SELECT id FROM turns WHERE thread=?', (other,)).fetchone()[0]
        for field in ('source_id', 'replacement_id'):
            with self.subTest(field=field), self.assertRaises(LookupError):
                memory.build(self.db, self.key, 'Question',
                             preserved_passage={**self.selection, field: foreign})

    def test_provider_failure_rolls_back_and_selection_is_not_persisted(self):
        self.db.commit()
        config = Connection(provider='local', model='test-model')
        handler = object.__new__(Handler)
        handler.server = SimpleNamespace(sessions=Sessions(config), writer=threading.Lock(),
                                         embedding=EmbeddingConnection())
        handler.path = '/api/send'
        request = dict(session='c' * 32, thread=self.key, revision=config.revision,
                       embedding_revision=handler.server.embedding.revision,
                       text='Question', preserved_passage=self.selection)
        before = memory.history(self.db, self.key)
        with patch('flicker_chat.__main__.providers.generate', side_effect=RuntimeError('failed')):
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                handler.dispatch(self.db, request)
        self.assertEqual(before, memory.history(self.db, self.key))
        with patch('flicker_chat.__main__.providers.generate', return_value=('Answer', 1)):
            state = handler.dispatch(self.db, request)
        self.assertEqual(2, len(state['trace']['active']))
        with patch('flicker_chat.__main__.providers.generate', return_value=('Answer', 1)):
            state = handler.dispatch(self.db, {**request, 'text': 'Unrelated', 'preserved_passage': None})
        self.assertNotIn('selected passage from superseded message', str(state['trace']['messages']))

    def test_empty_replacement_is_rejected(self):
        # Archived imports can contain an empty user message even though sends cannot.
        self.db.execute('UPDATE turns SET user=? WHERE id=?', ('', self.new))
        selection = {**self.selection, 'replacement_hash': hashlib.sha256(b'').hexdigest()}
        with self.assertRaisesRegex(ValueError, 'correction has no text'):
            memory.build(self.db, self.key, 'Question', preserved_passage=selection)

    def test_budget_before_lookup(self):
        lookup = Mock(return_value=[])
        with self.assertRaisesRegex(ValueError, 'passage and correction will not fit'):
            memory.build(self.db, self.key, '船' * 90, preserved_passage=self.selection,
                         budget=Budget(2048), vector_hits=lookup)
        lookup.assert_not_called()
