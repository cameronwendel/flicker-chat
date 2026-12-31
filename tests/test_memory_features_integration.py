import hashlib
import threading
import unittest
from types import SimpleNamespace

from flicker_chat import knowledge, memory
from flicker_chat.__main__ import Handler
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


class MemoryFeaturesIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)
        self.db.commit()
        self.session = 'a' * 32
        self.handler = object.__new__(Handler)
        self.handler.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(Connection()),
                                              embedding=EmbeddingConnection())

    def call(self, action, key=None, **data):
        self.handler.path = '/api/' + action
        config = self.handler.server.sessions.get(self.session)
        return self.handler.dispatch(self.db, dict(session=self.session, thread=key or self.key,
                                                   embedding_revision=self.handler.server.embedding.revision,
                                                   revision=config.revision, **data))

    def send(self, text):
        return self.call('send', text=text)['turns'][-1]['id']

    def test_annotation_recalled_with_source_receipt_and_stale_source_hidden(self):
        src = self.send('For the blue lighthouse, use weatherproof brass screws.')
        note = self.call('knowledge-add', source_id=src, kind='decision', text='weatherproof brass screws')['knowledge'][0]
        for text in ('One unrelated thing.', 'Another unrelated message.', 'A third filler.', 'A fourth filler.'):
            self.send(text)
        result = self.call('send', text='Which weatherproof brass screws should we use?')
        self.assertTrue(any(x.get('label') == 'user-selected decision' for x in result['trace']['active']))
        self.assertTrue(any(x['seq'] == 1 and x['start'] == 29 and x['end'] == 54
                            for x in result['turns'][-1]['evidence']))
        other = memory.create(self.db)
        self.assertEqual([], knowledge.list_items(self.db, other))
        self.db.execute('UPDATE turns SET user=? WHERE id=?', ('changed', src))
        self.assertEqual([], knowledge.list_items(self.db, self.key))
        self.assertEqual(note['kind'], 'decision')

    def test_confirm_and_revoke_through_routes(self):
        old_text = 'The dock is blue and the pickup is Tuesday.'
        new_text = 'Pickup is now Friday.'
        old, new = self.send(old_text), self.send(new_text)
        self.call('correct', older=old, newer=new)
        selected = 'The dock is blue'
        selection = dict(source_id=old, replacement_id=new, start=0, end=len(selected), text=selected,
                         source_hash=hashlib.sha256(old_text.encode()).hexdigest(),
                         replacement_hash=hashlib.sha256(new_text.encode()).hexdigest())
        saved = self.call('retain-passage', selection=selection)['retained']
        self.assertEqual(1, len(saved))
        self.assertEqual([], self.call('revoke-passage', passage_id=saved[0]['id'])['retained'])

    def test_repeated_note_keeps_selected_unicode_range_and_identifier(self):
        text = 'order orchid ferry UL-108'
        original = f'🐋 Do not {text}. Later: {text}.'
        src = self.send(original)
        start = original.rindex(text)
        selection = dict(source_id=src, kind='decision', text=text,
                         role='user', start=start, end=start + len(text),
                         source_hash=hashlib.sha256(original.encode()).hexdigest())
        for changes in ({'start': True}, {'end': start}, {'role': 'assistant'}, {'source_hash': 'bad'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.call('knowledge-add', **{**selection, **changes})
        self.call('knowledge-add', **selection)
        for filler in ('one', 'two', 'three'):
            self.send(filler)
        trace = memory.build(self.db, self.key, 'Order orchid ferry UL-109?')
        self.assertEqual([], trace['active'])
        prefix = 'Order orchid ferry ' + ' '.join(f'term{i}' for i in range(40))
        self.assertEqual([], memory.build(self.db, self.key, prefix + ' UL-109?')['active'])
        self.assertEqual([1], [h['seq'] for h in memory.build(self.db, self.key, prefix + ' UL-108?')['active']])
        result = self.call('send', text='Order orchid ferry UL-108?')
        receipt = next(ref for ref in result['turns'][-1]['evidence'] if ref['seq'] == 1)
        self.assertEqual('user-selected decision', receipt['reason'])
        self.assertEqual(('user', start, start + len(text)), (receipt['role'], receipt['start'], receipt['end']))


if __name__ == '__main__':
    unittest.main()
