"""Configuration is independent of chat provider and safely rejects bad values."""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from flicker_chat import memory
from flicker_chat.__main__ import Handler
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


class EmbeddingSettingsTest(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)
        self.db.commit()
        self.handler = object.__new__(Handler)
        self.handler.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(Connection()),
                                              embedding=EmbeddingConnection())
        self.handler.path = '/api/embedding'
        self.session = 'a' * 32

    def apply(self, choice):
        config = self.handler.server.sessions.get(self.session)
        return self.handler.dispatch(self.db, dict(thread=self.key, session=self.session,
                                                   embedding_revision=self.handler.server.embedding.revision,
                                                   revision=config.revision, embedding=choice))

    def test_enable_switch_reject_disable(self):
        first = dict(model='first', port=8000, profile='bge', revision='r1', threshold=.5)
        result = self.apply(first)
        self.assertEqual(first, result['embedding'])
        self.assertEqual('offline', result['connection']['provider'])
        second = dict(first, model='second', profile='e5', revision='r2')
        self.assertEqual(second, self.apply(second)['embedding'])
        with self.assertRaises(ValueError):
            self.apply(dict(second, port=65536))
        self.assertEqual(second, self.handler.server.embedding.settings)
        self.assertIsNone(self.apply(None)['embedding'])

    def test_stale_tab_cannot_send_or_change_destination_until_refreshed(self):
        first = dict(model='local', port=8000, profile='bge', revision='r1', threshold=.5)
        original = self.apply(first)
        other = 'b' * 32
        request = dict(thread=self.key, session=other,
                       revision=self.handler.server.sessions.get(other).revision)
        self.handler.path = '/api/state'
        previous = self.handler.dispatch(self.db, request)
        self.assertEqual(original['embedding_revision'], previous['embedding_revision'])

        self.handler.path = '/api/embedding'
        second = dict(first, port=8001)
        changed = self.apply(second)
        self.assertNotEqual(previous['embedding_revision'], changed['embedding_revision'])
        stale = dict(request, embedding_revision=previous['embedding_revision'])
        with self.assertRaisesRegex(ValueError, 'Embedding settings changed'):
            self.handler.dispatch(self.db, dict(stale, embedding=first))
        self.assertEqual(second, self.handler.server.embedding.settings)

        self.handler.path = '/api/send'
        with (patch('flicker_chat.semantic.search', return_value=[]) as search,
              patch('flicker_chat.semantic.enqueue') as enqueue):
            for invalid in (stale, request):
                with self.assertRaisesRegex(ValueError, 'Embedding settings changed'):
                    self.handler.dispatch(self.db, dict(invalid, text='private question'))
            search.assert_not_called()
            enqueue.assert_not_called()
            self.assertEqual([], memory.history(self.db, self.key))
            self.handler.path = '/api/state'
            refreshed = self.handler.dispatch(self.db, request)
            self.assertEqual(second, refreshed['embedding'])
            self.assertEqual(request['revision'], refreshed['connection']['revision'])
            self.handler.path = '/api/send'
            self.handler.dispatch(self.db, dict(request, text='approved question',
                                                embedding_revision=refreshed['embedding_revision']))
            search.assert_called_once_with(self.db, self.key, 'approved question', **second, query_vector=None)
            enqueue.assert_called_once_with(self.db, self.key, second)

    def test_disable_and_reenable_invalidates_previous_revision(self):
        first = dict(model='local', port=8000, profile='bge', revision='r1', threshold=.5)
        before = self.apply(first)
        disabled = self.apply(None)
        self.assertIsNone(disabled['embedding'])
        after = self.apply(first)
        self.assertEqual(3, len({s['embedding_revision'] for s in (before, disabled, after)}))

    def test_stale_disabled_tab_never_creates_thread_or_dispatches_chat(self):
        tab = 'b' * 32
        chat = Connection('local', 'synthetic')
        self.handler.server.sessions.set(tab, chat)
        previous = self.handler.server.embedding.revision
        self.apply(dict(model='local', port=8000, profile='plain', revision='1', threshold=.5))
        self.handler.path = '/api/send'
        request = dict(session=tab, revision=chat.revision, embedding_revision=previous, text='hello')
        with patch('flicker_chat.providers.generate') as generate, patch('flicker_chat.memory.create') as create:
            with self.assertRaisesRegex(ValueError, 'Embedding settings changed'):
                self.handler.dispatch(self.db, request)
            generate.assert_not_called()
            create.assert_not_called()
