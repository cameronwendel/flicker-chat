"""Synthetic end-to-end archive exercise using the application's dispatch path."""
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import memory
from flicker_chat.__main__ import Handler, initialize
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


class ProductionSyntheticTests(unittest.TestCase):
    def test_many_conversations_dates_scope_corrections_restart_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'synthetic.sqlite3'
            initialize(path)
            db = memory.connect(path)
            self.addCleanup(db.close)
            handler = object.__new__(Handler)
            handler.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(Connection()),
                                             embedding=EmbeddingConnection())
            session = 'a' * 32
            def call(action, thread=None, **fields):
                handler.path = '/api/' + action
                revision = handler.server.sessions.get(session).revision
                return handler.dispatch(db, dict(thread=thread, session=session, revision=revision,
                    embedding_revision=handler.server.embedding.revision, **fields))

            keys = []
            start_ms = 1796083200000  # 2026-12-01 UTC
            for group in range(12):
                state = call('new')
                key = state['current']
                keys.append(key)
                for index in range(8):
                    ms = start_ms + group * 86400000 + index * 1000
                    text = (f'Synthetic project-{group:02d} station beacon-{group:02d} '
                            f'position-{index:02d} on archive expedition')
                    with patch('time.time_ns', return_value=ms * 1000000):
                        state = call('send', key, text=text)
                    row = state['turns'][-1]
                    self.assertEqual((ms, ms, 'offline', ''),
                                     (row['started_ms'], row['completed_ms'], row['provider'], row['model']))
                older, newer = state['turns'][0]['id'], state['turns'][1]['id']
                call('correct', key, older=older, newer=newer)

            hit = call('search', keys[0], query='beacon-05', match='literal', scope='thread')
            self.assertEqual([], hit['results'])
            hit = call('search', keys[0], query='beacon-05', match='literal', scope='all',
                       date_from='2026-12-06', date_to='2026-12-06', zone='UTC')
            self.assertEqual(8, len(hit['results']))
            self.assertEqual({keys[5]}, {row['thread'] for row in hit['results']})
            by_seq = {row['seq']: row for row in hit['results']}
            self.assertEqual(2, by_seq[1]['superseded_by_seq'])
            original = call('around', keys[5], seq=1)
            self.assertEqual(2, original['turns'][0]['superseded_by_seq'])
            self.assertIn('position-00', original['turns'][0]['user'])
            db.close()
            db = memory.connect(path)
            self.addCleanup(db.close)
            self.assertEqual(96, db.execute("SELECT count(*) FROM turns WHERE mode='offline'").fetchone()[0])
            self.assertEqual(8, len(call('search', keys[0], query='beacon-05', match='literal', scope='all')['results']))
            call('delete', keys[5])
            self.assertEqual([], call('search', keys[0], query='beacon-05', match='literal', scope='all')['results'])
            self.assertEqual([], db.execute('PRAGMA foreign_key_check').fetchall())

    def test_generated_metadata_and_failure_leave_archive_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'synthetic.sqlite3'
            initialize(path)
            with closing(memory.connect(path)) as db:
                handler = object.__new__(Handler)
                handler.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(Connection()),
                                                 embedding=EmbeddingConnection())
                session = 'b' * 32
                def call(action, thread=None, **fields):
                    handler.path = '/api/' + action
                    return handler.dispatch(db, dict(thread=thread, session=session,
                        embedding_revision=handler.server.embedding.revision,
                        revision=handler.server.sessions.get(session).revision, **fields))
                key = call('new')['current']
                call('settings', key, provider='local', model='synthetic-model', port=1234,
                     context=32768, max_output=512, target=0)
                timestamp = 1796083200123
                with patch('time.time_ns', return_value=timestamp * 1000000), \
                     patch('flicker_chat.providers.generate', return_value=('synthetic reply', 42)):
                    row = call('send', key, text='Synthetic named source')['turns'][-1]
                self.assertEqual((timestamp, timestamp, 'local', 'synthetic-model', 'model'),
                                 (row['started_ms'], row['completed_ms'], row['provider'], row['model'], row['mode']))
                with patch('flicker_chat.providers.generate', side_effect=RuntimeError('fixture error')):
                    with self.assertRaisesRegex(RuntimeError, 'fixture error'):
                        call('send', key, text='Failed synthetic input')
                self.assertEqual([], call('search', key, query='Failed synthetic input', match='literal')['results'])
                self.assertEqual(1, len(call('state', key)['turns']))
