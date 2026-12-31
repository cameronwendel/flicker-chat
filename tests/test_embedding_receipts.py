"""Synthetic embedding transport and receipt lifecycle tests."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flicker_chat import memory, privacy_policy, providers, semantic


class FakeConnection:
    def __init__(self, action=None, fail=False):
        self.action = action
        self.fail = fail
        self.body = None

    def request(self, method, path, body, headers):
        self.body = body
        if self.fail:
            raise OSError('synthetic network failure')
        if self.action:
            self.action()

    def getresponse(self):
        return self

    @property
    def status(self):
        return 200

    def read(self, size):
        count = len(json.loads(self.body)['input'])
        return json.dumps({'data': [{'index': i, 'embedding': [0.6, 0.8]}
                                    for i in range(count)]}).encode()

    def close(self):
        pass


class EmbeddingReceiptTests(unittest.TestCase):
    def setUp(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'fixture.db'
        self.db = memory.connect(path)
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.worker = memory.connect(path)
        self.addCleanup(self.worker.close)
        self.key = memory.create(self.db)
        self.settings = dict(model='synthetic-embedding', port=8001, profile='plain',
                             revision='fixture', threshold=.5)
        with self.db:
            self.db.executemany('INSERT INTO turns(thread, seq, user, assistant, mode) VALUES (?, ?, ?, ?, ?)',
                                [(self.key, i, 'secret synthetic user', 'synthetic answer', 'offline')
                                 for i in range(1, 6)])
            semantic.enqueue(self.db, self.key, self.settings)

    def run_with(self, connection):
        with patch('flicker_chat.providers.model_connection', return_value=connection):
            return semantic.run_pending(self.worker, self.settings)

    def receipt(self):
        return dict(self.db.execute('SELECT * FROM chat_attempts').fetchone())

    def test_committed_receipt_hashes_wire_body_without_content(self):
        conn = FakeConnection()
        self.assertEqual(2, self.run_with(conn))
        row = self.receipt()
        self.assertEqual(('embedding_committed', 'local', 'response_received'),
                         (row['status'], row['provider'], row['finish_reason']))
        self.assertEqual(hashlib.sha256(conn.body).hexdigest(), row['request_sha256'])
        self.assertIsNone(row['model'])
        self.assertNotIn('secret synthetic user', repr(row))

    def test_delivery_uncertain_and_retry_preserved(self):
        conn = FakeConnection(fail=True)
        with self.assertRaisesRegex(RuntimeError, 'Cannot reach'):
            self.run_with(conn)
        row = self.receipt()
        self.assertEqual(('embedding_uncertain', 'dispatch_uncertain'), (row['status'], row['finish_reason']))
        self.assertEqual(hashlib.sha256(conn.body).hexdigest(), row['request_sha256'])
        self.assertEqual(1, semantic.status(self.db, self.key, self.settings)['attempts'])

    def test_response_revoked_after_source_edit(self):
        def edit():
            with self.db:
                self.db.execute("UPDATE turns SET user='changed' WHERE thread=? AND seq=1", (self.key,))
        conn = FakeConnection(action=edit)
        self.assertEqual(0, self.run_with(conn))
        row = self.receipt()
        self.assertEqual(('embedding_revoked', 'response_received'), (row['status'], row['finish_reason']))
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM vector_data').fetchone()[0])

    def test_response_received_but_commit_fails(self):
        conn = FakeConnection()
        with patch('flicker_chat.semantic._store', side_effect=RuntimeError('synthetic commit failure')):
            with self.assertRaisesRegex(RuntimeError, 'synthetic commit failure'):
                self.run_with(conn)
        row = self.receipt()
        self.assertEqual(('embedding_failed', 'response_received'), (row['status'], row['finish_reason']))
        self.assertEqual(1, semantic.status(self.db, self.key, self.settings)['attempts'])
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM vector_data').fetchone()[0])

    def test_clear_during_dispatch_does_not_recreate_receipt(self):
        def clear():
            with self.db:
                privacy_policy.clear(self.db)
        self.assertEqual(2, self.run_with(FakeConnection(action=clear)))
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM chat_attempts').fetchone()[0])

    def test_import_added_during_approval_blocks_dispatch(self):
        conn = FakeConnection()
        def dispatch(target, purpose, method, path, body, api_key, thread, send):
            with self.db:
                self.db.execute("INSERT INTO local_context(thread,kind) VALUES (?,'import')", (self.key,))
            return send()
        with providers.use_dispatch(dispatch):
            with self.assertRaisesRegex(RuntimeError, 'changed before dispatch'):
                self.run_with(conn)
        self.assertIsNone(conn.body)
        self.assertEqual('embedding_revoked', self.receipt()['status'])

    def test_import_added_after_dispatch_revokes_commit(self):
        def mark_import():
            with self.db:
                self.db.execute("INSERT INTO local_context(thread,kind) VALUES (?,'import')", (self.key,))
        self.assertEqual(0, self.run_with(FakeConnection(action=mark_import)))
        self.assertEqual('embedding_revoked', self.receipt()['status'])
        self.assertEqual('response_received', self.receipt()['finish_reason'])
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM vector_data').fetchone()[0])

    def test_delete_during_dispatch_cascades_receipt(self):
        def delete():
            with self.db:
                memory.delete(self.db, self.key)
        self.assertEqual(0, self.run_with(FakeConnection(action=delete)))
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM chat_attempts').fetchone()[0])

    def test_disabled_retention_does_not_create_receipt(self):
        with self.db:
            policy = privacy_policy.read(self.db)
            privacy_policy.update(self.db, {'request_preview': False, 'retention_days': 0,
                                             'policy_revision': policy['revision']})
        self.assertEqual(2, self.run_with(FakeConnection()))
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM chat_attempts').fetchone()[0])

    def test_stale_import_job_never_dispatches(self):
        with self.db:
            self.db.execute("INSERT INTO local_context(thread,kind) VALUES (?,'import')", (self.key,))
        conn = FakeConnection()
        self.assertEqual(0, self.run_with(conn))
        self.assertIsNone(conn.body)
        self.assertEqual(0, self.db.execute('SELECT count(*) FROM chat_attempts').fetchone()[0])

    def test_revocation_after_approval_stops_wire_dispatch(self):
        conn = FakeConnection()
        def dispatch(target, purpose, method, path, body, key, thread, send):
            with self.db:
                self.db.execute("UPDATE turns SET user='revised' WHERE thread=? AND seq=1", (self.key,))
            return send()
        with providers.use_dispatch(dispatch):
            with self.assertRaisesRegex(RuntimeError, 'changed before dispatch'):
                self.run_with(conn)
        self.assertIsNone(conn.body)
        row = self.receipt()
        self.assertEqual(('embedding_revoked', 'not_dispatched'), (row['status'], row['finish_reason']))
        self.assertIsNone(row['request_sha256'])


if __name__ == '__main__':
    unittest.main()
