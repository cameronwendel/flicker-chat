import json
import unittest
from contextlib import closing
from unittest.mock import patch

from flicker_chat import chat_imports, chat_trace, knowledge, ledger, memory, privacy
from tests.test_chat_imports import fixture


class PrivacyExport(unittest.TestCase):
    def setUp(self):
        self.db = self.enterContext(closing(memory.connect(':memory:')))
        memory.install(self.db)
        self.key = memory.create(self.db, 'Synthetic')
        self.db.execute("INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,1,'Question','Offline answer','offline')", (self.key,))
        self.db.execute("INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,2,'Next','AI answer','model')", (self.key,))
        self.db.execute("UPDATE threads SET trace='RAW PREVIEW' WHERE id=?", (self.key,))
        self.turns = list(self.db.execute('SELECT id FROM turns WHERE thread=? ORDER BY seq', (self.key,)))
        ledger.supersede(self.db, self.key, self.turns[0][0], self.turns[1][0])
        sample = memory.create(self.db, 'Sample', sample=True)
        self.db.execute("INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,1,'SAMPLE TEXT','sample','sample')", (sample,))
        self.db.execute("UPDATE threads SET trace='sample preview' WHERE id=?", (sample,))
        records = chat_imports.prepare(fixture(), 'Synthetic account')
        chat_imports.save(self.db, records, [0])
        chat_trace.start(self.db, self.key, 'local', 'model', 123)

    def test_inventory_and_scopes(self):
        counts = privacy.inventory(self.db)
        self.assertEqual((1, 2, 1, 1, 2), tuple(counts[k] for k in
                         ('threads', 'turns', 'imports', 'diagnostics', 'previews')))
        bundle = privacy.export_data(self.db, ['chats'])
        self.assertNotIn('imports', bundle)
        self.assertNotIn('diagnostics', bundle)
        text = json.dumps(bundle)
        self.assertNotIn('RAW PREVIEW', text)
        self.assertNotIn('SAMPLE TEXT', text)
        chat, = bundle['chats']
        self.assertEqual(['offline', 'ai_generated'], [x['origin']['assistant'] for x in chat['turns']])
        self.assertEqual(self.turns[1][0], chat['corrections'][self.turns[0][0]])
        self.assertEqual(chat['id'], privacy.export_chat(self.db, self.key)['id'])
        self.assertEqual('external_import', privacy.export_data(self.db, ['imports'])['imports'][0]['origin'])
        receipts = privacy.export_data(self.db, ['diagnostics'])['diagnostics']
        self.assertEqual('pending_or_interrupted', receipts[0]['status'])
        self.assertEqual('pending', self.db.execute('SELECT status FROM chat_attempts').fetchone()[0])

    def test_invalid_scope_and_limits(self):
        for scopes in ([], ['chats', 'chats'], ['settings'], 'chats', [None]):
            with self.subTest(scopes=scopes), self.assertRaises(ValueError):
                privacy.export_data(self.db, scopes)
        with patch.object(privacy, 'MAX_RAW_BYTES', 10), self.assertRaisesRegex(ValueError, 'too large'):
            privacy.export_data(self.db, ['chats'])
        with patch.object(privacy, 'MAX_ROWS', 1), self.assertRaisesRegex(ValueError, 'too large'):
            privacy.export_data(self.db, ['chats'])

    def test_real_turn_in_sample_thread_and_annotations(self):
        sample = self.db.execute("SELECT id FROM threads WHERE sample=1").fetchone()[0]
        sample_id = self.db.execute("SELECT id FROM turns WHERE thread=?", (sample,)).fetchone()[0]
        self.db.execute("INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,2,'Real text','Response','offline')", (sample,))
        real_id = self.db.execute("SELECT id FROM turns WHERE thread=? AND seq=2", (sample,)).fetchone()[0]
        self.db.execute("INSERT INTO knowledge_items(thread,source_id,kind,text,source_hash) VALUES(?,?,'idea','Real text','hash')", (sample, real_id))
        self.db.execute("INSERT INTO knowledge_items(thread,source_id,kind,text,source_hash) VALUES(?,?,'idea','SAMPLE NOTE','hash')", (sample, sample_id))
        self.db.execute("INSERT INTO followups(thread,source_id,kind) VALUES(?,?,'question')", (sample, real_id))
        bundle = privacy.export_data(self.db, ['chats'])
        chat = next(c for c in bundle['chats'] if c['id'] == sample)
        self.assertTrue(chat['sample_thread'])
        self.assertEqual(['Real text'], [t['user'] for t in chat['turns']])
        self.assertEqual(['Real text'], [n['text'] for n in chat['notes']])
        self.assertEqual(1, len(chat['followups']))
        self.assertNotIn('SAMPLE NOTE', json.dumps(bundle))
        self.assertEqual(2, privacy.inventory(self.db)['threads'])
        self.assertEqual(1, privacy.inventory(self.db)['notes'])

    def test_note_attribution_and_changed_source(self):
        knowledge.add(self.db, self.key, self.turns[1][0], 'idea', 'AI answer')
        turn = privacy.export_chat(self.db, self.key)['turns'][1]
        self.assertEqual(len(turn['turn_sha256']), 64)
        note, = privacy.export_chat(self.db, self.key)['notes']
        self.assertEqual(('assistant', 0, 9, True),
                         tuple(note[k] for k in ('role', 'start', 'end', 'span_verified')))
        self.db.execute("UPDATE turns SET assistant='different' WHERE id=?", (self.turns[1][0],))
        changed, = privacy.export_chat(self.db, self.key)['notes']
        self.assertFalse(changed['span_verified'])
        self.assertIsNone(changed['role'])

    def test_export_prior_archive_without_cross_receipts(self):
        self.db.execute('DROP TABLE cross_answer_evidence')
        self.assertEqual(2, len(privacy.export_chat(self.db, self.key)['turns']))

    def test_import_digest_checked(self):
        self.db.execute("UPDATE imported_chats SET payload='{}'")
        with self.assertRaisesRegex(ValueError, 'changed'):
            privacy.export_data(self.db, ['imports'])
