import copy
import json
import tempfile
from pathlib import Path
import unittest
from contextlib import closing

from flicker_chat import chat_imports, evidence, ledger, memory, privacy


class NativePortability(unittest.TestCase):
    def setUp(self):
        self.source = self.enterContext(closing(memory.connect(':memory:')))
        memory.install(self.source)
        self.key = memory.create(self.source, 'Portability')
        for seq, user, assistant in [(1, 'Earlier source', 'First answer'), (2, 'Updated source', 'Second answer')]:
            self.source.execute('INSERT INTO turns(thread,seq,user,assistant,mode,started_ms,completed_ms) VALUES(?,?,?,?,?,?,?)',
                                (self.key, seq, user, assistant, 'model', 1234 + seq, 2345 + seq))
        rows = list(self.source.execute('SELECT * FROM turns ORDER BY seq'))
        ledger.supersede(self.source, self.key, rows[0]['id'], rows[1]['id'])
        evidence.save(self.source, self.key, 2, [evidence.reference(rows[0], 'user', 0, 7, 'warm', 'test')])
        self.chat = privacy.export_chat(self.source, self.key)
        self.dest = self.enterContext(closing(memory.connect(':memory:')))
        memory.install(self.dest)

    def prepare(self, item, account='one'):
        return chat_imports.prepare(json.dumps(item).encode(), account)

    def test_native_roundtrip_and_archive_duplicate(self):
        records = self.prepare(self.chat)
        with self.dest:
            self.assertEqual(1, chat_imports.save(self.dest, records, [0])['imported'])
        ident = chat_imports.search(self.dest)['chats'][0]['id']
        native = chat_imports.read(self.dest, ident)['native_chat']
        self.assertEqual(json.loads(json.dumps(self.chat)), native)
        self.assertEqual('duplicate', chat_imports.describe(self.dest, self.prepare(native, 'other'))[0]['status'])
        bundle = privacy.export_data(self.dest, ['imports'])
        self.assertEqual('duplicate', chat_imports.describe(self.dest, self.prepare(bundle))[0]['status'])
        self.assertEqual(0, self.dest.execute('SELECT count(*) FROM threads').fetchone()[0])
        fresh = self.enterContext(closing(memory.connect(':memory:')))
        memory.install(fresh)
        with fresh:
            chat_imports.save(fresh, self.prepare(bundle), [0])
        item = chat_imports.read(fresh, chat_imports.search(fresh)['chats'][0]['id'])
        self.assertEqual(native, item['native_chat'])

    def test_invalid_reference_rejected_before_save(self):
        for change in ('correction', 'span', 'hash'):
            bad = copy.deepcopy(self.chat)
            if change == 'correction': bad['correction_records'][0]['newer_id'] = 999
            elif change == 'span': bad['turns'][1]['evidence'][0]['end'] = 999
            else: bad['turns'][0]['user'] = 'modified'
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.prepare(bad)
        self.assertEqual(0, chat_imports.search(self.dest)['total'])

    def test_preexisting_archive_and_atomic_invalid_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'existing.sqlite3')
            with closing(memory.connect(path)) as db:
                memory.install(db)
                memory.create(db, 'Existing')
                db.commit()
            with closing(memory.connect(path)) as db:
                records = self.prepare(self.chat)
                with db:
                    chat_imports.save(db, records, [0])
                self.assertEqual(1, db.execute('SELECT count(*) FROM threads').fetchone()[0])
                self.assertEqual(1, chat_imports.search(db)['total'])
                broken = copy.deepcopy(self.chat)
                broken['correction_records'][0]['newer_id'] = 999
                with self.assertRaises(ValueError):
                    self.prepare({'format': 'flicker-archive-v1', 'chats': [self.chat, broken]})
                self.assertEqual(1, chat_imports.search(db)['total'])

    def test_archive_chat_scope(self):
        bundle = privacy.export_data(self.source, ['chats'])
        self.assertEqual(self.prepare(self.chat)[0]['digest'], self.prepare(bundle)[0]['digest'])
