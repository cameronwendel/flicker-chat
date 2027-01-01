import copy
import json
import io
import shutil
import subprocess
import zipfile
from unittest.mock import patch
import tempfile
from pathlib import Path
import unittest
from contextlib import closing

from flicker_chat import chat_imports, evidence, knowledge, ledger, memory, privacy


class NativePortability(unittest.TestCase):
    def setUp(self):
        self.source = self.enterContext(closing(memory.connect(':memory:')))
        memory.install(self.source)
        self.key = memory.create(self.source, 'Portability')
        for seq, user, assistant in [(1, 'Earlier source', 'First answer'), (2, 'Updated source', 'Second answer')]:
            self.source.execute('INSERT INTO turns(thread,seq,user,assistant,mode,started_ms,completed_ms) VALUES(?,?,?,?,?,?,?)',
                                (self.key, seq, user, assistant, 'model', 1234 + seq, 2345 + seq))
        rows = list(self.source.execute('SELECT * FROM turns ORDER BY seq'))
        knowledge.add(self.source, self.key, rows[1]['id'], 'idea', 'Updated')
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

    def test_verified_note_cannot_supply_its_own_source_or_bypass_validation(self):
        self.assertTrue(self.chat['notes'][0]['span_verified'])
        for changes in (dict(user='Changed source', text='Changed'), dict(span_verified='false'),
                        dict(start=False), dict(source_id=2.0)):
            bad = copy.deepcopy(self.chat)
            bad['notes'][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.prepare(bad)

    def test_native_references_require_integer_ids(self):
        for field in ('older_id', 'seq', 'corrections'):
            bad = copy.deepcopy(self.chat)
            if field == 'older_id':
                bad['correction_records'][0]['older_id'] = True
            elif field == 'seq':
                bad['turns'][1]['evidence'][0]['seq'] = True
            else:
                bad['corrections'] = {'1': 2.0}
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.prepare(bad)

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

    def test_wrapper_warnings_do_not_change_native_identity(self):
        raw = json.dumps(self.chat).encode()
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as out:
            out.writestr('chat.json', raw)
            out.writestr('readme.txt', 'extra')
        plain = chat_imports.prepare(raw, 'one')
        zipped = chat_imports.prepare(archive.getvalue(), 'one')
        self.assertEqual(plain[0]['digest'], zipped[0]['digest'])
        warnings = chat_imports.describe(self.dest, zipped)[0]['warnings']
        self.assertIn('Other archive entries omitted', warnings)
        with self.dest:
            chat_imports.save(self.dest, zipped, [0])
        self.assertEqual('duplicate', chat_imports.describe(self.dest, plain)[0]['status'])
        imported = chat_imports.read(self.dest, chat_imports.search(self.dest)['chats'][0]['id'])
        self.assertNotIn('Other archive entries omitted', imported['warnings'])
        with self.dest:
            self.assertEqual(0, chat_imports.save(self.dest, plain, [0])['imported'])
        fresh = self.enterContext(closing(memory.connect(':memory:')))
        memory.install(fresh)
        with fresh:
            chat_imports.save(fresh, plain, [0])
        self.assertEqual('duplicate', chat_imports.describe(fresh, zipped)[0]['status'])

    def test_native_conversation_cap_before_normalization_json_and_zip(self):
        from flicker_chat import chat_formats, native_portability
        bundle = {'format':'flicker-archive-v1', 'chats':[self.chat, self.chat]}
        raw = json.dumps(bundle).encode()
        with patch.object(chat_formats, 'MAX_CONVERSATIONS', 1), patch.object(native_portability, 'conversation', wraps=native_portability.conversation) as convert:
            with self.assertRaisesRegex(ValueError, 'conversation limit'):
                chat_imports.prepare(raw, 'one')
            convert.assert_not_called()
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as out:
            out.writestr('first.json', json.dumps(self.chat))
            out.writestr('second.json', json.dumps(self.chat))
        with patch.object(chat_formats, 'MAX_CONVERSATIONS', 1), patch.object(native_portability, 'conversation', wraps=native_portability.conversation) as convert:
            with self.assertRaisesRegex(ValueError, 'conversation limit'):
                chat_imports.prepare(archive.getvalue(), 'one')
            self.assertEqual(1, convert.call_count)

    def test_omitted_sample_and_stale_sources_remain_unavailable(self):
        key = memory.create(self.source, 'Sample', sample=True)
        self.source.execute("INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,1,'Sample source','Sample reply','sample')", (key,))
        self.source.execute("INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,2,'Real question','Real answer','model')", (key,))
        source = self.source.execute('SELECT * FROM turns WHERE thread=? AND seq=1', (key,)).fetchone()
        evidence.save(self.source, key, 2, [evidence.reference(source, 'user', 0, 6, 'warm', 'test')])
        chat = privacy.export_chat(self.source, key)
        self.assertEqual(1, len(chat['turns']))
        records = self.prepare(chat)
        with self.dest:
            chat_imports.save(self.dest, records, [0])
        imported = chat_imports.read(self.dest, chat_imports.search(self.dest)['chats'][0]['id'])['native_chat']
        self.assertEqual(chat['turns'][0]['evidence'], imported['turns'][0]['evidence'])
        stale = copy.deepcopy(chat)
        stale['sample_thread'] = False
        stale['turns'][0]['evidence'][0]['stale'] = True
        stale['turns'][0]['evidence'][0]['start'] = None
        stale['turns'][0]['evidence'][0]['end'] = None
        self.prepare(stale)
        broken = copy.deepcopy(stale)
        broken['turns'][0]['evidence'][0]['stale'] = False
        with self.assertRaisesRegex(ValueError, 'missing turn'):
            self.prepare(broken)

    @unittest.skipUnless(shutil.which('node'), 'Node.js is unavailable')
    def test_provenance_displays_codepoint_spans(self):
        script = Path(__file__).resolve().parents[1] / 'flicker_chat/static/app.js'
        js = r"""
const fs = require('fs');
const source = fs.readFileSync(process.argv[1], 'utf8');
const start = source.indexOf('function nativeProvenance(');
const end = source.indexOf('async function diagnosticsPopup(', start);
if (start < 0 || end < 0) throw Error('Provenance view not found');
function el(tag, cls, text) { return {text, children:[], append(...items) { this.children.push(...items); }}; }
eval(source.slice(start, end));
const panel = el('div');
nativeProvenance(panel, {id:'x', turns:[{id:1,seq:1,user:'🪐target',assistant:'',mode:'model'},
  {id:2,seq:2,user:'q',assistant:'a',mode:'model',evidence:[{thread:'x',seq:1,role:'user',start:1,end:7}]}]});
const lines = panel.children[0].children.map(x => x.text || '');
if (!lines.some(x => x.endsWith('span 1–7: target'))) throw Error(JSON.stringify(lines));
"""
        subprocess.run([shutil.which('node'), '-e', js, str(script)], check=True, capture_output=True, text=True)
