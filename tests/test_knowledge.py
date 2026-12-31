import unittest
from flicker_chat import knowledge, ledger, memory


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        self.addCleanup(self.db.close)
        memory.install(self.db)
        knowledge.install(self.db)
        self.key = memory.create(self.db)
        self.other = memory.create(self.db)
        for i, key, text in [(1, self.key, 'Use SQLite.'), (2, self.key, 'Keep data local.'), (3, self.other, 'Other topic.'), (4, self.key, 'Use Postgres.')]:
            self.db.execute("INSERT INTO turns(id,thread,seq,user,assistant,mode) VALUES(?,?,?,?,'','offline')", (i,key,i,text))

    def test_explicit_provenance_links_and_scope(self):
        a = knowledge.add(self.db, self.key, 1, 'decision', 'Use SQLite.')
        b = knowledge.add(self.db, self.key, 2, 'constraint', 'data local')
        c = knowledge.add(self.db, self.other, 3, 'idea', 'Other topic.')
        knowledge.link(self.db, self.key, b, a, 'supports')
        self.assertEqual([{'from_id': b, 'to_id': a, 'kind': 'supports'}], knowledge.list_links(self.db, self.key))
        with self.assertRaises(LookupError): knowledge.link(self.db, self.key, a, c, 'related')
        with self.assertRaises(ValueError): knowledge.add(self.db, self.key, 1, 'decision', 'invented')
        with self.assertRaises(ValueError): knowledge.add(self.db, self.key, 1, 'fact', 'Use SQLite.')
        self.assertEqual(2, len(knowledge.list_items(self.db, self.key)))
        knowledge.remove(self.db, self.key, a)
        self.assertEqual([], knowledge.list_links(self.db, self.key))

    def test_source_replacement_mutation_and_deletion(self):
        a = knowledge.add(self.db, self.key, 1, 'decision', 'Use SQLite.')
        b = knowledge.add(self.db, self.key, 2, 'constraint', 'Keep data local.')
        knowledge.link(self.db, self.key, a, b, 'related')
        ledger.supersede(self.db, self.key, 1, 4)
        self.assertEqual([b], [x['id'] for x in knowledge.list_items(self.db, self.key)])
        self.assertEqual([], knowledge.list_links(self.db, self.key))
        with self.assertRaises(ValueError): knowledge.add(self.db, self.key, 1, 'decision', 'Use SQLite.')
        ledger.undo(self.db, self.key, 1)
        self.db.execute("UPDATE turns SET user='Changed' WHERE id=1")
        self.assertEqual([b], [x['id'] for x in knowledge.list_items(self.db, self.key)])
        self.db.execute('DELETE FROM turns WHERE id=2')
        self.assertEqual([], knowledge.list_items(self.db, self.key))
        self.assertEqual([], knowledge.list_links(self.db, self.key))

    def test_relevant_items_require_overlap_and_current_source(self):
        item = knowledge.add(self.db, self.key, 1, 'decision', 'Use SQLite.')
        # One content term is intentionally insufficient.
        self.assertEqual([], knowledge.relevant_items(self.db, self.key, 'Should we use SQLite?'))
        other = knowledge.add(self.db, self.key, 2, 'constraint', 'Keep data local.')
        self.assertEqual([other], [x['id'] for x in knowledge.relevant_items(self.db, self.key, 'Keep data local?')])
        self.assertEqual([], knowledge.relevant_items(self.db, self.other, 'Keep data local?'))
        self.db.execute("UPDATE turns SET user='Different' WHERE id=2")
        self.assertEqual([], knowledge.relevant_items(self.db, self.key, 'Keep data local?'))

    def test_ambiguous_legacy_notes_fail_closed_and_new_notes_keep_speaker(self):
        user, assistant = 'aaa blue sky', 'blue sky'
        self.db.execute('UPDATE turns SET user=?, assistant=? WHERE id=1', (user, assistant))
        for text in ('aaa', 'aa', 'blue sky'):
            self.db.execute('INSERT INTO knowledge_items(thread,source_id,kind,text,source_hash) VALUES(?,1,?,?,?)',
                            (self.key, 'decision', text, knowledge._hash(user, assistant)))
        self.assertEqual(['aaa'], [note['text'] for note in knowledge.list_items(self.db, self.key)])
        with self.assertRaises(ValueError):
            knowledge.add(self.db, self.key, 1, 'idea', 'blue sky')
        item = knowledge.add(self.db, self.key, 1, 'idea', 'blue sky', role='assistant', start=0, end=8)
        knowledge.install(self.db)
        note = knowledge.list_items(self.db, self.key)[0]
        self.assertEqual((item, 'assistant', 0, 8), (note['id'], note['role'], note['start'], note['end']))
        for value in ('v2:assistant:0:8:bad', 'v2:assistant:broken', 'v2:user:4:12:' + note['source_hash']):
            self.db.execute('UPDATE knowledge_items SET source_hash=? WHERE id=?', (value, item))
            self.assertEqual(['aaa'], [n['text'] for n in knowledge.list_items(self.db, self.key)])
