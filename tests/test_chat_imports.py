"""Local export fixtures only. Never contact a provider or read an account."""
import json
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from flicker_chat import __main__ as app, backup, chat_imports as imports, chat_trace
from flicker_chat import cross_recall, memory, semantic, send, upgrade
from flicker_chat.settings import Connection, EmbeddingConnection


def fixture(text="The orchard workshop deadline is May 23."):
    return json.dumps([dict(uuid="source", name="Workshop", chat_messages=[
        dict(uuid="a", sender="human", text=text),
        dict(uuid="b", sender="assistant", text="Never share this unrelated reply.")])]).encode()


class ImportedChats(unittest.TestCase):
    def setUp(self):
        self.db = self.enterContext(closing(memory.connect(":memory:")))
        memory.install(self.db)
        self.db.commit()
        self.previews = imports.Previews()
        self.records = imports.prepare(fixture(), "one")
        self.writer = threading.Lock()

    def save(self):
        with self.db:
            self.saved = imports.save(self.db, self.records, [0])
        return imports.search(self.db)["chats"][0]["id"]

    def ask(self, key, question="What is the deadline?", hosted=False, **kw):
        config = Connection("openai", "mock", key="mock-credential") if hosted else Connection("local", "mock")
        embedding = EmbeddingConnection()
        return send.perform(self.db, self.writer, lambda: (config, embedding), key,
                            dict(revision=config.revision, embedding_revision=embedding.revision, text=question),
                            cross_chat=True, **kw)

    def test_preview_is_ephemeral_single_use_and_bound_to_selection(self):
        ticket = self.previews.ticket()
        self.previews.take(ticket, upload=True)
        with self.assertRaises(ValueError):
            self.previews.take(ticket, upload=True)
        result = self.previews.stage(self.db, fixture(), "one")
        self.assertNotIn("May 23", str(result))
        self.assertEqual("new", result["chats"][0]["status"])
        self.assertEqual(0, imports.search(self.db)["total"])
        staged = self.previews.take(result["preview"])
        self.assertEqual(self.records, staged)
        with self.assertRaises(ValueError):
            self.previews.take(result["preview"])
        for invalid in ([True], [1], [-1], [0, 0], [], "0"):
            with self.assertRaises(ValueError):
                imports.save(self.db, staged, invalid)

    def test_versioning_selection_atomicity_and_batch_removal(self):
        first = self.save()
        self.assertEqual("duplicate", imports.describe(self.db, self.records)[0]["status"])
        changed = imports.prepare(fixture("May 24."), "one")
        second = imports.prepare(fixture(), "two")
        self.assertEqual(["conflict", "new"], [i["status"] for i in imports.describe(self.db, changed+second)])
        with self.assertRaisesRegex(RuntimeError, "cancel"), self.db:
            imports.save(self.db, changed+second, [0,1])
            raise RuntimeError("cancel")
        self.assertEqual(1, imports.search(self.db)["total"])
        with self.db:
            saved = imports.save(self.db, changed+second+self.records, [0,1,2])
        self.assertEqual((2,1), (saved["imported"], saved["skipped"]))
        self.assertEqual(2, imports.search(self.db, "MAY 23")["total"])
        with self.db:
            self.assertEqual(2, imports.delete(self.db, saved)["deleted"])
        self.assertEqual("human", imports.read(self.db, first)["messages"][0]["role"])

    def test_import_never_becomes_global_recall_or_embedding_input(self):
        source = self.save()
        with self.db:
            key = imports.continue_local(self.db, source, "a")
        self.assertFalse(memory.history(self.db, key))
        with patch("flicker_chat.providers.generate", return_value=("May 23", 55)) as model:
            self.ask(key, "The orchard workshop deadline is May 24.")
        prompt = model.call_args.args[2]
        self.assertIn("May 23", str(prompt))
        self.assertNotIn("unrelated reply", str(prompt))
        self.assertNotIn("May 23", str(memory.history(self.db, key)[0]["user"]))
        self.assertEqual([], cross_recall.find(self.db, None, "When is the orchard workshop deadline?", []))
        with self.db:
            semantic.enqueue_archive(self.db, dict(model="mock", port=1234))
            self.assertEqual(0, self.db.execute("SELECT count(*) FROM vector_jobs").fetchone()[0])
        with patch("flicker_chat.providers.generate") as model:
            with self.assertRaisesRegex(ValueError, "local-only"):
                self.ask(key, hosted=True)
            with self.db:
                imports.delete(self.db, {"id":source})
            self.assertIsNone(imports.linked(self.db, key))
            self.assertIsNone(memory.thread(self.db,key)["trace"])
            with self.assertRaisesRegex(ValueError, "local-only"):
                self.ask(key, hosted=True)
            model.assert_not_called()

    def test_cross_chat_reply_stays_local_after_source_removal(self):
        with self.db:
            origin = memory.create(self.db)
            memory.append(self.db, origin, "The orchard workshop deadline is May 23.", "", {"seq":1}, "offline")
        with patch("flicker_chat.providers.generate", return_value=("May 23", 9)):
            key, _, _ = self.ask(None, "When is the orchard workshop deadline?")
        self.assertTrue(imports.restricted(self.db,key))
        with self.db:
            memory.delete(self.db, origin)
        with patch("flicker_chat.providers.generate") as model, self.assertRaisesRegex(ValueError, "local-only"):
            self.ask(key, hosted=True)
        model.assert_not_called()

    def test_credential_in_selected_import_is_not_dispatched(self):
        self.records = imports.prepare(fixture("synthetic-credential"), "one")
        source = self.save()
        with self.db:
            key = imports.continue_local(self.db, source, "a")
        config = Connection("local","mock",key="synthetic-credential")
        embedding = EmbeddingConnection()
        with patch("flicker_chat.providers.generate") as model, self.assertRaisesRegex(ValueError,"connection key"):
            send.perform(self.db,self.writer,lambda:(config,embedding),key,
                         dict(text="hello",revision=config.revision,embedding_revision=embedding.revision))
        model.assert_not_called()
        self.assertNotIn("synthetic-credential",repr(chat_trace.recent(self.db)))

    def test_deleted_during_generation_rejects_late_result(self):
        source = self.save()
        with self.db:
            key = imports.continue_local(self.db,source,"a")
        def delete(*args, **kwargs):
            with self.db:
                imports.delete(self.db, {"id":source})
            return "late reply", 12
        with patch("flicker_chat.providers.generate", side_effect=delete), self.assertRaisesRegex(ValueError,"changed"):
            self.ask(key, generation=lambda:0)
        self.assertEqual([], memory.history(self.db,key))
        self.assertEqual("response_not_committed", chat_trace.recent(self.db)[0]["status"])

    def test_old_archive_upgrade_new_data_backup_restore(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        old, new, restored = [root / name for name in ("old","new","restored")]
        app.initialize(old)
        with closing(memory.connect(old)) as db, db:
            for kind in ("INSERT", "DELETE"):
                db.execute("DROP TRIGGER restrict_cross_"+kind)
            for table in ("local_context", "imported_chats", "chat_attempts"):
                db.execute("DROP TABLE "+table)
            db.execute("PRAGMA user_version=2")
        before = old.read_bytes()
        with self.assertRaises(backup.BackupRequired):
            app.initialize(old)
        upgrade.migrate(old, new, backup_to=root/"recovery")
        self.assertEqual(before, old.read_bytes())
        with closing(memory.connect(new)) as db, db:
            imports.save(db,self.records,[0])
            key = imports.continue_local(db,imports.search(db)["chats"][0]["id"],"a")
        backup.create(new,root/"snapshot")
        backup.restore(root/"snapshot",restored)
        app.initialize(restored)
        with closing(memory.connect(restored)) as db:
            self.assertIn("May 23", imports.linked(db,key)["text"])
            self.assertTrue(imports.restricted(db,key))
