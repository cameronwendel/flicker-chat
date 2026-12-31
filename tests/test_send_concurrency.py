"""Synthetic send races and blocked vector queue recovery."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from flicker_chat import egress, ledger, memory, semantic, send
from flicker_chat.settings import Connection, EmbeddingConnection


class SendConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "synthetic.db"
        self.db = memory.connect(self.path)
        self.other = memory.connect(self.path)
        self.addCleanup(self.db.close)
        self.addCleanup(self.other.close)
        memory.install(self.db)
        with self.db:
            self.key = memory.create(self.db)
            for seq in range(1, 6):
                self.db.execute("INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,?,?,?,?)",
                                (self.key, seq, f"note {seq}", f"answer {seq}", "offline"))
        self.writer = threading.Lock()
        self.config = Connection("local", "mock")
        self.embedding = EmbeddingConnection()
        self.data = dict(text="What is note 1?", revision=self.config.revision,
                         embedding_revision=self.embedding.revision)

    def current(self):
        return self.config, self.embedding

    def perform(self, key=None):
        return send.perform(self.db, self.writer, self.current, key or self.key, self.data)

    def during_generation(self, action):
        def generate(*args, **kwargs):
            self.assertFalse(self.db.in_transaction)
            self.assertTrue(self.writer.acquire(blocking=False))
            try:
                with self.other:
                    action()
            finally:
                self.writer.release()
            return "synthetic reply", 17
        return patch("flicker_chat.send.providers.generate", side_effect=generate)

    def count(self):
        return self.other.execute("SELECT count(*) FROM turns WHERE thread=?", (self.key,)).fetchone()[0]

    def test_correction_fences_late_result(self):
        ids = [r[0] for r in self.db.execute("SELECT id FROM turns WHERE thread=? ORDER BY seq", (self.key,))]
        with self.during_generation(lambda: ledger.supersede(self.other, self.key, ids[0], ids[1])):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.perform()
        self.assertEqual(5, self.count())

    def test_competing_send_fences_old_result(self):
        def append():
            self.other.execute("INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,6,'other','reply','offline')",
                               (self.key,))
        with self.during_generation(append):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.perform()
        self.assertEqual(6, self.count())

    def test_settings_change_fences_result(self):
        def change():
            self.config = Connection("local", "other")
        with self.during_generation(change):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.perform()
        self.assertEqual(5, self.count())

    def test_failed_new_send_creates_no_thread(self):
        with patch("flicker_chat.send.providers.generate", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                send.perform(self.db, self.writer, self.current, None, self.data)
        self.assertEqual(1, self.db.execute("SELECT count(*) FROM threads").fetchone()[0])

    def test_new_chat_rechecks_foreign_source_after_generation(self):
        with self.db:
            self.db.execute("UPDATE turns SET user='The orchard workshop deadline is May 23.' WHERE seq=1")
        self.data["text"] = "When is the orchard workshop deadline?"
        with self.during_generation(lambda: self.other.execute("DELETE FROM turns WHERE seq=1")):
            with self.assertRaisesRegex(ValueError, "evidence"):
                send.perform(self.db, self.writer, self.current, None, self.data, cross_chat=True)
        self.assertEqual(1, self.db.execute("SELECT count(*) FROM threads").fetchone()[0])

    def test_delete_during_send(self):
        with self.during_generation(lambda: memory.delete(self.other, self.key)):
            with self.assertRaises((LookupError, ValueError)):
                self.perform()
        self.assertEqual(0, self.count())

    def test_embedding_outside_lock_and_source_change(self):
        selection = dict(model="embed", port=1234, profile="plain", revision="v1", threshold=0.5)
        self.embedding = EmbeddingConnection(selection)
        self.data["embedding_revision"] = self.embedding.revision
        with self.db:
            semantic.enqueue(self.db, self.key, selection)
        with patch("flicker_chat.semantic._embed", side_effect=lambda model, port, texts: [(1., 0.)] * len(texts)):
            semantic.run_pending(self.db, selection)
        def embed(*args):
            self.assertFalse(self.db.in_transaction)
            self.assertTrue(self.writer.acquire(blocking=False))
            try:
                with self.other:
                    self.other.execute("UPDATE turns SET user='changed' WHERE thread=? AND seq=1", (self.key,))
            finally:
                self.writer.release()
            return [(1., 0.)]
        with patch("flicker_chat.semantic._embed", side_effect=embed), patch("flicker_chat.send.providers.generate") as generate:
            with self.assertRaisesRegex(ValueError, "changed"):
                self.perform()
            generate.assert_not_called()
        self.assertEqual(5, self.count())


class BlockedVectorTests(unittest.TestCase):
    def test_policy_block_persists_until_explicit_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.db"
            db = memory.connect(path)
            memory.install(db)
            settings = dict(model="mock", port=1234)
            with db:
                key = memory.create(db)
                for seq in range(1, 6):
                    db.execute("INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,?,?,?,'offline')",
                               (key, seq, "note", "answer"))
                semantic.enqueue(db, key, settings)
            with patch("flicker_chat.semantic._embed", side_effect=egress.EgressDenied("offline_only", "Denied")) as embed:
                with self.assertRaises(egress.EgressDenied):
                    semantic.run_pending(db, settings)
                db.close()
                db = memory.connect(path)
                try:
                    self.assertTrue(semantic.status(db, key, settings)["blocked"])
                    with db:
                        semantic.enqueue(db, key, settings)
                    self.assertEqual(0, semantic.run_pending(db, settings))
                    self.assertEqual(1, embed.call_count)
                    with db:
                        self.assertEqual(1, semantic.unblock(db, key, settings))
                    self.assertNotIn("blocked", semantic.status(db, key, settings))
                finally:
                    db.close()
