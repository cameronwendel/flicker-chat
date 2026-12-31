"""Exercise the durable queue against SQLite with no live embedding service."""

import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flicker_chat import memory, semantic


class VectorJobTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.db"
        self.db = memory.connect(self.path)
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.worker = memory.connect(self.path)
        self.addCleanup(self.worker.close)
        self.key = memory.create(self.db)
        self.settings = dict(model="local/mock", port=8001, profile="e5",
                             revision="fixture-v1", threshold=0.5)
        self.embed = self.enterContext(patch("flicker_chat.semantic._embed"))
        self.embed.side_effect = lambda model, port, texts: [(0.6, 0.8)] * len(texts)

    def append(self, key, start, stop):
        self.db.executemany("""
            INSERT INTO turns(thread, seq, user, assistant, mode)
            VALUES (?, ?, ?, 'response', 'offline')
        """, ((key, seq, f"note {seq}") for seq in range(start, stop + 1)))

    def queue(self, count=5):
        with self.db:
            self.append(self.key, 1, count)
            semantic.enqueue(self.db, self.key, self.settings)

    def status(self):
        return semantic.status(self.db, self.key, self.settings)

    def test_rollback_then_restart_and_drain_only_requested_thread(self):
        self.append(self.key, 1, 14)
        self.append(memory.create(self.db, sample=True), 1, 8)
        self.db.commit()
        semantic.enqueue(self.db, self.key, self.settings)
        self.db.rollback()
        self.assertEqual(0, semantic.run_pending(self.worker, self.settings))
        with self.db:
            self.assertEqual(1, semantic.enqueue(self.db, self.key, self.settings))
            self.assertEqual(0, semantic.enqueue(self.db, self.key, self.settings))
        self.embed.assert_not_called()
        self.assertEqual(11, self.status()["pending"])
        self.assertEqual(8, semantic.run_pending(self.worker, self.settings))
        self.assertEqual("passage: User: note 1\nAssistant: response", self.embed.call_args.args[2][0])
        self.assertEqual(3, self.status()["pending"])
        self.worker.close()
        self.assertEqual(3, semantic.run_pending(self.db, self.settings))
        self.assertEqual(0, semantic.run_pending(self.db, self.settings))
        self.assertEqual(2, self.embed.call_count)
        self.assertEqual(dict(pending=0, attempts=0), self.status())
        rows = self.db.execute("SELECT * FROM vector_data").fetchall()
        self.assertEqual(11, len(rows))
        self.assertTrue(all(row["thread"] == self.key for row in rows))
        self.assertEqual(struct.pack("<2f", 0.6, 0.8), rows[0]["vector"])
        self.assertEqual(32, len(rows[0]["source_hash"]))

    def test_network_error_retries_later_and_keeps_new_work(self):
        self.queue()
        with patch("flicker_chat.semantic.time.time", return_value=10):
            self.embed.side_effect = RuntimeError("unavailable")
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                semantic.run_pending(self.worker, self.settings)
            with self.db:
                self.append(self.key, 6, 6)
                semantic.enqueue(self.db, self.key, self.settings)
            self.assertEqual(dict(pending=3, attempts=1), self.status())
            self.assertEqual(0, semantic.run_pending(self.worker, self.settings))
            self.embed.assert_called_once()
        self.embed.side_effect = None
        self.embed.return_value = [(1.0, 0.0)] * 3
        self.assertEqual(3, semantic.run_pending(self.worker, self.settings))
        self.assertEqual(dict(pending=0, attempts=0), self.status())

    def test_revision_and_dimension_changes(self):
        self.queue()
        self.assertEqual(1, semantic.run_pending(self.worker, self.settings, limit=1))
        self.embed.side_effect = None
        self.embed.return_value = [(1.0, 0.0, 0.0)]
        with self.assertRaisesRegex(RuntimeError, "dimensions"):
            semantic.run_pending(self.worker, self.settings)
        self.assertEqual(dict(pending=1, attempts=1), self.status())
        with self.assertRaisesRegex(RuntimeError, "dimensions"):
            semantic.search(self.db, self.key, "query", **self.settings)
        other = dict(self.settings, revision="fixture-v2")
        self.assertEqual([], semantic.search(self.db, self.key, "query", **other))
        self.assertEqual(0, semantic.run_pending(self.worker, other))
        with self.db:
            semantic.enqueue(self.db, self.key, other)
        self.assertEqual(1, semantic.run_pending(self.worker, other, limit=1))
        self.assertEqual(1, len(semantic.search(self.db, self.key, "query", **other)))
        self.assertEqual(["query: query"], self.embed.call_args.args[2])
        self.assertEqual(2, self.db.execute("SELECT count(*) FROM vector_spaces").fetchone()[0])

    def test_delete_during_network_call_cannot_resurrect_reused_rowid(self):
        self.queue()
        self.assertEqual(1, semantic.run_pending(self.worker, self.settings, limit=1))

        def delete_and_reuse(*args):
            self.assertFalse(self.worker.in_transaction)
            with self.db:
                memory.delete(self.db, self.key)
                other = memory.create(self.db)
                self.append(other, 1, 5)
                self.assertEqual(other, self.db.execute("SELECT thread FROM turns WHERE id=2").fetchone()[0])
            return [(0.6, 0.8)]

        self.embed.side_effect = delete_and_reuse
        self.assertEqual(0, semantic.run_pending(self.worker, self.settings))
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM vector_data").fetchone()[0])
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM vector_jobs").fetchone()[0])

    def test_edit_during_network_and_after_index_invalidates_vectors(self):
        self.queue(4)

        def edit(*args):
            with self.db:
                self.db.execute("UPDATE turns SET user = 'changed' WHERE seq=1")
            return [(0.6, 0.8)]

        self.embed.side_effect = edit
        self.assertEqual(0, semantic.run_pending(self.worker, self.settings))
        self.embed.side_effect = None
        self.embed.return_value = [(0.6, 0.8)]
        self.assertEqual(1, semantic.run_pending(self.worker, self.settings))
        self.assertIn("changed", self.embed.call_args.args[2][0])
        with self.db:
            self.db.execute("UPDATE turns SET assistant = 'revised' WHERE seq=1")
        self.assertEqual(1, self.status()["pending"])
        self.assertEqual([], semantic.search(self.db, self.key, "query", **self.settings))
        self.assertEqual(1, semantic.run_pending(self.worker, self.settings))

    def test_concurrent_enqueue_does_not_lose_work_or_hold_lock(self):
        self.queue(4)

        def send(*args):
            with self.db:
                self.append(self.key, 5, 5)
                semantic.enqueue(self.db, self.key, self.settings)
            return [(0.6, 0.8)]

        self.embed.side_effect = send
        self.assertEqual(1, semantic.run_pending(self.worker, self.settings))
        self.assertEqual(1, self.status()["pending"])
        self.embed.side_effect = None
        self.embed.return_value = [(0.6, 0.8)]
        self.assertEqual(1, semantic.run_pending(self.worker, self.settings))
        self.assertEqual(0, self.status()["pending"])
