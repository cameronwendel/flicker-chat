"""Synthetic local attempt receipts and privacy boundaries."""
import threading
import time
import unittest
from unittest.mock import patch

from flicker_chat import chat_trace, memory, providers, send
from flicker_chat.settings import Connection, EmbeddingConnection


class ChatTraceTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        chat_trace.install(self.db)
        self.db.commit()
        self.writer = threading.Lock()
        self.config = Connection("local", "mock")
        self.embedding = EmbeddingConnection()
        self.data = dict(text="PRIVATE synthetic message", revision=self.config.revision,
                         embedding_revision=self.embedding.revision)

    def run_send(self, key=None):
        return send.perform(self.db, self.writer, lambda: (self.config, self.embedding), key, self.data)

    def recent(self):
        return chat_trace.recent(self.db)

    def test_success_is_bound_to_committed_answer_and_deleted(self):
        def reply(*args, **kwargs):
            providers.chat_metadata(dispatched=True, request_sha256="a" * 64,
                                    input_tokens=11, output_tokens=7, finish_reason="stop")
            return "PRIVATE reply", 11
        with patch("flicker_chat.providers.generate", side_effect=reply):
            key, _, _ = self.run_send()
        item = self.recent()[0]
        self.assertEqual("committed", item["status"])
        self.assertEqual((key, 11, 7), (item["thread"], item["input_tokens"], item["output_tokens"]))
        self.assertEqual(self.db.execute("SELECT id FROM turns").fetchone()[0], item["turn_id"])
        self.assertNotIn("PRIVATE", repr(item))
        self.db.commit()
        with self.db:
            memory.delete(self.db, key)
        self.assertEqual([], self.recent())

    def test_failure_after_dispatch_creates_no_phantom_turn(self):
        def fail(*args, **kwargs):
            providers.chat_metadata(dispatched=True, request_sha256="b" * 64)
            raise RuntimeError("PRIVATE error")
        with patch("flicker_chat.providers.generate", side_effect=fail):
            with self.assertRaises(RuntimeError):
                self.run_send()
        item = self.recent()[0]
        self.assertEqual("dispatch_uncertain", item["status"])
        self.assertIsNone(item["thread"])
        self.assertNotIn("PRIVATE", repr(item))
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM turns").fetchone()[0])
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM threads").fetchone()[0])

    def test_conflict_after_response_is_recorded(self):
        with self.db:
            key = memory.create(self.db)
        def reply(*args, **kwargs):
            self.config = Connection("local", "changed")
            return "answer", 2
        with patch("flicker_chat.providers.generate", side_effect=reply):
            with self.assertRaises(ValueError):
                self.run_send(key)
        self.assertEqual("response_not_committed", self.recent()[0]["status"])
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM turns").fetchone()[0])

    def test_real_adapter_extracts_reported_usage_without_changing_contract(self):
        payload = {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 12, "completion_tokens": 5,
                             "prompt_tokens_details": {"cached_tokens": 3}}}
        observed = {}
        with patch("flicker_chat.providers._request", return_value=payload):
            with providers.chat_observer(observed.update):
                result = providers.generate("local", "mock", [{"role": "user", "content": "hello"}])
        self.assertEqual(("answer", 12), result)
        self.assertEqual((12, 5, 3, "stop"), tuple(observed[k] for k in
                         ("input_tokens", "output_tokens", "cached_input_tokens", "finish_reason")))

    def test_pending_expiry_cap_and_clear(self):
        now = time.time_ns() // 1000000
        with self.db:
            self.db.execute("INSERT INTO chat_attempts(id,started_ms,status) VALUES('old',?,'pending')",
                            (now - chat_trace.MAX_AGE_MS - 1,))
            for i in range(chat_trace.MAX_ATTEMPTS + 2):
                chat_trace.start(self.db, None, "local", "mock", now + i)
        rows = self.recent()
        self.assertEqual(chat_trace.MAX_ATTEMPTS, len(rows))
        self.assertEqual("pending_or_interrupted", rows[0]["status"])
        self.assertNotIn("old", [r["id"] for r in rows])
        chat_trace.clear(self.db)
        self.assertEqual([], self.recent())
