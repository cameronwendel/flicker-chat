import json
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import evidence as receipts, ledger, memory, recall
from flicker_chat.budget import Budget
from flicker_chat.__main__ import Handler, initialize
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)

    def send(self, user, reply=""):
        trace = memory.build(self.db, self.key, user)
        memory.append(self.db, self.key, user, reply, trace, "model" if reply else "offline")
        return trace

    def _long_replacement(self):
        # A matches the query directly; B is a wholly reworded replacement with
        # none of the query terms, and its corrected value sits late in the text.
        self.send("The orchid ferry depot code is ALPHA-OLD. Please remember "
                  "the orchid ferry depot code for tomorrow's sailing at dawn.")
        a_id, a_seq = self.db.execute(
            "SELECT id, seq FROM turns WHERE thread=? ORDER BY seq DESC LIMIT 1",
            (self.key,)).fetchone()
        replacement = ("A long harbour note about shutters, sailcloth, timetables, "
                       "paint, ropes, crates, lanterns and morning boats. " * 14
                       + "It is now ZEBRA-NEW-42.")
        self.assertGreater(replacement.find("ZEBRA-NEW-42"), 1000)
        for term in ("orchid", "ferry", "depot", "code"):
            self.assertNotIn(term, replacement.casefold())
        self.send(replacement)
        b_id, b_seq = self.db.execute(
            "SELECT id, seq FROM turns WHERE thread=? ORDER BY seq DESC LIMIT 1",
            (self.key,)).fetchone()
        self.db.commit()
        ledger.supersede(self.db, self.key, a_id, b_id)
        self.db.commit()
        for i in range(5):
            self.send(f"unrelated filler {i} about tides and timetables")
        self.db.commit()
        return a_id, a_seq, b_id, b_seq, replacement

    def test_long_replacement_packs_corrected_value_within_budget(self):
        a_id, a_seq, b_id, b_seq, replacement = self._long_replacement()
        budget = Budget(context=32768)
        self.assertEqual(3276, budget.limit)
        trace = memory.build(self.db, self.key,
                             "What is the orchid ferry depot code?", budget=budget)
        messages = str(trace["messages"])
        self.assertIn("ZEBRA-NEW-42", messages)
        self.assertNotIn("ALPHA-OLD", messages)
        hit = next(h for h in trace["active"] if h.get("replaces") == a_seq)
        self.assertEqual(b_id, hit["turn_id"])
        self.assertEqual(b_seq, hit["seq"])
        row_b = memory.source(self.db, self.key, b_id)
        self.assertEqual(receipts.turn_hash(row_b["user"], row_b["assistant"]),
                         hit["source_hash"])
        self.assertEqual(replacement, hit["question"])
        self.assertEqual(0, hit["question_start"])
        self.assertEqual(len(replacement), hit["question_end"])
        self.assertEqual(0, hit["answer_start"])
        self.assertEqual(0, hit["answer_end"])
        self.assertFalse(hit["clipped"])
        ref = next(r for r in trace["evidence"] if r["seq"] == b_seq
                   and r["reason"] == "Replacement" and r["role"] == "user")
        self.assertEqual((0, len(replacement)), (ref["start"], ref["end"]))
        self.assertFalse(ref["clipped"])
        value_at = replacement.find("ZEBRA-NEW-42")
        self.assertLessEqual(ref["start"], value_at)
        self.assertLess(value_at, ref["end"])
        self.assertLessEqual(trace["used"], trace["budget"])
        self.assertEqual(budget.limit, trace["budget"])

    def test_long_replacement_falls_back_to_bounded_span_when_full_does_not_fit(self):
        a_id, a_seq, b_id, b_seq, replacement = self._long_replacement()
        budget = Budget(context=2048)
        self.assertEqual(512, budget.limit)
        trace = memory.build(self.db, self.key,
                             "What is the orchid ferry depot code?", budget=budget)
        self.assertLessEqual(trace["used"], trace["budget"])
        self.assertEqual(budget.limit, trace["budget"])
        hit = next(h for h in trace["active"] if h.get("replaces") == a_seq)
        self.assertEqual(b_id, hit["turn_id"])
        self.assertEqual(b_seq, hit["seq"])
        self.assertTrue(hit["clipped"])
        row_b = memory.source(self.db, self.key, b_id)
        self.assertEqual(receipts.turn_hash(row_b["user"], row_b["assistant"]),
                         hit["source_hash"])
        start, end = hit["question_start"], hit["question_end"]
        self.assertLessEqual(end - start, 240)
        self.assertLess(end - start, len(replacement))
        # The emitted span is the deterministic bounded excerpt of B, with
        # ellipsis markers only where the slice omits B's head/tail.
        expected = (("…" if start else "") + row_b["user"][start:end]
                    + ("…" if end < len(row_b["user"]) else ""))
        self.assertEqual(expected, hit["question"])
        self.assertIn(expected, str(trace["messages"]))
        ref = next(r for r in trace["evidence"] if r["seq"] == b_seq
                   and r["reason"] == "Replacement" and r["role"] == "user")
        self.assertEqual((start, end), (ref["start"], ref["end"]))
        self.assertTrue(ref["clipped"])
        self.assertEqual(row_b["user"][start:end], row_b["user"][ref["start"]:ref["end"]])

    def test_eviction_and_pair(self):
        self.send("Call the canoe Silverleaf.")
        self.send("Who runs the ferry?", "Dara.")
        self.send("Three")
        self.assertIsNone(recall.pair(self.db, self.key, 1))
        fourth = self.send("Four")
        self.assertEqual([1, .707, .5], [h["retention"] for h in fourth["hot"]])
        pair = recall.pair(self.db, self.key, 1)
        self.assertEqual(pair["answer"], "Call the canoe Silverleaf.")
        self.assertEqual(pair["speaker"], "user")
        fifth = self.send("Recall the canoe")
        self.assertEqual([1], [h["seq"] for h in fifth["active"]])
        self.assertEqual("Dara.", recall.pair(self.db, self.key, 2)["answer"])
        self.assertNotIn("Silverleaf", fifth["messages"][0]["content"])
        self.assertIn("Silverleaf", fifth["messages"][-1]["content"])
        self.assertNotIn("Silverleaf", str(self.send("Unrelated")["messages"]))

    def test_semantic_near_identifier_cannot_override_exact_source_or_correction(self):
        for text in ("Shipment GS-842 goes to Detroit.", "Shipment GS-843 goes to Denver.",
                     "Send it to Miami instead.", "One", "Two", "Three"):
            self.send(text)
        ledger.supersede(self.db, self.key, 1, 3)
        vectors = [dict(recall.excerpt_card(memory.source(self.db, self.key, i), [], score),
                        semantic=True) for i, score in ((2, .99), (1, .94))]
        trace = memory.build(self.db, self.key, "Where is GS-842 going?", vector_hits=vectors)
        self.assertEqual([3], [row["seq"] for row in trace["active"]])
        self.assertIn("Miami", str(trace["messages"]))
        self.assertNotIn("Detroit", str(trace["messages"]))
        self.assertNotIn("Denver", str(trace["messages"]))
        absent = memory.build(self.db, self.key, "Where is GS-844 going?", vector_hits=vectors)
        self.assertEqual([], absent["active"])

    def test_semantic_match_can_stand_alone_without_shared_vocabulary(self):
        for text in ("The bus leaves at noon.", "One", "Two", "Three"):
            self.send(text)
        hit = dict(recall.excerpt_card(memory.source(self.db, self.key, 1), [], .89), semantic=True)
        trace = memory.build(self.db, self.key, "¿Cuándo sale el autobús?", vector_hits=[hit])
        self.assertEqual([1], [row["seq"] for row in trace["active"]])
        self.assertNotIn("similarity", hit)

    def test_repeated_topic_without_support_stays_out_of_request(self):
        for i in range(12):
            self.send(f"Harbor permit note {i}")
        for text in ("One", "Two", "Three"):
            self.send(text)
        trace = memory.build(self.db, self.key, "Who is the Harbor inspector?")
        self.assertEqual([], trace["active"])
        self.assertTrue(trace["related"])
        self.assertNotIn("permit", str(trace["messages"]))

    def test_trace_partition_and_prompt_exclusions(self):
        key = memory.seed(self.db)
        t = json.loads(memory.thread(self.db, key)["trace"])
        self.assertEqual([3], [h["seq"] for h in t["active"]])
        self.assertIn(5, [h["seq"] for h in t["related"]])
        self.assertIn("two low blasts", str(t["messages"]))
        self.assertNotIn("east pier", str(t["messages"]))
        self.assertNotIn("blue case", str(t["messages"]))
        ids = [h["seq"] for name in ("hot", "active", "related") for h in t[name]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(t["seq"] - 1, t["passive"] + len(ids))
        self.assertEqual(t["used"], t["base"] + t["hot_size"] + t["active_size"])

    def test_bounded_even_with_escaping_and_unicode(self):
        for i in range(12):
            self.send('Skylark ' + '🌒' * 735, 'Skylark ' + '\n"\\' * 600)
        user = 'Skylark ' + '\x01' * 500
        t = self.send(user)
        self.assertLessEqual(t["used"], memory.BUDGET)
        self.assertEqual(t["used"], len(memory.encode(t["messages"])))
        self.assertTrue(t["messages"][-1]["content"].endswith(user))
        self.assertTrue(all(h["clipped"] for h in t["hot"]))
        self.assertTrue(t["active"])
        self.assertTrue(t["skipped"])
        for text in [" ", "💡" * 800]:
            with self.assertRaises(ValueError):
                self.send(text)

    def test_delete_clears_sources_pairs_and_index(self):
        key = memory.seed(self.db)
        source_id = memory.history(self.db, key)[0]["id"]
        with self.assertRaises(LookupError):
            memory.source(self.db, self.key, source_id)
        self.assertIsNone(recall.pair(self.db, self.key, source_id))
        memory.delete(self.db, key)
        self.assertFalse(memory.history(self.db, key))
        self.assertEqual(([], []), recall.search(self.db, key, "lighthouse"))
        self.assertIsNone(recall.pair(self.db, key, source_id))
        self.assertTrue(memory.thread(self.db, self.key))

    def test_restart_and_no_sample_resurrection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.sqlite3"
            initialize(path)
            with closing(memory.connect(path)) as db, db:
                sample = db.execute("SELECT id FROM threads WHERE sample=1").fetchone()[0]
                key = memory.create(db)
                memory.append(db, key, "Hi", "", memory.build(db, key, "Hi"), "offline")
                memory.delete(db, sample)
            initialize(path)
            with closing(memory.connect(path)) as db:
                self.assertEqual("Hi", memory.history(db, key)[0]["user"])
                self.assertEqual(1, db.execute("SELECT count(*) FROM threads").fetchone()[0])

    def test_model_request_and_failure_rollback(self):
        handler = object.__new__(Handler)
        handler.path = "/api/send"
        config = Connection("local", "fixture")
        handler.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(config),
                                         embedding=EmbeddingConnection())
        params = dict(thread=self.key, session="a"*32, revision=config.revision,
                      embedding_revision=handler.server.embedding.revision)
        self.db.commit()
        with patch("http.client.HTTPConnection") as http:
            response = http.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"choices":[{"message":{"content":"Reply"}}]}'
            state = handler.dispatch(self.db, dict(params, text="Question"))
            method, path, body, _ = http.return_value.request.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            request = json.loads(body)
            self.assertEqual(request["messages"], state["trace"]["messages"])
            self.assertEqual(set(request), {"messages", "model", "max_tokens", "stream"})
            self.assertEqual(state["turns"][0]["assistant"], "Reply")
            response.status = 503
            with self.assertRaises(RuntimeError):
                handler.dispatch(self.db, dict(params, text="Don't save"))
            self.assertEqual(len(memory.history(self.db, self.key)), 1)
