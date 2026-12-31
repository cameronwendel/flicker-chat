"""Exercise the request handler, SQLite and packing with simulated model servers."""

import hashlib
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import knowledge, memory, semantic
from flicker_chat.__main__ import Handler
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.thread = memory.create(self.db)
        self.db.commit()
        self.handler = object.__new__(Handler)
        self.handler.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(Connection()),
                                              embedding=EmbeddingConnection())
        self.local = self.enterContext(patch("http.client.HTTPConnection"))
        self.hosted = self.enterContext(patch("http.client.HTTPSConnection"))
        for transport in (self.local, self.hosted):
            response = transport.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = memory.encode({
                "choices": [{"message": {"content": "Reply"}}], "usage": {"prompt_tokens": 33}
            })

    def call(self, action, session="a" * 32, **params):
        self.handler.path = "/api/" + action
        params.setdefault("revision", self.handler.server.sessions.get(session).revision)
        params.setdefault("embedding_revision", self.handler.server.embedding.revision)
        return self.handler.dispatch(self.db, dict(thread=self.thread, session=session, **params))

    def configure(self, provider, **params):
        options = dict(provider=provider, model="fixture", port=1234, context=65536,
                       max_output=768, target=8192)
        options.update(params)
        return self.call("settings", **options)

    def test_independent_destinations_credentials_and_budgets(self):
        other = "b" * 32
        hosted_key, local_key = "mock-hosted-credential", "mock-local-credential"
        hosted = self.configure("openai", api_key=hosted_key)
        self.assertEqual("offline", self.call("state", session=other)["connection"]["provider"])
        local = self.configure("local", api_key=local_key, port=7777, session=other, target=2048)
        self.assertEqual(hosted, self.call("state")["connection"])
        hosted_state = self.call("send", text="notes " * 1700)
        self.assertEqual(("api.openai.com",), self.hosted.call_args.args)
        self.local.assert_not_called()
        local_state = self.call("send", session=other, text="Review")
        self.assertEqual(("127.0.0.1", 7777), self.local.call_args.args)
        self.assertEqual(1, self.hosted.call_count)
        for transport, saved, public, key, field in (
                (self.hosted, hosted_state, hosted, hosted_key, "max_completion_tokens"),
                (self.local, local_state, local, local_key, "max_tokens")):
            _, _, raw, headers = transport.return_value.request.call_args.args
            body = json.loads(raw)
            self.assertEqual("Bearer " + key, headers["Authorization"])
            self.assertEqual(public["max_output"], body[field])
            self.assertEqual(public["limit"], saved["trace"]["budget"])
            self.assertEqual(public["provider"], saved["trace"]["provider"])
            self.assertEqual(body["messages"], saved["trace"]["messages"])
            self.assertEqual(33, saved["trace"]["input_tokens"])
            self.assertNotIn(key, json.dumps([hosted_state, local_state, body]))
            self.assertIsNone(memory.thread(self.db, self.thread)["trace"])
            self.assertNotIn(key.encode(), self.db.serialize())

    def test_key_reuse_requires_same_destination(self):
        self.configure("openai", api_key="mock-key-hosted")
        self.assertTrue(self.configure("openai", reuse=True, model="second")["has_key"])
        for provider in ("google", "local"):
            with self.assertRaises(ValueError):
                self.configure(provider, reuse=True)
        with self.assertRaises(ValueError):
            self.call("models", provider="local", port=1234, reuse=True)
        self.configure("local", api_key="mock-key-local")
        with self.assertRaises(ValueError):
            self.configure("local", port=8080, reuse=True)
        with self.assertRaises(ValueError):
            self.call("models", provider="local", port=8080, reuse=True)
        self.local.assert_not_called()
        self.hosted.assert_not_called()

    def test_stale_revision_and_key_in_message_rejected_before_dispatch(self):
        old = self.call("state")["connection"]["revision"]
        self.configure("openai", api_key="mock-private-key")
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.call("send", text="stale", revision=old)
        with self.assertRaisesRegex(ValueError, "settings changed"):
            self.configure("local", revision=old)
        with self.assertRaises(ValueError):
            self.call("send", text="Please remember mock-private-key")
        self.hosted.assert_not_called()
        self.local.assert_not_called()
        self.assertEqual([], memory.history(self.db, self.thread))

    def test_credential_echo_in_reply_rolls_back_exchange_and_trace(self):
        key = "mock-hosted-secret"
        self.configure("openai", api_key=key)
        response = self.hosted.return_value.getresponse.return_value
        response.read.return_value = memory.encode({"choices": [{"message": {"content": key}}]})
        with self.assertRaises(RuntimeError) as error:
            self.call("send", text="Request")
        self.assertNotIn(key, str(error.exception))
        self.assertIsNone(memory.thread(self.db, self.thread)["trace"])
        self.assertEqual([], memory.history(self.db, self.thread))
        self.assertNotIn(key.encode(), self.db.serialize())

    def test_correction_in_recent_history_and_archived_lookup_then_undo(self):
        old = self.call("send", text="Board the ferry at Alder Bay.")["turns"][-1]["id"]
        new = self.call("send", text="Use the East Pier instead.")["turns"][-1]["id"]
        self.assertEqual({old: new}, self.call("correct", older=old, newer=new)["links"])
        trace = self.call("send", text="Departure?")["trace"]
        self.assertEqual([new], [hit["turn_id"] for hit in trace["hot"]])
        self.assertNotIn("Alder Bay", str(trace["messages"]))
        self.call("send", text="Lunch")
        trace = self.call("send", text="Ferry?")["trace"]
        self.assertEqual([], trace["active"])
        self.assertEqual(1, str(trace["messages"]).count("East Pier"))
        self.assertNotIn("Alder Bay", str(trace["messages"]))
        trace = self.call("send", text="Ferry?")["trace"]
        self.assertEqual([new], [hit["turn_id"] for hit in trace["active"]])
        self.assertEqual(1, trace["active"][0]["replaces"])
        self.assertNotIn("Alder Bay", str(trace["messages"]))
        self.assertIn("East Pier", str(trace["messages"]))
        self.assertEqual({}, self.call("correct", older=old, newer=None)["links"])
        trace = self.call("send", text="Ferry?")["trace"]
        self.assertIn("Alder Bay", str(trace["messages"]))
        self.assertNotIn("East Pier", str(trace["messages"]))

    def test_archive_search_and_original_survive_later_turns(self):
        self.call("send", text="Unique archive beacon at the east pier")
        self.call("send", text="Later turn")
        result = self.call("search", query="beacon", scope="thread")
        self.assertEqual(1, result["results"][0]["seq"])
        self.assertIsNotNone(result["results"][0]["started_ms"])
        context = self.call("around", seq=1)
        self.assertEqual("Unique archive beacon at the east pier", context["turns"][0]["user"])

    def prepare_embeddings(self):
        for text in ("Ferry leaves Lighthouse Harbor.", "Lighthouse keeper is Mara.",
                     "Harbor cafe opens early.", "First", "Second", "Third"):
            self.call("send", text=text)
        self.handler.server.embedding = EmbeddingConnection(dict(model="fixture", port=7777))

    def test_fusion_deduplicates_and_promotes_a_related_hit(self):
        self.prepare_embeddings()
        response = self.local.return_value.getresponse.return_value
        response.read.side_effect = [
            memory.encode(dict(data=[dict(index=i, embedding=v) for i, v in enumerate(batch)]))
            for batch in ([[4, 3], [1, 0], [0, 1]], [[1, 0]])
        ]
        semantic.backfill(self.db, self.thread, **self.handler.server.embedding.settings)
        self.db.commit()
        trace = self.call("send", text="Ferry?")["trace"]
        self.assertIsNone(trace["embedding_warning"])
        query, = self.db.execute("SELECT * FROM chat_attempts WHERE status='query_embedding_received'")
        self.assertEqual(hashlib.sha256(self.local.return_value.request.call_args.args[2]).hexdigest(),
                         query["request_sha256"])
        self.assertEqual(self.thread, query["thread"])
        self.assertEqual(7, self.db.execute("SELECT seq FROM turns WHERE id=?", (query["turn_id"],)).fetchone()[0])
        self.assertNotIn("Ferry?", repr(dict(query)))
        self.assertEqual([1, 2], [hit["seq"] for hit in trace["active"]])
        self.assertEqual(.8, trace["active"][0]["similarity"])
        self.assertTrue(trace["active"][1]["semantic"])
        self.assertEqual([3], [hit["seq"] for hit in trace["related"]])
        self.assertNotIn("cafe", str(trace["messages"]))
        self.assertEqual(0, trace["passive"])

    def test_embedding_failure_keeps_lexical_results(self):
        self.prepare_embeddings()
        response = self.local.return_value.getresponse.return_value
        response.read.return_value = memory.encode(dict(data=[dict(index=i, embedding=[1, 0]) for i in range(3)]))
        semantic.backfill(self.db, self.thread, **self.handler.server.embedding.settings)
        self.db.commit()
        response.status = 503
        trace = self.call("send", text="Ferry?")["trace"]
        self.assertIn("503", trace["embedding_warning"])
        query, = self.db.execute("SELECT * FROM chat_attempts WHERE status='query_embedding_uncertain'")
        self.assertEqual(64, len(query["request_sha256"]))
        self.assertIsNone(self.db.execute("SELECT request_sha256 FROM chat_attempts WHERE status='committed' AND turn_id=?",
                                          (query["turn_id"],)).fetchone()[0])
        self.assertEqual([1], [hit["seq"] for hit in trace["active"]])
        self.assertIn("Lighthouse Harbor", str(trace["messages"]))
        self.assertEqual(7, len(memory.history(self.db, self.thread)))

    def test_cross_chat_is_server_opt_in_and_never_runs_on_hosted_sends(self):
        self.call("send", text="The orchard workshop deadline is May 23.")
        origin = self.thread
        self.thread = memory.create(self.db)
        self.db.commit()
        query = "When is the orchard workshop deadline?"
        baseline = self.call("send", text=query, cross_chat=True)
        self.assertNotIn("May 23", str(baseline["trace"]))
        self.handler.server.cross_chat = True
        self.configure("openai", api_key="mock-hosted-credential")
        hosted = self.call("send", text=query)
        self.assertNotIn("May 23", str(hosted["trace"]))
        self.configure("local")
        local = self.call("send", text=query)
        self.assertIn("May 23", str(local["trace"]["messages"]))
        ref, = [r for r in local["turns"][-1]["evidence"] if r["tier"] == "cross"]
        self.assertEqual((origin, 1), (ref["thread"], ref["seq"]))
        self.assertEqual(0, local["trace"]["passive"])

    def test_cross_chat_indexes_short_threads_and_queries_once_on_first_send(self):
        self.call("send", text="The orchard workshop deadline is May 23.")
        settings = dict(model="fixture", port=7777, threshold=0.7)
        self.handler.server.embedding = EmbeddingConnection(settings)
        self.handler.server.cross_chat = True
        with self.db:
            sample = memory.create(self.db, sample=True)
            memory.append(self.db, sample, "Excluded", "", {"seq": 1}, "sample")
        self.call("send", text="Recorded.")
        self.assertEqual([(self.thread, 2)], [tuple(r) for r in self.db.execute(
            "SELECT thread, through_seq FROM vector_jobs WHERE space=?", (semantic.archive_space(settings),))])
        with patch.object(semantic, "_embed", return_value=[(1., 0.), (0., 1.)]) as embed:
            self.assertEqual(0, semantic.run_pending(self.db, settings))
            self.assertEqual(2, semantic.run_pending(self.db, settings, cross_chat=True))
            self.assertNotIn("Assistant:", str(embed.call_args))
        self.thread = None
        with patch.object(semantic, "_embed", return_value=[(1., 0.)]) as embed:
            result = self.call("send", text="When is the orchard workshop deadline?")
        embed.assert_called_once()
        self.assertIn("May 23", str(result["trace"]["messages"]))
        self.assertEqual(0, result["trace"]["passive"])

    def test_local_pilot_discovers_a_source_without_saved_links(self):
        for text in ("The school orchestra performs at Silver Hall.",
                     "Silver Hall admission requires a pass.",
                     "Silver Lake admission is free.", "One", "Two", "Three"):
            self.call("send", text=text)
        settings = dict(model="fixture", port=7777, threshold=0.7)
        self.handler.server.embedding = EmbeddingConnection(settings)
        self.handler.server.association_pilot = True
        self.configure("local")
        # The second and third turns are close to turn 1 but below the
        # query threshold. Only the second shares the venue and requested detail.
        with patch.object(semantic, "_embed", side_effect=[
                [(0.8, 0.6), (0.6, 0.8), (0.6, 0.8)], [(1, 0)]]) as embed:
            with self.db:
                semantic.backfill(self.db, self.thread, **settings)
            trace = self.call("send", text="What is required for school orchestra admission?")["trace"]
        self.assertEqual(embed.call_count, 2)
        note, = [h for h in trace["active"] if h.get("association")]
        self.assertEqual(note["association"]["entity"], "Silver Hall")
        self.assertEqual(note["association"]["details"], ["admission"])
        self.assertEqual(note["association"]["anchor_turn"], 1)
        self.assertEqual([2], [ref["seq"] for ref in trace["evidence"]
                               if ref["reason"].startswith("Similar to turn")])
        body = json.loads(self.local.return_value.request.call_args.args[2])
        self.assertIn("requires a pass", str(body["messages"]))
        self.assertNotIn("is free", str(body["messages"]))

    def test_source_links_are_opt_in_and_stay_on_the_local_path(self):
        decision = "Lantern rehearsal starts at dawn."
        constraint = "The service gate unlocks at 09:00."
        for text in (decision, constraint, "First", "Second", "Third"):
            self.call("send", text=text)
        with self.db:
            start = knowledge.add(self.db, self.thread, 1, "decision", decision)
            gate = knowledge.add(self.db, self.thread, 2, "constraint", constraint)
            knowledge.link(self.db, self.thread, gate, start, "supports")

        question = "When is Lantern rehearsal?"
        self.configure("local")
        baseline = self.call("send", text=question)["trace"]
        self.assertNotIn(constraint, str(baseline["messages"]))

        self.handler.server.association_pilot = True
        local = self.call("send", text=question)["trace"]
        self.assertIn(constraint, str(local["messages"]))
        body = json.loads(self.local.return_value.request.call_args.args[2])
        self.assertEqual(local["messages"], body["messages"])
        self.assertTrue(any(ref["seq"] == 2 and ref["role"] == "user" for ref in local["evidence"]))

        self.configure("openai", api_key="mock-hosted-credential")
        hosted = self.call("send", text=question)["trace"]
        self.assertNotIn(constraint, str(hosted["messages"]))
        body = json.loads(self.hosted.return_value.request.call_args.args[2])
        self.assertEqual(hosted["messages"], body["messages"])

    def test_rejected_input_does_not_reach_embedding_server(self):
        self.prepare_embeddings()
        for text in (" ", "x" * 5000):
            with self.assertRaises(ValueError):
                self.call("send", text=text)
        self.local.assert_not_called()
        self.assertEqual(6, len(memory.history(self.db, self.thread)))
