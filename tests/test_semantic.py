import json
import unittest
from unittest.mock import patch

from flicker_chat import memory, semantic


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        semantic.install(self.db)
        self.key = memory.create(self.db)
        self.model = "local/embed-test"
        self.port = 8484
        self.http = self.enterContext(patch("flicker_chat.semantic.http.client.HTTPConnection"))
        self.request = self.http.return_value.request
        self.response = self.http.return_value.getresponse.return_value
        self.response.status = 200

    def add_turns(self, key, *users):
        return [self.db.execute("""
            INSERT INTO turns(thread, seq, user, assistant, mode)
            VALUES (?, ?, ?, 'Recorded.', 'offline')
        """, (key, seq, user)).lastrowid for seq, user in enumerate(users, 1)]

    def respond(self, *vectors):
        self.response.read.return_value = json.dumps({"data": [
            {"index": index, "embedding": vector} for index, vector in reversed(list(enumerate(vectors)))
        ]}).encode()

    def test_backfill_is_bounded_and_skips_existing_vectors(self):
        self.add_turns(self.key, "First " + "x" * 1800, *(f"Turn {n}" for n in range(2, 37)))
        self.respond(*([1, 0] for _ in range(32)))
        self.assertEqual(32, semantic.backfill(self.db, self.key, self.model, self.port, limit=99))
        self.http.assert_called_once_with("127.0.0.1", self.port, timeout=15)
        method, path, body, headers = self.request.call_args.args
        self.assertEqual(("POST", "/v1/embeddings"), (method, path))
        self.assertEqual({"Content-Type": "application/json"}, headers)
        inputs = json.loads(body)["input"]
        self.assertEqual(32, len(inputs))
        self.assertLess(len(inputs[0]), 1250)
        self.assertTrue(inputs[0].startswith("User: First "))
        self.assertTrue(inputs[31].startswith("User: Turn 32\n"))

        self.respond([1, 0])
        self.assertEqual(1, semantic.backfill(self.db, self.key, self.model, self.port))
        self.assertIn("Turn 33", json.loads(self.request.call_args.args[2])["input"][0])
        self.assertEqual(0, semantic.backfill(self.db, self.key, self.model, self.port))
        self.assertEqual(2, self.request.call_count)

    def test_search_scopes_before_ranking_and_filters_by_score(self):
        boat, wind, *_ = self.add_turns(self.key, "Name the vessel Seabird.", "Wind from the west.",
                                       "Three", "Four", "Five")
        other = memory.create(self.db)
        self.add_turns(other, "Keep this private", "Two", "Three", "Four")
        self.respond([1, 0], [0, 1])
        self.assertEqual(2, semantic.backfill(self.db, self.key, self.model, self.port))
        self.respond([1, 0])
        semantic.backfill(self.db, other, self.model, self.port)

        results = semantic.search(self.db, self.key, "Which boat is ours?", self.model, self.port)
        self.assertEqual([boat], [hit["turn_id"] for hit in results])
        self.assertEqual("Name the vessel Seabird.", results[0]["question"])
        self.assertEqual("Recorded.", results[0]["answer"])
        self.assertEqual([], results[0]["terms"])
        self.assertTrue(results[0]["semantic"])
        self.respond([0.6, 0.8])
        self.assertEqual([wind], [hit["turn_id"] for hit in
                                 semantic.search(self.db, self.key, "weather", self.model, self.port, limit=1)])

        memory.delete(self.db, self.key)
        self.request.reset_mock()
        self.assertEqual([], semantic.search(self.db, self.key, "boat", self.model, self.port))
        self.assertEqual([], semantic.search(self.db, other, "boat", self.model, self.port + 1))
        self.request.assert_not_called()
        self.assertEqual(1, self.db.execute("SELECT count(*) FROM vector_data").fetchone()[0])

    def test_unrounded_similarity_matches_offline_threshold(self):
        from case_studies.expansive_eval import select_hits
        self.add_turns(self.key, "Source", "Two", "Three", "Four")
        self.respond([1, 0])
        semantic.backfill(self.db, self.key, self.model, self.port)
        with patch('flicker_chat.semantic._dot', return_value=0.50049):
            raw = semantic.search(self.db, self.key, "question", self.model, self.port, threshold=-1)
            self.assertEqual(0.5, raw[0]['score'])
            self.assertEqual(0.50049, raw[0]['similarity_raw'])
            for cutoff in (0.50048, 0.50049, 0.50050):
                expected = semantic.search(self.db, self.key, "question", self.model, self.port, threshold=cutoff)
                self.assertEqual([h['turn_id'] for h in expected], [h['turn_id'] for h in select_hits(raw, cutoff)])

    def test_failures_are_redacted_and_records_are_transactional(self):
        self.add_turns(self.key, "First", "Second", "Third", "Fourth", "Fifth")
        self.db.commit()
        self.response.status = 302
        self.response.read.return_value = b"private redirect response"
        with self.assertRaisesRegex(RuntimeError, r"HTTP 302"):
            semantic.backfill(self.db, self.key, self.model, self.port)
        self.response.read.assert_not_called()
        self.http.assert_called_once()

        self.response.status = 200
        self.respond([1, 0], [1])
        with self.assertRaisesRegex(RuntimeError, r"Invalid response from the local embedding server\."):
            semantic.backfill(self.db, self.key, self.model, self.port)
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM vector_data").fetchone()[0])

        self.respond([1, 0], [0, 1])
        self.assertEqual(2, semantic.backfill(self.db, self.key, self.model, self.port))
        self.db.rollback()
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM vector_data").fetchone()[0])

    def test_profiles_are_isolated_even_when_dimensions_match(self):
        self.add_turns(self.key, "ordinary " * 100 + "lighthouse", "Two", "Three", "Four")
        self.respond([1, 0])
        for profile, query_prefix, doc_prefix in (
                ("plain", "", ""), ("minilm", "", ""),
                ("bge", "Represent this sentence for searching relevant passages: ", ""),
                ("e5", "query: ", "passage: "),
                ("embeddinggemma", "task: search result | query: ", "title: none | text: "),
                ("qwen3", "Instruct: Given a question about a conversation, retrieve relevant passages that answer the question\nQuery: ", "")):
            with self.subTest(profile=profile):
                options = dict(model=self.model, port=self.port, profile=profile, revision="r1")
                self.assertEqual([], semantic.search(self.db, self.key, "lighthouse", **options))
                self.assertEqual(1, semantic.backfill(self.db, self.key, **options))
                text, = json.loads(self.request.call_args.args[2])["input"]
                self.assertTrue(text.startswith(doc_prefix + "User: ordinary"))
                hit, = semantic.search(self.db, self.key, "lighthouse", **options)
                self.assertIn("lighthouse", hit["question"])
                self.assertEqual([query_prefix + "lighthouse"], json.loads(self.request.call_args.args[2])["input"])
                self.assertEqual(0, semantic.backfill(self.db, self.key, threshold=0.8, **options))
                self.respond([0.6, 0.8])
                self.assertEqual([], semantic.search(self.db, self.key, "question", threshold=0.8, **options))
                self.respond([1, 0])

    def test_legacy_rows_ignored_and_new_storage_integrity_checked(self):
        source, *_ = self.add_turns(self.key, "one", "two", "three", "four")
        self.db.execute("CREATE TABLE embeddings(turn_id, model, port, vector)")
        self.db.execute("INSERT INTO embeddings VALUES (?, ?, ?, zeroblob(16))",
                        (source, self.model, self.port))
        semantic.install(self.db)
        self.assertEqual([], semantic.search(self.db, self.key, "one", self.model, self.port))
        self.http.assert_not_called()
        self.respond([1, 0])
        self.assertEqual(1, semantic.backfill(self.db, self.key, self.model, self.port))
        self.assertEqual(bytes(16), self.db.execute("SELECT vector FROM embeddings").fetchone()[0])
        self.db.execute("UPDATE vector_data SET source_hash=zeroblob(32)")
        self.assertEqual([], semantic.search(self.db, self.key, "one", self.model, self.port))
        self.db.execute("UPDATE vector_data SET vector=zeroblob(16)")
        with self.assertRaisesRegex(RuntimeError, "length"):
            semantic.search(self.db, self.key, "one", self.model, self.port)

    def test_bad_settings_rejected_before_network(self):
        for kwargs in (dict(profile="invalid"), dict(revision=" "), dict(threshold=float("nan")),
                       dict(threshold=1.1), dict(threshold=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                semantic.search(self.db, self.key, "query", self.model, self.port, **kwargs)
        self.http.assert_not_called()
