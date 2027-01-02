"""Verify the frozen offline study without network, user data or model calls."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from case_studies.hermes_diverse_v2 import benchmark, evaluator


class FrozenCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.digest = evaluator.read_corpus(benchmark.HERE / "corpus.jsonl")

    def test_structure_and_review_scope(self):
        errors, counts = evaluator.check_corpus(self.rows)
        self.assertEqual(errors, [])
        review = evaluator.review_status(self.digest)
        self.assertFalse(review["human_reviewed"])
        self.assertEqual(evaluator.completeness(counts, review), [])
        self.assertEqual(counts["probes"], counts["surface_yes"] + counts["surface_no"])
        self.assertGreaterEqual(counts["holdout_threads"], 6)
        self.assertGreater(max(len(m["text"]) for t in self.rows for m in t["messages"]), 1000)

    def test_unreviewed_input_never_passes(self):
        self.assertIsNone(evaluator.review_status("0" * 64))
        review = evaluator.review_status(self.digest)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.json"
            group = review["groups"]["holdout"]
            group["reviewer"] = group["author"]
            path.write_text(json.dumps(review), encoding="utf-8")
            self.assertIsNone(evaluator.review_status(self.digest, path))
            path.write_text('{"id":"a","id":"b"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                evaluator.read_corpus(path)

    def test_incomplete_probe_set_fails(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["probes"] = [p for p in rows[0]["probes"] if p["kind"] != "absent"]
        del rows[0]["probes"][0]["surface_reason"]
        errors, counts = evaluator.check_corpus(rows)
        self.assertEqual(errors, [])
        missing = evaluator.completeness(counts, evaluator.review_status(self.digest))
        self.assertEqual(len(missing), 2)

    def test_import_preserves_dialogue_and_source_time(self):
        for provider in benchmark.PROVIDERS:
            self.assertEqual(benchmark.verify_import(self.rows[0], provider), len(self.rows[0]["messages"]))

    def test_paired_comparison_rejects_drift_and_exposes_tradeoffs(self):
        old = dict(corpus_sha256="a", harness_sha256="b", split="dev", python="3", sqlite="s",
                   imports={}, summary={"s": {"budget": 512}}, observations={"s": {
                       str(i): dict(prompt_sha256=str(i), used=45, latest_intact=True, last_two_intact=False,
                                    span_status=status, observed_acceptable_set_supplied=i == 0)
                       for i, status in enumerate(("all_supplied", "missing_or_clipped"))}})
        new = copy.deepcopy(old)
        data = new["observations"]["s"]
        data["0"], data["1"] = data["1"], data["0"]
        delta = benchmark.compare(old, new)["s"]
        self.assertEqual((delta["gains"], delta["losses"]), (["1"], ["0"]))
        new["split"] = "holdout"
        with self.assertRaises(ValueError):
            benchmark.compare(old, new)


if __name__ == "__main__":
    unittest.main()
