"""Small offline checks of chronology, evidence, pricing and denominator choices."""
from contextlib import closing
import unittest
from unittest.mock import patch

from case_studies import context_benchmark as bench, independent_corpus
from flicker_chat import memory, semantic
from flicker_chat.budget import Budget


def replay(thread, probes=(), budget=Budget(32768)):
    with closing(memory.connect(":memory:")) as db:
        memory.install(db)
        result = bench.replay(db, thread, probes, budget)
        assert db.execute("SELECT count(*) FROM turns").fetchone()[0] == len(thread["turns"])
        return result


class ContextBenchmarkTests(unittest.TestCase):
    def test_no_future_leakage_or_probe_writes(self):
        data = independent_corpus.generate()
        thread = data["threads"][-1]  # first exchange is replaced by second
        questions = [q for q in data["questions"] if q["thread"] == thread["name"]]
        with patch.object(semantic, "_embed", side_effect=AssertionError):
            sends, probes, work = replay(thread, questions * 2)
        self.assertEqual(len(probes), 2)
        self.assertEqual(probes[0], probes[1])
        self.assertTrue(probes[0]["hits"]["lexical"])
        self.assertFalse(probes[0]["hits"]["hot"])
        self.assertEqual(set(sends[0]["inputs"].values()), {sends[0]["base"]})
        self.assertEqual(set(sends[0]["cached"].values()), {0})
        self.assertEqual(sends[1]["inputs"]["raw"], sends[1]["inputs"]["corrected"])
        self.assertGreater(sends[2]["inputs"]["raw"], sends[2]["inputs"]["corrected"])
        self.assertEqual(sends[2]["inputs"]["suffix"], sends[2]["inputs"]["corrected"])
        self.assertEqual((work["index_texts"], work["query_texts"]), (2, 1))
        index = [f"User: {t['user']}\nAssistant: {t['assistant']}" for t in thread["turns"][:2]]
        self.assertEqual(work["index_tokens"], sum(Budget(32768).count(t.encode()) for t in index))

    def test_suffix_uses_whole_pairs_at_exact_boundary(self):
        prior = {i: [memory.message("user", str(i)), memory.message("assistant", "a" * 600)]
                 for i in range(1, 5)}
        budget = Budget(32768)
        expected = bench.baselines(prior, {1, 2}, "q", budget)["corrected"][0]
        target = bench.size(expected, budget)
        for limit, kept in ((target, [3, 4]), (target - 1, [4])):
            arms = bench.baselines(prior, {2}, "q", Budget(32768, target=limit))
            self.assertEqual(arms["suffix"][1], kept)
            self.assertEqual(arms["corrected"][1], [1, 3, 4])

    def test_slice_must_contain_labeled_answer(self):
        source = {"user": "red, then blue"}
        trace = {"evidence": [dict(seq=4, role="user", start=0, end=3)]}
        self.assertFalse(bench.supplied(trace, 4, source, "blue"))
        self.assertFalse(bench.supplied(trace, 3, source, "red"))
        self.assertTrue(bench.supplied(trace, 4, source, "red"))
        self.assertTrue(bench.supplied(trace, 4, source, None))

    def test_window_failure_is_counted_for_all_paired_denominators(self):
        budget = Budget(2048, max_output=256)
        thread = dict(turns=[dict(label=str(i), user="note " + "b" * 300, assistant="f" * 450)
                             for i in range(10)])
        probe = dict(query="What note?", kind="answerable", expected_label="0", expected_answer="note")
        sends, probes, optional = replay(thread, [probe], budget)
        report = bench.summarize(sends, probes, optional, budget, bench.Rates(embedding=1))
        self.assertEqual(report["sends"], 10)
        n = report["paired_sends"]
        self.assertGreater(n, 0)
        self.assertLess(n, 10)
        self.assertEqual(report["inputs"]["raw"]["over_window_less_reserve"], 10 - n)
        self.assertEqual(report["probes"]["positive"], 1)
        self.assertEqual(report["probes"]["paired_positive"], 0)
        self.assertEqual(report["probes"]["arms"]["raw"]["exact_span_hits"], 1)
        self.assertEqual(report["probes"]["arms"]["raw"]["paired_hits"], 0)
        for arm in ("suffix", "lexical", "hot"):
            self.assertLessEqual(report["inputs"][arm]["peak"], budget.limit)
            self.assertEqual(report["inputs"][arm]["paired_input"],
                             sum(s["inputs"][arm] for s in sends[:n]))
        self.assertAlmostEqual(report["optional_plain_embedding"]["incremental_usd"],
                               (optional["index_tokens"] + optional["query_tokens"]) / 1e6)
        self.assertEqual(sum(report["lexical_breakdown"].values()), report["inputs"]["lexical"]["input"])

    def test_prefix_pricing_and_zero_rates(self):
        budget = Budget(32768)
        first = memory.message("system", "shared")
        old = [first, memory.message("user", "old")]
        new = [first, memory.message("user", "new")]
        self.assertEqual(bench.prefix(old, new, budget), bench.size([first], budget))
        self.assertEqual(bench.prefix(old, old + new, budget), bench.size(old, budget))
        self.assertEqual(bench.Rates(2, 1, 5).total(1_000_000, 250_000, 500_000), 4.25)
        self.assertIsNone(bench.savings(0, 0))
        for rate in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                bench.Rates(input=rate)
        with self.assertRaises(ValueError):
            bench.run(Budget())
