"""Verify the offline paired runner without a live model or code execution."""

from pathlib import Path
import unittest

from case_studies import agent_eval as ev


class AgentEvalTests(unittest.TestCase):
    def test_fake_tool_loop_and_paired_assignments(self):
        report = ev.run({"baseline": ev._fake_baseline, "candidate": ev._fake_candidate}, repeats=2)
        self.assertEqual(6, report["paired"]["pairs"])
        self.assertEqual(6, report["arms"]["candidate"]["successes"])
        self.assertEqual(6, report["arms"]["baseline"]["assigned"])
        self.assertFalse(report["arms"]["candidate"]["cost_complete"])
        self.assertIsNone(report["arms"]["candidate"]["cost_per_success"])

    def test_fresh_workspace_and_failed_trial_remains_in_denominator(self):
        paths = []
        def agent(workspace, request):
            self.assertFalse((workspace / "marker").exists())
            (workspace / "marker").write_text("isolated")
            paths.append(workspace)
            return ev.Outcome("timeout", (ev.Usage(input_tokens=10, output_tokens=2,
                cache_read_tokens=4, cost="0.01", currency="USD", cost_kind="reported"),))
        report = ev.run({"a": agent, "b": agent}, tasks=ev.TASKS[:1], repeats=2)
        self.assertEqual(4, len(set(paths)))
        self.assertTrue(all(not p.exists() for p in paths))
        a = report["arms"]["a"]
        self.assertEqual(2, a["assigned"])
        self.assertEqual(0, a["successes"])
        self.assertEqual(2, a["statuses"]["timeout"])
        self.assertEqual({"USD:reported": "0.02"}, a["known_costs"])
        self.assertIsNone(a["cost_per_success"])
        self.assertEqual(8, a["tokens"]["cache_read_tokens"]["known_sum"])

    def test_invalid_inputs_and_cost(self):
        with self.assertRaises(ValueError):
            ev.run({"a": ev._fake_baseline, "b": ev._fake_candidate}, tasks=ev.TASKS[:1] * 2)
        with self.assertRaises(ValueError):
            ev.Usage(cost="-1", currency="USD", cost_kind="reported")
        with self.assertRaises(ValueError):
            ev.Usage(cache_read_tokens=-1)

    def test_exception_is_failed_and_cost_unknown(self):
        def fail(workspace, request):
            raise RuntimeError("fixture failure")
        report = ev.run({"a": fail, "b": ev._fake_baseline}, tasks=ev.TASKS[:1])
        self.assertEqual(1, report["arms"]["a"]["statuses"]["failed"])
        self.assertFalse(report["arms"]["a"]["cost_complete"])
