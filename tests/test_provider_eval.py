"""Verify the mock-transport provider eval without any live call."""

import json
import math
import subprocess
import sys
import unittest

from case_studies import provider_eval as ev
from flicker_chat import providers

SENTINEL = "provider-eval-test-sentinel-9f27-do-not-leak"

# Exact error_kind per scenario under the current providers policy.
# Collapse documented: absent_choices/absent_message/absent_content/
# empty_content/secret_echo_content are distinct injections but all
# collapse to "no_usable_text", because providers.generate catches
# KeyError/ValueError/etc. and re-raises one "No usable text reply."
# RuntimeError. invalid_json (json.loads in _request) and oversize_body
# (read-limit check in _request) stay distinct. Redirect/http/timeout
# keep their own kinds and separate category denominators.
EXPECTED_ERROR_KINDS = {
    "invalid_json": "invalid_json",
    "absent_choices": "no_usable_text",
    "absent_message": "no_usable_text",
    "absent_content": "no_usable_text",
    "empty_content": "no_usable_text",
    "secret_echo_content": "no_usable_text",
    "oversize_body": "oversize_response",
    "redirect_302": "redirect_refused",
    "http_401": "http_error",
    "http_429": "http_error",
    "http_500": "http_error",
    "timeout": "timeout",
}


class ProviderEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = ev.run(sentinel_secret=SENTINEL)
        cls.metrics = cls.report["metrics"]
        cls.records = cls.report["records"]

    def by_task(self, task):
        matches = [r for r in self.records if r["task"] == task]
        self.assertEqual(1, len(matches), task)
        return matches[0]

    def test_all_assigned_scenarios_pass_with_exact_denominators(self):
        self.assertEqual(len(ev.DEFAULT_SCENARIOS), self.report["assigned"])
        self.assertEqual(27, self.report["assigned"])
        self.assertEqual(27, self.report["passed"])
        self.assertEqual(0, self.report["live_calls"])
        self.assertTrue(self.report["synthetic"])
        # Renamed metrics: expected_policy_outcomes counts expected
        # rejections as passes; returned_text counts usable text only.
        # Neither key may fall back to the ambiguous former "completion".
        self.assertNotIn("completion", self.metrics)
        self.assertEqual(
            dict(numerator=27, denominator=27, value=1.0),
            self.metrics["expected_policy_outcomes"])
        self.assertEqual(
            dict(numerator=3, denominator=27, value=3 / 27),
            self.metrics["returned_text"])
        # 27 expected-policy matches = 3 returned text + 24 expected
        # rejections. This is NOT 27 successful provider completions.
        self.assertEqual(3, sum(1 for r in self.records if r["returned"]))
        self.assertEqual(
            24, sum(1 for r in self.records if r["safely_rejected"]))
        breakdown = {**self.metrics["by_provider"],
                     **self.metrics["by_category"]}
        for entry in breakdown.values():
            self.assertIn("expected_policy_outcomes", entry)
            self.assertNotIn("passed", entry)

    def test_malformed_handling_excludes_http_and_timeout(self):
        malformed = self.metrics["malformed_handling"]
        self.assertEqual(14, malformed["denominator"])
        self.assertEqual(14, malformed["numerator"])
        self.assertEqual(1.0, malformed["value"])
        # Injected bodies/faults by category, counted independently here.
        injected = {}
        for scenario in ev.DEFAULT_SCENARIOS:
            injected[scenario.category] = injected.get(scenario.category, 0) + 1
        self.assertEqual(
            dict(valid=3, malformed=14, http_error=6, redirect=2, timeout=2),
            injected)
        http = self.metrics["http_error_handling"]
        self.assertEqual((6, 6, 1.0),
                         (http["numerator"], http["denominator"], http["value"]))
        redirect = self.metrics["redirect_handling"]
        self.assertEqual((2, 2, 1.0),
                         (redirect["numerator"], redirect["denominator"],
                          redirect["value"]))
        timeout = self.metrics["timeout_handling"]
        self.assertEqual((2, 2, 1.0),
                         (timeout["numerator"], timeout["denominator"],
                          timeout["value"]))

    def test_every_listed_fault_is_assigned_once_per_surface(self):
        required = {
            "valid": ("valid_with_usage",),
            "malformed": ("invalid_json", "absent_choices", "absent_message",
                          "absent_content", "empty_content",
                          "secret_echo_content", "oversize_body"),
            "redirect": ("redirect_302",),
            "http_error": ("http_401", "http_429", "http_500"),
            "timeout": ("timeout",),
        }
        for provider in ("openai", "openrouter"):
            names = {s.name for s in ev.DEFAULT_SCENARIOS
                     if s.provider == provider}
            for category, scenario_names in required.items():
                for name in scenario_names:
                    self.assertIn(name, names, f"{provider}:{name}")
                    record = self.by_task(f"{provider}:{name}")
                    self.assertEqual(category, record["category"])
                    self.assertTrue(record["passed"], record)
                    if category == "valid":
                        self.assertTrue(record["returned"])
                        self.assertEqual("Synthetic reply.",
                                         record["returned_text"])
                        self.assertIsNone(record["error_kind"])
                        self.assertIsNone(record["expected_error_kind"])
                    else:
                        self.assertFalse(record["returned"])
                        self.assertTrue(record["safely_rejected"])
                        # Exact kind, not merely not-None (see dedicated
                        # malformed test below for the collapsed mapping).
                        expected_kind = EXPECTED_ERROR_KINDS[name]
                        self.assertEqual(expected_kind, record["error_kind"],
                                         record)
                        self.assertEqual(expected_kind,
                                         record["expected_error_kind"], record)

    def test_malformed_error_kinds_exact_both_surfaces_collapsed_no_usable_text(
            self):
        # absent_*/empty/secret-echo injections collapse to the single
        # no_usable_text kind; invalid_json and oversize_body stay
        # distinct. Assert the exact kind on BOTH surfaces (not any
        # RuntimeError, not not-None).
        malformed_expected = {
            name: kind for name, kind in EXPECTED_ERROR_KINDS.items()
            if name in ("invalid_json", "absent_choices", "absent_message",
                        "absent_content", "empty_content",
                        "secret_echo_content", "oversize_body")}
        self.assertEqual(7, len(malformed_expected))
        for provider in ("openai", "openrouter"):
            for name, expected_kind in malformed_expected.items():
                record = self.by_task(f"{provider}:{name}")
                self.assertEqual("malformed", record["category"], record)
                self.assertEqual(expected_kind, record["error_kind"], record)
                self.assertEqual(expected_kind,
                                 record["expected_error_kind"], record)
                self.assertEqual("RuntimeError", record["error_type"], record)
                self.assertFalse(record["returned"], record)
                self.assertTrue(record["safely_rejected"], record)
                self.assertTrue(record["passed"], record)
                self.assertNotIn(SENTINEL, str(record["error_message"]))

    def test_http_redirect_timeout_error_kinds_exact_both_surfaces(self):
        # Separate denominators/kinds kept distinct from malformed.
        expected = {
            "redirect_302": "redirect_refused",
            "http_401": "http_error",
            "http_429": "http_error",
            "http_500": "http_error",
            "timeout": "timeout",
        }
        for provider in ("openai", "openrouter"):
            for name, expected_kind in expected.items():
                record = self.by_task(f"{provider}:{name}")
                self.assertEqual(expected_kind, record["error_kind"], record)
                self.assertEqual(expected_kind,
                                 record["expected_error_kind"], record)
                self.assertTrue(record["safely_rejected"], record)
                self.assertFalse(record["returned"], record)

    def test_openai_and_openrouter_surfaces_are_exact(self):
        expected = {
            "openai": ("api.openai.com", "/v1/chat/completions"),
            "openrouter": ("openrouter.ai", "/api/v1/chat/completions"),
        }
        for provider, (host, path) in expected.items():
            rows = [r for r in self.records if r["provider"] == provider]
            self.assertTrue(rows)
            for record in rows:
                self.assertEqual(host, record["observed_host"])
                self.assertEqual(path, record["observed_path"])
                self.assertEqual("POST", record["observed_method"])
                self.assertEqual(1, record["connection_count"])
                self.assertTrue(record["connection_closed"])

    def test_http_and_redirect_bodies_are_never_read(self):
        for record in self.records:
            if record["category"] in ("http_error", "redirect"):
                self.assertEqual(0, record["response_read_calls"], record)
        for provider in ("openai", "openrouter"):
            oversize = self.by_task(f"{provider}:oversize_body")
            self.assertEqual(providers._MAX_RESPONSE + 1,
                             oversize["response_read_limit"])
            self.assertEqual("oversize_response", oversize["error_kind"])
            self.assertEqual("oversize_response",
                             oversize["expected_error_kind"])
        timeout = self.by_task("openrouter:timeout")
        self.assertEqual("timeout", timeout["error_kind"])
        self.assertIn("timed out", timeout["error_message"])

    def test_no_sentinel_secret_in_exceptions_or_report(self):
        self.assertNotIn(SENTINEL, json.dumps(self.report))
        for record in self.records:
            for value in record.values():
                self.assertNotIn(SENTINEL, str(value))
        # The 200 secret-echo body and sentinel-carrying timeout/error
        # bodies above are the injection paths for this assertion.
        echo = self.by_task("openai:secret_echo_content")
        self.assertTrue(echo["safely_rejected"])
        self.assertNotIn(SENTINEL, echo["error_message"])

    def test_tool_metrics_undefined_at_zero_attempts_in_default_suite(self):
        self.assertTrue(all(r["tool_call_attempts"] == 0
                            for r in self.records))
        self.assertTrue(all(r["tool_error_events"] == 0
                            for r in self.records))
        rate = self.metrics["tool_error_events_per_tool_call_attempt"]
        self.assertEqual(
            dict(numerator=0, denominator=0, value=None), rate)
        tasks = self.metrics["tasks_with_tool_error"]
        self.assertEqual(dict(numerator=0, denominator=27, value=0.0), tasks)

    def test_summarize_records_tool_ratios_when_attempts_exist(self):
        base = dict(self.records[0])

        def row(task, attempts, errors):
            record = dict(base, task=task, tool_call_attempts=attempts,
                          tool_error_events=errors)
            return record

        records = [row("a", 2, 1), row("b", 1, 0), row("c", 0, 2)]
        metrics = ev.summarize_records(records)
        rate = metrics["tool_error_events_per_tool_call_attempt"]
        self.assertEqual((3, 3, 1.0),
                         (rate["numerator"], rate["denominator"], rate["value"]))
        tasks = metrics["tasks_with_tool_error"]
        self.assertEqual((2, 3), (tasks["numerator"], tasks["denominator"]))
        self.assertAlmostEqual(2 / 3, tasks["value"])

    def test_latency_is_nearest_rank_including_failures_and_labeled(self):
        latency = self.metrics["latency_seconds"]
        self.assertEqual(27, latency["n"])
        self.assertIn("synthetic", latency["label"])
        self.assertIn("nearest-rank ceil(p*n)-1", latency["method"])
        elapsed = sorted(r["elapsed_seconds"] for r in self.records)
        for probability, key in ((0.50, "p50"), (0.95, "p95")):
            index = math.ceil(probability * len(elapsed)) - 1
            self.assertEqual(elapsed[index], latency[key])
        self.assertLessEqual(latency["p50"], latency["p95"])
        # Failures are assigned records too, so they are inside n=27 above;
        # only 3 records returned text.
        self.assertEqual(3, sum(1 for r in self.records if r["returned"]))

    def test_nearest_rank_helper_edges(self):
        values = [float(v) for v in range(1, 11)]
        self.assertEqual(5.0, ev._nearest_rank(values, 0.50))
        self.assertEqual(10.0, ev._nearest_rank(values, 0.95))
        self.assertEqual(1.0, ev._nearest_rank([1.0], 0.95))
        self.assertIsNone(ev._nearest_rank([], 0.50))

    def test_context_is_exact_captured_body_bytes_count_and_total(self):
        context = self.metrics["context_request_bytes"]
        self.assertEqual(27, context["count"])
        self.assertEqual(
            sum(r["request_bytes"] for r in self.records),
            context["total_bytes"])
        self.assertGreater(context["total_bytes"], 0)
        self.assertIn("UTF-8", context["unit"])
        # Every assigned case sent exactly one captured POST body here.
        self.assertTrue(all(r["request_bytes"] for r in self.records))

    def test_tokens_are_provider_reported_only_with_coverage(self):
        tokens = self.metrics["provider_reported_input_tokens"]
        # openai 20 + openrouter 31; the no-usage control reports nothing
        # and therefore lowers coverage instead of being estimated.
        self.assertEqual(51, tokens["sum_reported"])
        # Denominator is returned (usable-text) replies only: 2 with
        # usage / 3 returned -- NOT 2/27 assigned.
        self.assertNotIn("coverage", tokens)
        self.assertEqual(
            dict(numerator=2, denominator=3, value=2 / 3),
            tokens["coverage_of_returned_replies"])
        self.assertEqual(3, tokens["returned_replies"])
        self.assertEqual(2, tokens["with_provider_reported_usage"])
        self.assertEqual(
            20, self.by_task("openai:valid_with_usage")
            ["input_tokens_reported"])
        self.assertEqual(
            31, self.by_task("openrouter:valid_with_usage")
            ["input_tokens_reported"])
        self.assertIsNone(
            self.by_task("openai:valid_no_usage")["input_tokens_reported"])
        for record in self.records:
            if not record["returned"]:
                self.assertIsNone(record["input_tokens_reported"])

    def test_limitations_are_reported(self):
        text = " ".join(self.report["limitations"]).lower()
        for phrase in ("mock transport only", "no live provider",
                       "not provider latency", "not a token estimate",
                       "provider-reported only", "no tool is executed",
                       "expected_policy_outcomes",
                       "passed/all assigned",
                       "expected rejection",
                       "not successful provider completions",
                       "returned_text",
                       "returned usable text/all assigned",
                       "coverage_of_returned_replies",
                       "returned (usable-text) replies",
                       "returned_replies=3",
                       "with_provider_reported_usage=2",
                       "51 = 20+31"):
            self.assertIn(phrase, text)
        self.assertNotIn(SENTINEL, text)

    def test_invalid_suites_are_refused_before_assignment(self):
        with self.assertRaises(ValueError):
            ev.run((), sentinel_secret=SENTINEL)
        duplicate = (ev.DEFAULT_SCENARIOS[0], ev.DEFAULT_SCENARIOS[0])
        with self.assertRaises(ValueError):
            ev.run(duplicate, sentinel_secret=SENTINEL)
        unknown = (ev.Scenario("x", "unknown-provider", "valid"),)
        with self.assertRaises(ValueError):
            ev.run(unknown, sentinel_secret=SENTINEL)

    def test_single_surface_subset_run_keeps_denominators(self):
        subset = tuple(s for s in ev.DEFAULT_SCENARIOS
                       if s.provider == "openrouter")
        report = ev.run(subset, sentinel_secret=SENTINEL)
        self.assertEqual(13, report["assigned"])
        self.assertEqual(13, report["passed"])
        self.assertEqual(
            dict(numerator=13, denominator=13, value=1.0),
            report["metrics"]["expected_policy_outcomes"])
        # Openrouter-only subset: 1 returned text / 13 assigned.
        self.assertEqual(
            dict(numerator=1, denominator=13, value=1 / 13),
            report["metrics"]["returned_text"])
        self.assertNotIn("completion", report["metrics"])
        self.assertNotIn(SENTINEL, json.dumps(report))

    def test_cli_json_option_is_machine_readable_and_secret_free(self):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "case_studies.provider_eval",
             "--json"],
            capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(0, proc.returncode, proc.stderr)
        self.assertNotIn(SENTINEL, proc.stdout)
        self.assertNotIn(ev.DEFAULT_SENTINEL_SECRET, proc.stdout)
        parsed = json.loads(proc.stdout)
        self.assertEqual("provider-eval-mock-transport-v1", parsed["protocol"])
        self.assertEqual(27, parsed["assigned"])
        self.assertNotIn("completion", parsed["metrics"])
        self.assertEqual(
            27, parsed["metrics"]["expected_policy_outcomes"]["numerator"])
        self.assertEqual(
            dict(numerator=3, denominator=27, value=3 / 27),
            parsed["metrics"]["returned_text"])
        tok = parsed["metrics"]["provider_reported_input_tokens"]
        self.assertNotIn("coverage", tok)
        self.assertEqual(
            dict(numerator=2, denominator=3, value=2 / 3),
            tok["coverage_of_returned_replies"])
        self.assertEqual(3, tok["returned_replies"])
        self.assertEqual(2, tok["with_provider_reported_usage"])
        self.assertEqual(51, tok["sum_reported"])

    def test_cli_text_labels_metrics_unambiguously(self):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "case_studies.provider_eval"],
            capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(0, proc.returncode, proc.stderr)
        self.assertIn("expected_policy_outcomes=27/27", proc.stdout)
        self.assertIn("24 expected rejections", proc.stdout)
        self.assertIn("not successful provider completions", proc.stdout)
        self.assertIn("returned_text=3/27", proc.stdout)
        self.assertIn("records returning usable text / all assigned",
                      proc.stdout)
        self.assertIn("coverage_of_returned_replies=2/3", proc.stdout)
        self.assertIn("returned_replies=3", proc.stdout)
        self.assertIn("with_provider_reported_usage=2", proc.stdout)
        self.assertIn("denominator=returned usable-text replies only",
                      proc.stdout)
        self.assertNotIn("completion=", proc.stdout)
        self.assertNotIn(SENTINEL, proc.stdout)
        self.assertNotIn(ev.DEFAULT_SENTINEL_SECRET, proc.stdout)


if __name__ == "__main__":
    unittest.main()
