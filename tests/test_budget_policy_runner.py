import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "case_studies" / "budget_policy_config.json"
RUNNER = "case_studies.budget_policy_probe"


class BudgetPolicyRunnerCliTests(unittest.TestCase):
    """Durable CLI regressions for the retained budget-policy runner.

    These tests drive the runner as a subprocess (``sys.executable -B -m
    case_studies.budget_policy_probe``) from the repository root and pin the
    fail-closed operator-error contract: exit code 2 via argparse, no
    traceback, and decisive JSON fields on success. They never load the
    frozen holdout and only write under temporary directories.
    """

    def run_runner(self, *args, timeout=30):
        return subprocess.run(
            [sys.executable, "-B", "-m", RUNNER, *args],
            cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", timeout=timeout)

    def assert_no_traceback(self, result):
        self.assertNotIn("Traceback", result.stderr)

    def run_json(self, *args, timeout=30):
        result = self.run_runner(*args, timeout=timeout)
        self.assert_no_traceback(result)
        self.assertEqual(0, result.returncode, result.stderr)
        return json.loads(result.stdout)

    def test_table_exact_limits(self):
        payload = self.run_json("table")
        rows = payload["rows"]
        self.assertEqual(10, len(rows))
        limits = {(row["arm"], row["context"]): row["limit"] for row in rows}
        units = {(row["arm"], row["context"]): row["unit"] for row in rows}
        expected = {
            ("SQ", 32768): 3276,
            ("SQ", 131072): 4096,
            ("CAP16384", 32768): 3276,
            ("CAP16384", 131072): 13107,
            ("FRAC25", 32768): 4096,
            ("FRAC25", 131072): 4096,
        }
        for key, limit in expected.items():
            with self.subTest(arm=key[0], context=key[1]):
                self.assertEqual(limit, limits[key])
                self.assertEqual("estimated tokens", units[key])
        # Unknown context (0) is the 8192-byte fallback for every arm.
        for arm in ("SQ", "CAP16384", "FRAC25", "OFFICIAL_DEFAULT"):
            with self.subTest(arm=arm, context=0):
                self.assertEqual(8192, limits[(arm, 0)])
                self.assertEqual("bytes", units[(arm, 0)])

    def test_adversarial_official_default_uses_effective_context_zero(self):
        # No --context is passed (CLI default 32768); the reported context
        # must be the effective Budget context (0), not the echoed default.
        payload = self.run_json("adversarial", "--arm", "OFFICIAL_DEFAULT")
        self.assertEqual("OFFICIAL_DEFAULT", payload["arm"])
        self.assertIs(int, type(payload["context"]))
        self.assertEqual(0, payload["context"])
        self.assertEqual(
            dict(context=0, max_output=512, target=0, limit=8192,
                 unit="bytes"),
            payload["budget_public"])
        self.assertIs(int, type(payload["passed"]))
        self.assertIs(int, type(payload["total"]))
        self.assertEqual(17, payload["total"])
        self.assertEqual(13, payload["passed"])

    def test_benchmark_official_default_fails_closed_without_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "benchmark_official.json"
            self.assertFalse(out.exists())
            result = self.run_runner(
                "benchmark", "--arm", "OFFICIAL_DEFAULT",
                "--out", str(out))
            self.assert_no_traceback(result)
            self.assertEqual(2, result.returncode, result.stderr)
            self.assertIn("known context", result.stderr)
            self.assertFalse(out.exists())

    def test_benchmark_sq_32768_smoke(self):
        # Single bounded benchmark cell (runs the tracked corpora).
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "benchmark_sq_32768.json"
            result = self.run_runner(
                "benchmark", "--arm", "SQ", "--context", "32768",
                "--out", str(out), timeout=120)
            self.assert_no_traceback(result)
            self.assertEqual(0, result.returncode, result.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual("SQ", payload["arm"])
        self.assertEqual(32768, payload["context"])
        self.assertEqual(
            dict(context=32768, max_output=512, target=0, limit=3276,
                 unit="estimated tokens"),
            payload["budget_public"])
        self.assertIs(int, type(payload["usable_input"]))
        self.assertEqual(32256, payload["usable_input"])

    def test_malformed_configs_fail_closed(self):
        original = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

        def remove_kind(cfg):
            del cfg["arms"][0]["kind"]

        def int_expected_limits(cfg):
            cfg["arms"][0]["expected_limits"] = 3276

        def list_expected_limits(cfg):
            cfg["arms"][0]["expected_limits"] = [3276, 4096]

        cases = [
            ("missing arm kind", remove_kind, "kind"),
            ("int expected_limits", int_expected_limits, "expected_limits"),
            ("list expected_limits", list_expected_limits, "expected_limits"),
        ]
        for label, mutate, needle in cases:
            with self.subTest(case=label), \
                    tempfile.TemporaryDirectory() as tmp:
                cfg = copy.deepcopy(original)
                mutate(cfg)
                config = Path(tmp) / "config.json"
                config.write_text(json.dumps(cfg), encoding="utf-8")
                result = self.run_runner("table", "--config", str(config))
                self.assert_no_traceback(result)
                self.assertEqual(2, result.returncode, result.stderr)
                self.assertIn(needle, result.stderr)

        with self.subTest(case="non-UTF-8 config"), \
                tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_bytes(b'{"schema_version": 1, "\xff": true}')
            result = self.run_runner("table", "--config", str(config))
            self.assert_no_traceback(result)
            self.assertEqual(2, result.returncode, result.stderr)
            self.assertIn("UTF-8", result.stderr)

    def test_small_context_fails_closed(self):
        for mode in ("adversarial", "benchmark"):
            with self.subTest(mode=mode):
                result = self.run_runner(
                    mode, "--arm", "SQ", "--context", "1000")
                self.assert_no_traceback(result)
                self.assertEqual(2, result.returncode, result.stderr)
                self.assertIn("2,048", result.stderr)

    def test_out_to_missing_parent_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "missing" / "out.json"
            result = self.run_runner("table", "--out", str(out))
            self.assert_no_traceback(result)
            self.assertEqual(2, result.returncode, result.stderr)
            self.assertIn("cannot write output", result.stderr)
            self.assertFalse(out.exists())
            self.assertFalse(out.parent.exists())


if __name__ == "__main__":
    unittest.main()
