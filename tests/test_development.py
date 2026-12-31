"""Trusted synthetic development checks. No network or live model calls."""

from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flicker_chat import development, sandbox, tool_loop
from flicker_chat.projects import ProjectSnapshot
from flicker_chat.resource_watchdog import ResourceReceipt, ResourceWatchdog, SamplingUnavailable
from flicker_chat.workspace_edits import EditPlan


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        # This environment may prohibit ps. Simulate sampling here while
        # running the actual fixed unittest subprocess and lifecycle.
        class Samples(dict):
            def __contains__(self, key):
                return True
            def get(self, key, default=None):
                return 64 * 1024**2
        self.enterContext(patch("flicker_chat.resource_watchdog._samples", return_value=Samples()))
        self.monitor = self.enterContext(ResourceWatchdog(group_limit_bytes=2 * 1024**3,
                                                         aggregate_limit_bytes=4 * 1024**3))
        self.snapshot = ProjectSnapshot.create("fixture", {
            "arithmetic.py": "def value():\n    return 0\n",
            "test_arithmetic.py": "import unittest\nfrom arithmetic import value\n"
                "class TestValue(unittest.TestCase):\n"
                "    def test_value(self):\n        self.assertEqual(value(), 2)\n"})

    def approve(self, argv, digest, snapshot):
        self.assertEqual(snapshot.digest, digest)
        self.assertIn("-I", argv)
        return True

    def plan(self, snapshot, goal):
        current = snapshot.content("arithmetic.py")
        value = 1 if "return 0" in current else 2
        edit = EditPlan.replace_lines(snapshot, "arithmetic.py", 2, 2, f"    return {value}\n")
        return tool_loop.Plan(edit, (), snapshot.digest)

    def run_tests(self, snapshot):
        return development.run_tests(snapshot, approve=self.approve, monitor=self.monitor)

    def test_two_proposals_then_pass_with_fresh_approval_and_receipts(self):
        order = []
        def approve(argv, digest, snapshot):
            order.append(("approve", digest))
            return self.approve(argv, digest, snapshot)
        def record(result):
            order.append(("result", result.status))
        def planner(snapshot, goal):
            order.append(("plan", snapshot.digest))
            return self.plan(snapshot, goal)
        result = development.repair(self.snapshot, "Repair value", planner=planner,
            approve=approve, monitor=self.monitor, on_result=record)
        self.assertEqual("passed", result.status)
        self.assertEqual(2, result.attempts)
        self.assertEqual(["failed", "failed", "passed"], [r.status for r in result.receipts])
        self.assertEqual(["approve", "result", "plan", "approve", "result", "plan", "approve", "result"],
                         [e[0] for e in order])
        self.assertEqual("def value():\n    return 0\n", self.snapshot.content("arithmetic.py"))
        for result in result.receipts:
            self.assertEqual(1, result.receipt.tests_run)
            self.assertGreater(result.process.resource_receipt.samples, 0)
            self.assertEqual("completed", result.process.resource_receipt.reason)

    def test_denial_and_cancellation_do_not_launch(self):
        with patch("flicker_chat.development.sandbox._run") as launch:
            denied = development.run_tests(self.snapshot, approve=lambda *args: False, monitor=self.monitor)
            cancelled = development.run_tests(self.snapshot, approve=self.approve, monitor=self.monitor,
                                              cancel=lambda: True)
            self.assertEqual("denied", denied.status)
            self.assertEqual("cancelled", cancelled.status)
            launch.assert_not_called()

    def test_empty_skipped_and_malformed_are_not_passed(self):
        fixtures = ({}, {"test_skip.py": "import unittest\n@unittest.skip('fixture')\n"
                                  "class T(unittest.TestCase):\n    def test_x(self): pass\n"},
                    {"test_bad.py": "def broken(:\n"})
        for files in fixtures:
            with self.subTest(files=files):
                result = self.run_tests(ProjectSnapshot.create("fixture", files))
                self.assertEqual("error", result.status)

    def test_test_tree_mutation_is_rejected(self):
        snapshot = ProjectSnapshot.create("fixture", {"test_modify.py":
            "import unittest\nfrom pathlib import Path\nclass T(unittest.TestCase):\n"
            "    def test_x(self):\n        Path('new.txt').write_text('changed')\n"})
        self.assertEqual("error", self.run_tests(snapshot).status)

    def test_hardlinks_and_duplicate_result_fields_are_rejected(self):
        snapshot = ProjectSnapshot.create("fixture", {"test_link.py":
            "import os, unittest\nclass T(unittest.TestCase):\n"
            "    def test_x(self):\n        os.link('test_link.py', os.path.join(os.environ['HOME'], 'alias'))\n"})
        self.assertEqual("error", self.run_tests(snapshot).status)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            development.json.loads('{"tests_run":1,"tests_run":2}', object_pairs_hook=development._unique)

    def test_limit_and_test_edits_blocked(self):
        result = development.repair(self.snapshot, "Repair", planner=self.plan,
            approve=self.approve, monitor=self.monitor, max_attempts=1)
        self.assertEqual("limit", result.status)
        self.assertEqual(1, result.attempts)
        def edit_test(snapshot, goal):
            edit = EditPlan.replace_lines(snapshot, "test_arithmetic.py", 5, 5, "        pass\n")
            return tool_loop.Plan(edit, (), snapshot.digest)
        result = development.repair(self.snapshot, "Repair", planner=edit_test,
            approve=self.approve, monitor=self.monitor)
        self.assertEqual("error", result.status)
        self.assertEqual(self.snapshot, result.snapshot)

    def _gate_receipt(self, reason="completed", unconfirmed=False, samples=3):
        return ResourceReceipt(424242, 1, 1, 10**9, 10**9, reason, samples,
                               cleanup_unconfirmed=unconfirmed,
                               cleanup_error="PermissionError: errno=1 synthetic" if unconfirmed else None)

    def _fake_run(self, receipt):
        def fake(argv, **_kwargs):
            summary = {"tests_run": 1, "failures": 0, "errors": 0,
                       "skipped": 0, "discovery_error": False}
            with open(argv[-1], "w", encoding="utf-8") as stream:
                stream.write(json.dumps(summary))
            complete = sandbox.StreamSummary("", "", 0, 0, False, True)
            return sandbox.ProbeProcess(0, False, False, complete, complete,
                                        0.0, False, receipt)
        return fake

    def test_completed_unconfirmed_cleanup_rejected(self):
        # Q7b: reason=="completed" alone never passes when cleanup is
        # unconfirmed; the gate is supervision_incomplete, no receipt.
        receipt = self._gate_receipt(unconfirmed=True)
        with patch("flicker_chat.development.sandbox._run",
                   side_effect=self._fake_run(receipt)):
            result = self.run_tests(self.snapshot)
        self.assertEqual("error", result.status)
        self.assertEqual("supervision_incomplete", result.reason)
        self.assertIsNone(result.receipt)
        self.assertTrue(result.process.resource_receipt.cleanup_unconfirmed)

    def test_completed_confirmed_cleanup_accepted(self):
        receipt = self._gate_receipt(unconfirmed=False)
        with patch("flicker_chat.development.sandbox._run",
                   side_effect=self._fake_run(receipt)):
            result = self.run_tests(self.snapshot)
        self.assertEqual("passed", result.status)
        self.assertEqual(1, result.receipt.tests_run)
        self.assertFalse(result.process.resource_receipt.cleanup_unconfirmed)

    def test_missing_noncompleted_or_unobserved_rejected(self):
        cases = (("missing", None),
                 ("noncompleted", self._gate_receipt(reason="sampling_failed")),
                 ("unobserved", self._gate_receipt(reason="unobserved", samples=0)),
                 ("zero_samples", self._gate_receipt(samples=0)),
                 # Literal gate: cleanup_unconfirmed must be exactly
                 # False. None/0 are not False and a missing attribute
                 # fails closed by default.
                 ("completed_none", self._gate_receipt(unconfirmed=None)),
                 ("completed_zero", self._gate_receipt(unconfirmed=0)),
                 ("completed_missing_attr",
                  SimpleNamespace(reason="completed", samples=3)))
        for name, receipt in cases:
            with self.subTest(name=name), \
                    patch("flicker_chat.development.sandbox._run",
                          side_effect=self._fake_run(receipt)):
                result = self.run_tests(self.snapshot)
            self.assertEqual("error", result.status)
            self.assertEqual("supervision_incomplete", result.reason)
            self.assertIsNone(result.receipt)

    def test_sampling_unavailable_never_passes(self):
        with patch("flicker_chat.development.sandbox._run",
                   side_effect=SamplingUnavailable("synthetic sampling down")):
            result = self.run_tests(self.snapshot)
        self.assertEqual("error", result.status)
        self.assertEqual("supervision_unavailable", result.reason)
        self.assertIsNone(result.receipt)

    def test_unconfirmed_cleanup_blocks_repair_apply(self):
        receipt = self._gate_receipt(unconfirmed=True)
        planned = []
        def planner(snapshot, goal):
            planned.append(snapshot.digest)
            return self.plan(snapshot, goal)
        with patch("flicker_chat.development.sandbox._run",
                   side_effect=self._fake_run(receipt)):
            result = development.repair(self.snapshot, "Repair", planner=planner,
                                        approve=self.approve, monitor=self.monitor)
        self.assertEqual("error", result.status)
        self.assertEqual(self.snapshot, result.snapshot)
        self.assertEqual([], planned)  # never reached planning/apply

    def test_bad_plan_and_audit_callback_fail_closed(self):
        def malformed(snapshot, goal):
            return replace(self.plan(snapshot, goal), snapshot="0" * 64)
        result = development.repair(self.snapshot, "Repair", planner=malformed,
            approve=self.approve, monitor=self.monitor)
        self.assertEqual("error", result.status)
        def failed_audit(result):
            raise RuntimeError("audit unavailable")
        with self.assertRaisesRegex(RuntimeError, "audit unavailable"):
            development.repair(self.snapshot, "Repair", planner=lambda *a: self.fail("planned"),
                approve=self.approve, monitor=self.monitor, on_result=failed_audit)
