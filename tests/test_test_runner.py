"""No project code is executed except the built-in trusted synthetic control."""
import json
import unittest
from unittest.mock import patch

from flicker_chat import sandbox, test_runner as runner
from flicker_chat.projects import ProjectSnapshot


def process(report=None, *, code=0, timeout=False, limited=False, raw=None):
    text = raw if raw is not None else json.dumps(report)
    stdout = sandbox.StreamSummary(text, text, len(text), 1, False, not (timeout or limited))
    stderr = sandbox.StreamSummary("", "", 0, 0, False, not (timeout or limited))
    return sandbox.ProbeProcess(code, timeout, limited, stdout, stderr)


class TestRunnerTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = runner.trusted_fixture()
        self.report = dict(tests_run=1, failures=0, errors=0, skipped=0)

    def test_stale_denied_and_unknown_never_launch(self):
        with (patch.object(sandbox, "qualify_test_runtime") as qualify,
              patch.object(sandbox, "_run_test_script") as launch):
            with self.assertRaises(runner.TestDenied):
                runner.run(self.snapshot, reviewed_digest="stale", approve=lambda _: True)
            with self.assertRaises(runner.TestDenied):
                runner.run(self.snapshot, reviewed_digest=self.snapshot.digest, approve=lambda _: False)
            unknown = ProjectSnapshot.create("other", {"test_bad.py": "raise RuntimeError()"})
            with self.assertRaises(runner.TestDenied):
                runner.run(unknown, reviewed_digest=unknown.digest, approve=lambda _: True)
            qualify.assert_not_called()
            launch.assert_not_called()

    def test_unsupported_never_launches_project(self):
        with (patch.object(sandbox, "qualify_test_runtime", side_effect=sandbox.SandboxUnavailable),
              patch.object(sandbox, "_run_test_script") as launch):
            with self.assertRaises(sandbox.SandboxUnavailable):
                runner.run(self.snapshot, reviewed_digest=self.snapshot.digest, approve=lambda _: True)
            launch.assert_not_called()

    def test_per_use_approval_and_positive_fake(self):
        approvals = []
        def approve(request):
            approvals.append(request)
            return True
        with (patch.object(sandbox, "qualify_test_runtime", return_value="/synthetic/python"),
              patch.object(sandbox, "_run_test_script", return_value=process(self.report)) as launch):
            for _ in range(2):
                result = runner.run(self.snapshot, reviewed_digest=self.snapshot.digest, approve=approve)
                self.assertTrue(result.passed)
                self.assertTrue(result.report_valid)
            self.assertEqual(launch.call_count, 2)
        self.assertEqual(len(approvals), 2)
        self.assertEqual(approvals[0].snapshot_digest, self.snapshot.digest)
        self.assertFalse(approvals[0].descendants_allowed)

    def test_bad_outcomes_never_pass(self):
        cases = [
            process(dict(self.report, tests_run=0)),
            process(dict(self.report, skipped=1)),
            process(dict(self.report, failures=1), code=1),
            process(dict(self.report, errors=1), code=1),
            process(self.report, timeout=True),
            process(self.report, limited=True),
            process(self.report, code=-9),
            process(raw='{"tests_run":1,"tests_run":2,"failures":0,"errors":0,"skipped":0}'),
            process(raw='{"tests_run":true,"failures":0,"errors":0,"skipped":0}'),
            process(raw="not json"),
        ]
        for outcome in cases:
            with self.subTest(outcome=outcome):
                receipt, valid = runner._receipt(self.snapshot, outcome)
                self.assertFalse(valid and receipt.satisfies(self.snapshot, runner.ARGV))

    def test_real_synthetic_control_when_supported(self):
        try:
            result = runner.run(self.snapshot, reviewed_digest=self.snapshot.digest, approve=lambda _: True)
        except sandbox.SandboxUnavailable as exc:
            self.skipTest(str(exc))
        self.assertTrue(result.passed, (result.stdout, result.stderr))
        self.assertEqual(result.receipt.tests_run, 1)


if __name__ == "__main__":
    unittest.main()
