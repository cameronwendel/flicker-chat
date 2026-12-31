"""Supervised, fixed unittest discovery for a trusted synthetic control only.

Arbitrary project code can forge unittest's in-process result. Until an
independent verification design exists, unknown snapshots are rejected before
approval or launch. No API accepts a command or host project path.
"""
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import sandbox
from .projects import ProjectSnapshot
from .verification import TestReceipt

ARGV = ("python", "-m", "unittest", "discover", "-s", ".", "-p", "test*.py")
RUNNER = "sandbox-exec/trusted-unittest-v1"


class TestDenied(RuntimeError):
    """The requested test cannot be safely admitted."""


def trusted_fixture():
    """The only source currently qualified for execution and trusted counts."""
    return ProjectSnapshot.create("trusted-unittest-control-v1", {
        "arithmetic.py": "def add(a, b):\n    return a + b\n",
        "test_arithmetic.py": (
            "import unittest\nfrom arithmetic import add\n"
            "class AdditionTests(unittest.TestCase):\n"
            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"
        ),
    })


@dataclass(frozen=True, slots=True)
class TestRequest:
    snapshot_digest: str
    argv: tuple[str, ...] = ARGV
    runner: str = RUNNER
    cpu_seconds: int = sandbox.TEST_CPU_SECONDS
    memory_bytes: int = sandbox.TEST_MEMORY_BYTES
    wall_seconds: int = sandbox.TEST_WALL_SECONDS
    output_bytes: int = sandbox.TEST_OUTPUT_BYTES
    descendants_allowed: bool = False


@dataclass(frozen=True, slots=True)
class TestRun:
    receipt: TestReceipt
    stdout: sandbox.StreamSummary
    stderr: sandbox.StreamSummary
    output_limited: bool
    report_valid: bool
    passed: bool


# Import unittest before adding the snapshot to sys.path. The hard limits are
# applied before any snapshot module is imported.
_BOOTSTRAP = sandbox._TEST_LIMITS + r"""
import json, os, sys, unittest
sys.path.insert(0, os.getcwd())
suite = unittest.defaultTestLoader.discover(start_dir=".", pattern="test*.py", top_level_dir=".")
result = unittest.TextTestRunner(verbosity=0).run(suite)
report = dict(tests_run=result.testsRun, failures=len(result.failures) + len(result.unexpectedSuccesses),
              errors=len(result.errors), skipped=len(result.skipped) + len(result.expectedFailures))
print(json.dumps(report, sort_keys=True))
sys.exit(0 if result.wasSuccessful() else 1)
"""


def _receipt(snapshot, result):
    """Reject malformed or incomplete output, including duplicate JSON keys."""
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate report field.")
            obj[key] = value
        return obj

    valid = False
    counts = dict(tests_run=0, failures=0, errors=0, skipped=0)
    try:
        if (result.stdout.truncated or not result.stdout.complete or not result.stderr.complete
                or result.output_limited or result.timed_out):
            raise ValueError
        report = json.loads(result.stdout.head, object_pairs_hook=unique)
        if type(report) is not dict or set(report) != set(counts):
            raise ValueError
        # TestReceipt validates exact integer counts and their consistency.
        TestReceipt.from_result(snapshot, argv=ARGV, runner=RUNNER,
                                exit_code=result.exit_code, **report)
        counts = report
        valid = True
    except (ValueError, TypeError, UnicodeError):
        pass
    receipt = TestReceipt.from_result(
        snapshot, argv=ARGV, runner=RUNNER, exit_code=result.exit_code if valid else None,
        timed_out=result.timed_out, **counts)
    return receipt, valid


def run(snapshot, *, reviewed_digest, approve):
    """Run one approved fixed control, or fail closed before project execution.

    Approval is per call and must be supplied by the trusted owner. The argv in
    the receipt names the logical discovery command. The sandbox bootstrap
    applies hard limits before invoking that discovery in-process.
    """
    if (type(snapshot) is not ProjectSnapshot or type(reviewed_digest) is not str
            or reviewed_digest != snapshot.digest):
        raise TestDenied("The reviewed snapshot changed.")
    if snapshot != trusted_fixture():
        raise TestDenied("Untrusted project execution is unsupported.")
    if not callable(approve) or approve(TestRequest(snapshot.digest)) is not True:
        raise TestDenied("This test run was not approved.")
    if snapshot.digest != reviewed_digest or snapshot != trusted_fixture():
        raise TestDenied("The reviewed snapshot changed.")
    python = sandbox.qualify_test_runtime()
    with tempfile.TemporaryDirectory(prefix="flicker-test-") as root:
        fixture = Path(root).resolve()
        inside = fixture / "inside"
        project = inside / "project"
        project.mkdir(parents=True)
        (inside / "scratch").mkdir()
        for name, content in snapshot.files:
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        result = sandbox._run_test_script(python, fixture, _BOOTSTRAP)
    receipt, valid = _receipt(snapshot, result)
    passed = valid and receipt.satisfies(snapshot, ARGV)
    return TestRun(receipt, result.stdout, result.stderr, result.output_limited, valid, passed)
