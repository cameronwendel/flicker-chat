"""Explicitly trusted development tests over disposable snapshot copies.

This is not an OS sandbox or independent grader. Test code runs with the user's
OS privileges and may access resources outside the copy. Call only for code
the owner trusts, with a fresh approval for each exact command and snapshot.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile

from . import sandbox, tool_loop
from .projects import ProjectSnapshot, MAX_FILE_BYTES, MAX_FILES, MAX_PROJECT_BYTES
from .resource_watchdog import ResourceWatchdog
from .verification import TestReceipt
from .workspace_edits import EditPlan


_BOOTSTRAP = """\
import json, sys, unittest
from pathlib import Path
project, report = sys.argv[1:]
sys.path.insert(0, project)
loader = unittest.TestLoader()
suite = loader.discover(project, pattern='test*.py', top_level_dir=project)
result = unittest.TextTestRunner(verbosity=1).run(suite)
summary = dict(tests_run=result.testsRun,
               failures=len(result.failures) + len(result.unexpectedSuccesses),
               errors=len(result.errors),
               skipped=len(result.skipped) + len(result.expectedFailures),
               discovery_error=bool(loader.errors))
Path(report).write_text(json.dumps(summary), encoding='utf-8')
sys.exit(0 if result.wasSuccessful() else 1)
"""


@dataclass(frozen=True)
class DevelopmentResult:
    status: str
    receipt: TestReceipt | None = None
    process: sandbox.ProbeProcess | None = None
    reason: str = ""


@dataclass(frozen=True)
class RepairResult:
    status: str
    snapshot: ProjectSnapshot
    attempts: int
    receipts: tuple[DevelopmentResult, ...]


def _materialize(snapshot, root):
    for name, content in snapshot.files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="")


def _observe(root, project_id):
    """Read a bounded post-run tree. Reject links, special files and new excess."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("The test tree changed.")
    files = {}
    total = 0
    for directory, dirs, names in os.walk(root, followlinks=False):
        base = Path(directory)
        if any((base / name).is_symlink() for name in dirs + names):
            raise ValueError("The test tree contains a link.")
        for name in names:
            path = base / name
            stat = path.stat()
            if not path.is_file() or stat.st_nlink != 1 or stat.st_size > MAX_FILE_BYTES:
                raise ValueError("The test tree changed.")
            with path.open("rb") as stream:
                raw = stream.read(MAX_FILE_BYTES + 1)
            total += len(raw)
            if len(raw) > MAX_FILE_BYTES or total > MAX_PROJECT_BYTES or len(files) >= MAX_FILES:
                raise ValueError("The test tree exceeds its limits.")
            files[path.relative_to(root).as_posix()] = raw.decode("utf-8")
    return ProjectSnapshot.create(project_id, files)


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate result field.")
    return result


def _run_tests(snapshot, *, approve, monitor, cancel=None):
    """Run the fixed unittest discovery command only after explicit approval.

    approve(argv, snapshot_digest, snapshot) must return True. The supplied
    ResourceWatchdog must be shared with other concurrent development runs.
    """
    if type(snapshot) is not ProjectSnapshot or not callable(approve) or type(monitor) is not ResourceWatchdog:
        raise ValueError("A snapshot, approval callback and resource monitor are required.")
    if cancel is not None and cancel():
        return DevelopmentResult("cancelled", reason="cancelled_before_approval")
    with tempfile.TemporaryDirectory(prefix="flicker-development-") as directory:
        root = Path(directory)
        project, scratch = root / "project", root / "scratch"
        project.mkdir()
        scratch.mkdir()
        _materialize(snapshot, project)
        bootstrap, report = root / "unittest_runner.py", root / "report.json"
        bootstrap.write_text(_BOOTSTRAP, encoding="utf-8")
        argv = (sys.executable, "-I", "-S", "-B", str(bootstrap), str(project), str(report))
        if approve(argv, snapshot.digest, snapshot) is not True:
            return DevelopmentResult("denied", reason="command_not_approved")
        if cancel is not None and cancel():
            return DevelopmentResult("cancelled", reason="cancelled_before_launch")
        env = {"PATH": os.defpath, "HOME": str(scratch), "TMPDIR": str(scratch)}
        try:
            process = sandbox._run(argv, cwd=project, env=env, timeout=8,
                                   output_limit=16384, cancel=cancel, monitor=monitor)
        except (OSError, RuntimeError):
            return DevelopmentResult("error", reason="supervision_unavailable")
        if process.cancelled:
            return DevelopmentResult("cancelled", process=process, reason="cancelled")
        resource = process.resource_receipt
        # Q7b gate: pass requires a present receipt, reason "completed",
        # AND cleanup_unconfirmed explicitly False. A missing receipt,
        # a non-completed reason, or unconfirmed cleanup is
        # supervision_incomplete and can never authorize apply --
        # reason alone is not enough (a completed receipt may still
        # carry cleanup_unconfirmed=True).
        if (process.timed_out or process.output_limited or not process.stdout.complete
                or not process.stderr.complete or resource is None
                or resource.reason != "completed" or resource.samples < 1
                or getattr(resource, "cleanup_unconfirmed", True) is not False):
            return DevelopmentResult("error", process=process, reason="supervision_incomplete")
        try:
            final = _observe(project, snapshot.project_id)
            if (final != snapshot or not report.is_file() or report.is_symlink()
                    or report.stat().st_nlink != 1 or report.stat().st_size > 1024):
                raise ValueError("The test tree or result changed.")
            with report.open("rb") as stream:
                raw = stream.read(1025)
            if len(raw) > 1024:
                raise ValueError("Invalid result.")
            summary = json.loads(raw, object_pairs_hook=_unique)
            if (type(summary) is not dict or set(summary) !=
                    {"tests_run", "failures", "errors", "skipped", "discovery_error"}
                    or type(summary["discovery_error"]) is not bool):
                raise ValueError("Invalid result.")
            if summary.pop("discovery_error"):
                return DevelopmentResult("error", process=process, reason="discovery_failed")
            receipt = TestReceipt.from_result(snapshot, argv=argv, runner="trusted-development-unittest",
                                              exit_code=process.exit_code, final_snapshot=final, **summary)
            if receipt.tests_run == 0 or receipt.skipped:
                return DevelopmentResult("error", receipt, process, "empty_or_skipped_tests")
            if receipt.satisfies(snapshot, argv):
                return DevelopmentResult("passed", receipt, process, "development_checks_passed")
            if process.exit_code != 1 or not (receipt.failures or receipt.errors):
                return DevelopmentResult("error", receipt, process, "inconsistent_result")
            return DevelopmentResult("failed", receipt, process, "development_checks_failed")
        except (OSError, ValueError, TypeError, UnicodeError):
            return DevelopmentResult("error", process=process, reason="invalid_result")


def run_tests(snapshot, *, approve, monitor, cancel=None, on_result=None):
    """Run one approved command and synchronously report its result."""
    if on_result is not None and not callable(on_result):
        raise ValueError("Invalid result callback.")
    result = _run_tests(snapshot, approve=approve, monitor=monitor, cancel=cancel)
    if on_result is not None:
        on_result(result)
    return result


def repair(snapshot, goal, *, planner, approve, monitor, max_attempts=3, cancel=None, on_result=None):
    """Test, propose and retest bounded edits in memory. Never write host files."""
    if (type(snapshot) is not ProjectSnapshot or not isinstance(goal, str) or not goal.strip()
            or not callable(planner) or type(max_attempts) is not int or not 1 <= max_attempts <= 8):
        raise ValueError("Invalid development repair request.")
    current = snapshot
    seen = {current.digest}
    results = []
    for attempt in range(max_attempts + 1):
        result = run_tests(current, approve=approve, monitor=monitor, cancel=cancel, on_result=on_result)
        results.append(result)
        if result.status != "failed":
            return RepairResult(result.status, current, attempt, tuple(results))
        if attempt == max_attempts:
            return RepairResult("limit", current, attempt, tuple(results))
        if cancel is not None and cancel():
            return RepairResult("cancelled", current, attempt, tuple(results))
        try:
            plan = planner(current, goal)
            if (type(plan) is not tool_loop.Plan or type(plan.edit) is not EditPlan
                    or plan.snapshot != current.digest):
                return RepairResult("error", current, attempt, tuple(results))
            path = Path(plan.edit.path.casefold())
            if ("tests" in path.parts or "test" in path.parts or path.name.startswith("test")
                    or path.stem.endswith("_test")):
                return RepairResult("error", current, attempt, tuple(results))
            candidate = plan.edit.apply(current)
            compile_feedback = tool_loop._compile_validation_feedback(
                plan.edit.path, candidate.content(plan.edit.path))
            if compile_feedback is not None:
                return RepairResult("error", current, attempt, tuple(results))
        except (ValueError, LookupError, RuntimeError):
            return RepairResult("error", current, attempt, tuple(results))
        if candidate.digest in seen:
            return RepairResult("stalled", current, attempt, tuple(results))
        seen.add(candidate.digest)
        current = candidate
    raise AssertionError("Unreachable repair state.")
