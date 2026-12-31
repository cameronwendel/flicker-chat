"""Explicit local qualification of the fixed synthetic repair, never user code."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile

from flicker_chat import backup, runs, runtime_startup, sandbox, verification, worker
from flicker_chat.__main__ import _open_archive, initialize
from flicker_chat.workspace_edits import EditPlan

# This grader is a separate process after the scripted rehearsal. The synthetic
# project never contains the grader, and no private workspace is mounted.
_CHECK = """
import json, sys, unittest
sys.path.insert(0, '.')
from arithmetic import add
class Check(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(add(3, 4), 7)
    def test_negative(self):
        self.assertEqual(add(-2, 4), 2)
suite = unittest.defaultTestLoader.loadTestsFromTestCase(Check)
r = unittest.TextTestRunner().run(suite)
print(json.dumps(dict(tests_run=r.testsRun, failures=len(r.failures),
                      errors=len(r.errors), skipped=len(r.skipped))))
sys.exit(0 if r.wasSuccessful() else 1)
"""


def _verify(snapshot, directory):
    inside = directory / "inside"
    scratch = inside / "scratch"
    scratch.mkdir(parents=True)
    module = inside / worker.PATH
    module.write_bytes(snapshot.content(worker.PATH).encode())
    python = str(Path(sys.executable).resolve())
    argv = (python, "-I", "-S", "-B", "-c", _CHECK)
    command = ["/usr/bin/sandbox-exec", "-p", sandbox._profile(python, directory), *argv]
    result = sandbox._run(command, cwd=inside, env={
        "HOME": str(directory / "home"), "PATH": "/usr/bin:/bin", "TMPDIR": str(scratch),
        "FLICKER_SANDBOX_ACTIVE": "1"}, timeout=5, output_limit=8192)
    if (result.timed_out or result.output_limited or result.stdout.truncated
            or module.read_bytes() != snapshot.content(worker.PATH).encode()):
        raise sandbox.SandboxUnavailable("Incomplete or stale isolated result.")
    counts = json.loads(result.stdout.head)
    receipt = verification.TestReceipt.from_result(
        snapshot, argv=argv, runner="macOS sandbox-exec", exit_code=result.exit_code, **counts)
    return dict(snapshot=snapshot.digest, exit_code=result.exit_code, **counts,
                verified=receipt.satisfies(snapshot, argv))


def _rehearse(path):
    """Close and reopen the archive across the wait, before running the fixed checks."""
    with backup.lease(path) as admission:
        initialize(path, admission=admission, agent_mode=True)
        _, initial = runtime_startup.startup(admission)
        with _open_archive(admission) as db:
            run = worker.request(db, dict(operation="submit", submission="qualification"))["run"]
            worker.advance(db, lambda: runtime_startup.startup(admission), run=run)
            waiting = worker.status(db, run)
            if waiting["state"] != "waiting":
                raise ValueError("The scripted agent did not produce a preview.")
            digest = waiting["events"][-1]["artifact_hash"]

    with backup.lease(path) as admission, _open_archive(admission) as db:
        def verify():
            if runtime_startup.startup(admission)[1] != initial:
                raise ValueError("The synthetic archive changed.")
        verify()
        proposal = runs.artifact(db, run, waiting["generation"])
        original = worker.project()
        # Only the known source and edit may enter this fixed diagnostic.
        edit = EditPlan.replace_lines(original, worker.PATH, 2, 2, worker.AFTER)
        edited = edit.apply(original)
        if (original.files != (("arithmetic.py", "def add(left, right):\n    return left - right\n"),)
                or edited.files != (("arithmetic.py", "def add(left, right):\n    return left + right\n"),)
                or proposal["diff"] != edit.preview(original) or proposal["base"] != original.digest):
            raise ValueError("Unexpected synthetic fixture.")
        worker.request(db, dict(operation="resume", run=run,
                                generation=waiting["generation"], digest=digest))
        worker.advance(db, verify, run=run)
        result = worker.status(db, run)
        report = result["artifacts"][-1]
        if (result["state"] != "succeeded" or not report["undo_exact"]
                or report["edited"] != edited.digest or report["external_tests_run"] != 0):
            raise ValueError("The recovered rehearsal did not match the candidate.")
        return original, edited, digest


def main():
    result = sandbox.probe()
    if not result.passed:
        print(json.dumps({"status": "blocked", "probe": asdict(result)}))
        return 2
    with tempfile.TemporaryDirectory(prefix="flicker-check-") as temp:
        root = Path(temp).resolve()
        original, edited, proposal = _rehearse(root / "rehearsal.sqlite3")
        before = _verify(original, root / "before")
        after = _verify(edited, root / "after")
    verified = (before["failures"] == 2 and before["exit_code"] == 1 and
                after["tests_run"] == 2 and after["verified"])
    print(json.dumps(dict(synthetic=True, provider="scripted", probe=asdict(result),
                          proposal=proposal, before=before, after=after, verified=verified)))
    return 0 if verified else 3


if __name__ == "__main__":
    raise SystemExit(main())
