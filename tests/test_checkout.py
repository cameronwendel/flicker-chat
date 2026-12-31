import hashlib
import io
import json
from dataclasses import dataclass
import os
import stat
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flicker_chat import checkout, tool_loop
from flicker_chat.__main__ import initialize
from flicker_chat.resource_watchdog import ResourceReceipt
from flicker_chat.trusted_workspace import TrustedWorkspace, WorkspaceConflict
from flicker_chat.workspace_edits import EditPlan

CODE_ROOT = Path(__file__).resolve().parents[1]

_CRASH_UNDO_SCRIPT = r'''
import os, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from flicker_chat.trusted_workspace import TrustedWorkspace
root, state, project, token = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
ws = TrustedWorkspace.bind(root, project, ["arithmetic.py", "test_arithmetic.py"], state)
real_replace = os.replace
def replace(src, dst, **kwargs):
    result = real_replace(src, dst, **kwargs)
    if isinstance(src, str) and src.startswith(".flicker-"):
        os._exit(99)
    return result
os.replace = replace
ws.undo(token)
print("child completed without dying")
'''

_RECOVERY_SCRIPT = r'''
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from flicker_chat.trusted_workspace import TrustedWorkspace
root, state, project, expected = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
ws = TrustedWorkspace.bind(root, project, ["arithmetic.py", "test_arithmetic.py"], state)
report = ws.incomplete_checkpoints()
result = {"tokens": list(report.tokens),
          "skipped": [{"name": s.name, "reason": s.reason} for s in report.skipped],
          "undo": "absent"}
if expected in result["tokens"]:
    ws.undo(expected)
    result["undo"] = "ok"
else:
    result["undo"] = "refused"
target = root / "arithmetic.py"
data = target.read_bytes()
result.update(content=data.decode(), hash=hashlib.sha256(data).hexdigest(),
              mode=oct(target.stat().st_mode & 0o777),
              tokens_after=list(ws.incomplete_checkpoints().tokens),
              phase=json.loads((state / (expected + ".json")).read_text())["phase"])
print(json.dumps(result))
'''


class CheckoutTests(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = tmp / "project"
        self.root.mkdir()
        self.module = self.root / "arithmetic.py"
        self.module.write_text("def value():\n    return 0\n")
        (self.root / "test_arithmetic.py").write_text(
            "import unittest\nfrom arithmetic import value\nclass Test(unittest.TestCase):\n"
            "    def test_value(self): self.assertEqual(value(), 2)\n")
        state = tmp / "state"
        state.mkdir(0o700)
        self.state = state
        db = tmp / "agent.sqlite"
        initialize(db, agent_mode=True)
        self.project = checkout.digest(
            [str(self.root.absolute()), sorted([self.module.name, "test_arithmetic.py"])])[:32]
        self.args = ["--root", str(self.root), "--file", self.module.name,
                     "--file", "test_arithmetic.py", "--agent-db", str(db),
                     "--checkpoints", str(state)]
        self.confirm = self.enterContext(patch("flicker_chat.trusted_actions.confirm", return_value=True))

    def invoke(self, op, *args):
        return checkout.execute(checkout.parse([op, *self.args, "--profile", "trusted", *args]))

    def run_main(self, op, *args):
        out = io.StringIO()
        argv = ["checkout", op, *self.args, "--profile", "trusted", *args]
        with patch.object(checkout.sys, "argv", argv), patch.object(checkout.sys, "stdout", out):
            code = checkout.main()
        return code, json.loads(out.getvalue())

    def run_script(self, script, name, *args):
        script_path = self.root.parent / name
        script_path.write_text(script)
        return subprocess.run(
            [sys.executable, "-B", str(script_path), str(CODE_ROOT),
             str(self.root), str(self.state), self.project, *args],
            capture_output=True, text=True, timeout=15, cwd=str(self.root.parent))

    def direct_workspace(self):
        return TrustedWorkspace.bind(
            self.root, self.project,
            [self.module.name, "test_arithmetic.py"], self.state)

    def module_state(self):
        data = self.module.read_bytes()
        return data, hashlib.sha256(data).hexdigest(), stat.S_IMODE(self.module.stat().st_mode)

    def test_denied(self):
        for args in [[], ["--profile", "strict"]]:
            self.assertEqual(checkout.execute(checkout.parse(["test", *self.args, *args]))["status"], "blocked")
        self.confirm.assert_not_called()
        self.confirm.return_value = False
        self.assertEqual(self.invoke("test")["status"], "denied")

    def test_repair(self):
        def plan(snapshot, goal, **kwargs):
            self.assertIn("AssertionError", goal)
            edit = EditPlan.replace_lines(snapshot, self.module.name, 2, 2, "    return 2\n")
            return tool_loop.Plan(edit, (), snapshot.digest)
        initial = self.invoke("inspect")
        with patch.object(checkout.local_planner, "plan", side_effect=plan):
            result = self.invoke("repair", "--model", "fixture", "--port", "8000",
                                 "--goal", "Fix value", "--target", self.module.name, "--apply")
        self.assertEqual(result["status"], "applied", result)
        self.assertEqual([c.args[0] for c in self.confirm.call_args_list],
                         ["trusted.exec", "trusted.exec", "fs.write"])
        self.assertIn("return 2", self.module.read_text())
        self.assertEqual(self.invoke("undo", "--checkpoint", result["checkpoint"])["digest"], initial["digest"])

    def test_write_denial_and_stale_base(self):
        base = self.invoke("inspect")["digest"]
        args = ("edit", "--target", self.module.name, "--start", "2", "--end", "2", "--base", base)
        with patch.object(checkout.sys, "stdin") as stdin:
            stdin.buffer = io.BytesIO(b"    return 2\n")
            self.confirm.return_value = False
            self.assertEqual(self.invoke(*args)["status"], "denied")
            self.assertEqual(self.invoke("inspect")["digest"], base)
            self.module.write_text("new = 1\n")
            stdin.buffer.seek(0)
            with self.assertRaises(ValueError):
                self.invoke(*args)
            self.confirm.assert_called_once()
            self.assertEqual(self.module.read_text(), "new = 1\n")

    def test_session(self):
        for language, commands in [("python", ["x=42", "print(x)"]), ("sh", ["x=42", "echo $x"])]:
            with tempfile.TemporaryFile() as f, patch.object(checkout.sys, "stdin") as stdin, \
                    patch.object(checkout.sys, "stdout", io.StringIO()) as out:
                for command in commands:
                    f.write((json.dumps({"code": command})+"\n").encode())
                f.seek(0)
                stdin.buffer = f
                self.assertEqual(self.invoke("session", "--language", language)["status"], "closed")
                self.assertEqual(json.loads(out.getvalue().splitlines()[1])["output"], "42\n")

    def test_cli_undo_refuses_undo_ready_after_replace_then_api_recovers(self):
        # Q2b: CLI undo (preview-gated) refuses undo_ready-after-replace
        # with nonzero failure and no mutation, while a fresh process
        # discovers it via the corrected listing and recovers through
        # TrustedWorkspace.undo() with exact bytes/hash/mode/phase.
        original = b"def value():\n    return 0\n"
        self.module.chmod(0o640)
        workspace = self.direct_workspace()
        plan = EditPlan.replace_lines(workspace.load(), self.module.name, 2, 2, "    return 2\n")
        applied = workspace.apply(plan)
        token = applied.checkpoint
        self.assertEqual(self.module.read_bytes(), b"def value():\n    return 2\n")
        crashed = self.run_script(_CRASH_UNDO_SCRIPT, "crash_undo.py", token)
        self.assertEqual(crashed.returncode, 99, crashed.stderr)
        journal_path = self.state / (token + ".json")
        journal_before = journal_path.read_bytes()
        self.assertEqual(json.loads(journal_before)["phase"], "undo_ready")
        expected_state = (original, hashlib.sha256(original).hexdigest(), 0o640)
        self.assertEqual(self.module_state(), expected_state)
        report = self.direct_workspace().incomplete_checkpoints()
        self.assertEqual(report.tokens, (token,))
        self.assertEqual(report.skipped, ())
        # CLI refusal: nonzero, status error, no approval prompt, no mutation.
        self.confirm.reset_mock()
        code, report_json = self.run_main("undo", "--checkpoint", token)
        self.assertNotEqual(code, 0)
        self.assertEqual(report_json["status"], "error")
        self.confirm.assert_not_called()
        self.assertEqual(self.module_state(), expected_state)
        self.assertEqual(journal_path.read_bytes(), journal_before)
        # Fresh-process direct API recovery with exact assertions.
        recovered = self.run_script(_RECOVERY_SCRIPT, "recover_undo.py", token)
        self.assertEqual(recovered.returncode, 0, recovered.stderr)
        result = json.loads(recovered.stdout.strip().splitlines()[-1])
        self.assertEqual(result["tokens"], [token])
        self.assertEqual(result["skipped"], [])
        self.assertEqual(result["undo"], "ok")
        self.assertEqual(result["content"], original.decode())
        self.assertEqual(result["hash"], hashlib.sha256(original).hexdigest())
        self.assertEqual(result["mode"], "0o640")
        self.assertEqual(result["tokens_after"], [])
        self.assertEqual(result["phase"], "undone")
        self.assertEqual(self.module_state(), expected_state)
        self.assertEqual(json.loads(journal_path.read_text())["phase"], "undone")

    def test_cli_undo_failures_either_way_no_mutation(self):
        # Corrupt journal (WorkspaceConflict) and pure syscall OSError
        # (raw os.dup) both fail the CLI path without mutation.
        workspace = self.direct_workspace()
        plan = EditPlan.replace_lines(workspace.load(), self.module.name, 2, 2, "    return 2\n")
        applied = workspace.apply(plan)
        post = self.module_state()
        journal_path = self.state / (applied.checkpoint + ".json")
        raw = journal_path.read_bytes()
        journal_path.write_bytes(raw[: len(raw) // 2])
        journal_path.chmod(0o600)
        code, report_json = self.run_main("undo", "--checkpoint", applied.checkpoint)
        self.assertNotEqual(code, 0)
        self.assertEqual(report_json["status"], "error")
        self.assertEqual(self.module_state(), post)
        # Restore a valid journal, then inject a raw syscall failure.
        journal_path.write_bytes(raw)
        journal_path.chmod(0o600)
        import errno as errno_module
        with patch("os.dup", side_effect=OSError(errno_module.EIO, "synthetic dup")):
            with self.assertRaises(OSError) as caught:
                self.invoke("undo", "--checkpoint", applied.checkpoint)
        self.assertEqual(caught.exception.errno, errno_module.EIO)
        self.assertNotIsInstance(caught.exception, WorkspaceConflict)
        self.assertEqual(self.module_state(), post)

    def test_session_unconfirmed_receipt_is_error_not_closed(self):
        receipt = ResourceReceipt(123, 1, 1, 10**9, 10**9, "completed", 1,
                                  cleanup_unconfirmed=True,
                                  cleanup_error="PermissionError: errno=1 Operation not permitted")
        with patch.object(checkout, "interact", return_value=receipt):
            result = self.invoke("session")
        self.assertEqual(result["status"], "error")
        self.assertTrue(result["memory"]["cleanup_unconfirmed"])

    def test_session_completed_none_or_missing_cleanup_flag_is_error(self):
        # Literal gate: only cleanup_unconfirmed exactly False closes
        # cleanly. None is not False; a receipt-like object without
        # the attribute at all defaults to unconfirmed.
        receipt_none = ResourceReceipt(123, 1, 1, 10**9, 10**9, "completed", 1,
                                       cleanup_unconfirmed=None)
        with patch.object(checkout, "interact", return_value=receipt_none):
            result = self.invoke("session")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["memory"]["reason"], "completed")

        @dataclass
        class LegacyReceipt:
            pgid: int
            peak_group_bytes: int
            peak_aggregate_bytes: int
            group_limit_bytes: int
            aggregate_limit_bytes: int
            reason: str
            samples: int
            cleanup_error: str | None = None

        legacy = LegacyReceipt(123, 1, 1, 10**9, 10**9, "completed", 1)
        with patch.object(checkout, "interact", return_value=legacy):
            result = self.invoke("session")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["memory"]["reason"], "completed")
