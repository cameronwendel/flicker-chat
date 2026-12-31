import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from flicker_chat import native_runtime as runtime
from flicker_chat.projects import ProjectSnapshot


class RuntimeTests(unittest.TestCase):
    def test_unsupported_never_launches(self):
        with patch.object(sys, "platform", "other"), patch("subprocess.Popen") as spawn:
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(2, runtime.main(["doctor"]))
            self.assertEqual("unsupported_platform", json.loads(output.getvalue())["reason"])
            spawn.assert_not_called()

    def test_synthetic_control_is_never_general_authority(self):
        with patch.object(sys, "platform", "linux"):
            report = dict(platform="linux", checks={"control": True}, status="passed", reason="passed")
            with patch("flicker_chat.native_linux.probe", return_value=report):
                self.assertEqual("passed", runtime.diagnose()["status"])
                self.assertFalse(runtime.diagnose()["project_execution"])
            for change in (dict(checks={}), dict(platform="macos"), dict(reason="/private/file"),
                           dict(checks={"control": False}), dict(stderr="sensitive")):
                with patch.object(runtime, "_probe", return_value=dict(report, **change)):
                    self.assertEqual("probe_failed", runtime.diagnose()["reason"])

    def test_error_does_not_echo_host_data(self):
        with patch.object(runtime, "_probe", side_effect=RuntimeError("private text")):
            self.assertNotIn("private", str(runtime.diagnose()))

    @unittest.skipUnless(sys.platform in ("darwin", "linux"), "requires POSIX supervisor")
    def test_compile_does_not_run_code(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "marker"
            source = f"open({str(marker)!r}, 'w').close()\nraise RuntimeError('bad')\n"
            project = ProjectSnapshot.create("fixture", {"x.py": source})
            self.assertEqual((), runtime.python_diagnostics(project, "x.py"))
            self.assertFalse(marker.exists())
            bad = ProjectSnapshot.create("fixture", {"x.py": "return 1\n"})
            errors = runtime.python_diagnostics(bad, "x.py")
            self.assertEqual(("x.py", 1), errors[0][:2])

    def test_incomplete_check_cannot_approve_edit(self):
        project = ProjectSnapshot.create("fixture", {"x.py": "x=1"})
        with patch.object(runtime.sandbox, "_run") as supervisor:
            supervisor.return_value.timed_out = True
            with self.assertRaises(RuntimeError):
                runtime.python_diagnostics(project, "x.py")
