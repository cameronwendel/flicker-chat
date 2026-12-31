import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from flicker_chat import project_cli as cli
from flicker_chat.__main__ import initialize


class ProjectCLI(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / "workspace.sqlite3"
        self.files = {"src/calc.py": "def square(x):\n    return x+x\n", "AGENTS.md": "fixture"}
        self.opts = Namespace(store=self.path, agent_db=None, model=None, port=None)

    def invoke(self, command, code=0):
        result = subprocess.run([sys.executable, "-B", "-m", "flicker_chat.project_cli",
                                 "--store", str(self.path)], input=json.dumps(command),
                                capture_output=True, text=True, timeout=8)
        self.assertEqual(code, result.returncode, result.stderr)
        self.assertFalse(result.stderr)
        return json.loads(result.stdout)

    def test_private_workspace_restarts_and_undo(self):
        start = self.invoke(dict(operation="import", files=self.files))
        self.assertEqual(0, self.path.stat().st_mode & 0o077)
        project = start["project"]
        view = self.invoke(dict(operation="inspect", project=project, path="src/calc.py"))
        self.assertEqual([["square", 1, 2]], view["symbols"])
        preview = dict(operation="preview", project=project, path="src/calc.py",
                       start=2, end=2, replacement="    return x*x\n")
        invalid = self.invoke(dict(preview, replacement="    return ("))
        self.assertIsNone(invalid["apply"])
        self.assertTrue(invalid["diagnostics"])
        reviewed = self.invoke(preview)
        self.assertIn("+    return x*x", reviewed["diff"])
        apply = reviewed["apply"]
        self.invoke(dict(apply, content="unreviewed"), 3)
        saved = self.invoke(apply)
        self.assertEqual(reviewed["candidate"], saved["digest"])
        self.invoke(apply, 3)
        undo = dict(operation="undo", project=project, digest=saved["digest"], revision=saved["revision"])
        self.invoke(dict(undo, digest=start["digest"]), 3)
        restored = self.invoke(undo)
        self.assertEqual(start["digest"], restored["digest"])
        self.invoke(apply, 3)
        exported = self.invoke(dict(operation="export", project=project))
        self.assertEqual(self.files, exported["files"])

    def test_block_preview_rejects_overlapping_or_missing_selection(self):
        start = cli.execute(self.opts, dict(operation="import", files={"file.txt": "aaa"}))
        request = dict(operation="preview", project=start["project"], path="file.txt", replacement="new")
        for find in ("", "aa", "absent"):
            with self.assertRaises(ValueError):
                cli.execute(self.opts, dict(request, find=find))
        plan = cli.execute(self.opts, dict(request, find="aaa"))
        self.assertEqual("new", plan["apply"]["content"])

    def test_import_refuses_bad_paths_and_occupied_names(self):
        self.invoke({"operation":"import", "files":{"../escape":"unsafe"}}, 3)
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"existing")
        self.invoke({"operation":"import", "files":self.files}, 3)
        self.assertEqual(b"existing", self.path.read_bytes())

    def test_planning_requires_explicit_local_settings(self):
        created = cli.execute(self.opts, dict(operation="import", files=self.files))
        with patch("socket.socket", side_effect=AssertionError("network")), self.assertRaises(ValueError):
            cli.execute(self.opts, dict(operation="plan", project=created["project"], goal="fix"))

    def test_local_planning_is_read_only(self):
        from flicker_chat import local_planner, tool_loop
        self.opts.agent_db = self.root / "owner.sqlite3"
        initialize(self.opts.agent_db, agent_mode=True)
        self.opts.model, self.opts.port = "fixture", 1234
        created = cli.execute(self.opts, dict(operation="import", files=self.files))
        project = created["project"]

        def propose(snapshot, goal, **settings):
            binding = settings["check_live"]()
            self.assertEqual(created["digest"], binding.source_digest)
            edit = cli.EditPlan.replace_lines(snapshot, "src/calc.py", 2, 2, "    return x*x\n")
            return tool_loop.Plan(edit, (), snapshot.digest)

        with patch.object(local_planner, "plan", side_effect=propose):
            plan = cli.execute(self.opts, dict(operation="plan", project=project, goal="Fix square"))
        self.assertEqual("preview", plan["state"])
        self.assertEqual(self.files, cli.execute(self.opts, dict(operation="export", project=project))["files"])
