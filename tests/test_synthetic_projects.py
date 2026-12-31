import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

from flicker_chat.projects import ProjectSnapshot
from flicker_chat.verification import TestReceipt, new_diagnostics
from flicker_chat.workspace import OutsideWorkspace
from flicker_chat.workspace_edits import EditConflict, EditPlan


class SyntheticProjectTests(unittest.TestCase):
    def setUp(self):
        self.files = {
            "AGENTS.md": "Root guidance",
            "src/AGENTS.md": "Local guidance",
            "src/math.py": "def add(a, b):\n    return a - b\n",
            "tests/test_math.py": "assert 1 + 1 == 2\n",
        }
        self.project = ProjectSnapshot.create("fixture", self.files)

    def test_snapshot_is_immutable_and_cannot_access_host(self):
        self.files["src/math.py"] = "changed"
        with self.assertRaises(FrozenInstanceError):
            self.project.project_id = "other"
        with patch("builtins.open", side_effect=AssertionError("host filesystem access")):
            self.assertEqual(self.project.tree("src"), ("src/AGENTS.md", "src/math.py"))
            self.assertEqual(self.project.read("src/math.py", 2, 2), ((2, "    return a - b"),))
            self.assertEqual(self.project.symbols("src/math.py"), (("add", 1, 2),))
            self.assertEqual(self.project.search("return"), (("src/math.py", 2, "    return a - b"),))
            self.assertEqual(self.project.guidance("src/math.py"),
                             (("AGENTS.md", "Root guidance"), ("src/AGENTS.md", "Local guidance")))
            self.assertEqual(self.project.diagnostics("src/math.py"), ())

    def test_unsafe_paths_and_aliases_are_rejected(self):
        for path in ("../escape", "/etc/passwd", "src/../other", "src/.env", ".git/config",
                     "src/id_rsa", "x\\y", "src//file", "a\0b", "src/ＦＯＯ/../bar"):
            with self.subTest(path=path), self.assertRaises((ValueError, OutsideWorkspace)):
                ProjectSnapshot.create("fixture", {path: "text"})
        for files in ({"A.py": "", "a.py": ""}, {"src": "", "src/a": ""},
                      {"big": "x" * 65537}):
            with self.assertRaises(ValueError):
                ProjectSnapshot.create("fixture", files)

    def test_preview_apply_undo_and_conflict(self):
        plan = EditPlan.replace_lines(self.project, "src/math.py", 2, 2, "    return a + b\n")
        self.assertIn("+    return a + b", plan.preview(self.project))
        changed = plan.apply(self.project)
        self.assertNotEqual(changed.digest, self.project.digest)
        self.assertEqual(plan.undo(changed), self.project)
        files = dict(changed.files)
        files["src/math.py"] = "external edit"
        with self.assertRaises(EditConflict):
            plan.undo(ProjectSnapshot.create("fixture", files))
        with self.assertRaises(EditConflict):
            plan.apply(changed)
        files = dict(changed.files)
        files["tests/test_math.py"] = "unrelated"
        undone = plan.undo(ProjectSnapshot.create("fixture", files))
        self.assertEqual(undone.content("tests/test_math.py"), "unrelated")

    def test_syntax_diagnostics_and_bounded_queries(self):
        plan = EditPlan.replace_lines(self.project, "src/math.py", 2, 2, "    return (\n")
        changed = plan.apply(self.project)
        self.assertTrue(new_diagnostics(self.project, changed, "src/math.py"))
        for args in ((0, 1), (2, 1), (1, 201), ("1", 2)):
            with self.assertRaises(ValueError):
                self.project.read("src/math.py", *args)
        with self.assertRaises(ValueError):
            self.project.search("", max_hits=1)
        with self.assertRaises(ValueError):
            EditPlan.replace_lines(self.project, "src/math.py", 2, 2, "    return a - b\n")

    def test_receipts_require_real_reported_count_and_exact_tree_and_command(self):
        argv = ("python3", "-m", "unittest")
        args = dict(argv=argv, runner="isolated-test-runner", exit_code=0, tests_run=2)
        receipt = TestReceipt.from_result(self.project, **args)
        self.assertTrue(receipt.satisfies(self.project, argv))
        self.assertFalse(receipt.satisfies(self.project, ("other",)))
        changed = EditPlan.replace_lines(self.project, "src/math.py", 2, 2,
                                         "    return a + b\n").apply(self.project)
        self.assertFalse(receipt.satisfies(changed, argv))
        for update in (dict(tests_run=0), dict(skipped=1), dict(failures=1),
                       dict(errors=1), dict(timed_out=True), dict(exit_code=1),
                       dict(final_snapshot=changed)):
            with self.subTest(update=update):
                self.assertFalse(TestReceipt.from_result(self.project, **(args | update))
                                 .satisfies(self.project, argv))
        with self.assertRaises(ValueError):
            TestReceipt.from_result(self.project, **(args | dict(tests_run=True)))


if __name__ == "__main__":
    unittest.main()
