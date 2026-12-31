"""Headless snapshot jobs use synthetic source and temporary SQLite only."""

import io
import json
import tempfile
import unittest
from pathlib import Path

from flicker_chat import headless, memory, runs, snapshot_job as snapshot, worker


class SnapshotJobTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "synthetic.sqlite3"
        self.db = memory.connect(self.path)
        self.addCleanup(self.db.close)
        runs.install(self.db)
        self.files = {"a.py": "# private-fixture-source\ndef value():\n    return 1\n",
                      "AGENTS.md": "synthetic fixture guidance"}
        self.fields = dict(files=self.files, path="a.py", start=3, end=3,
                           replacement="    return 2  # private-fixture-replacement\n")
        self.verify = lambda: None

    def plan(self, **changes):
        return snapshot.request(self.db, dict(operation="plan", submission="fixture",
                                              **dict(self.fields, **changes)), self.verify)

    def check(self, plan, **changes):
        request = dict(operation="check", run=plan["run"], generation=plan["generation"],
                       digest=plan["digest"], **self.fields)
        request.update(changes)
        return snapshot.request(self.db, request, self.verify)

    def test_exact_round_trip_and_no_source_in_storage(self):
        plan = self.plan()
        self.assertEqual("waiting", plan["state"])
        self.assertIn("private-fixture-replacement", plan["diff"])
        self.assertEqual(["AGENTS.md"], plan["guidance_paths"])
        self.assertEqual(plan["run"], self.plan()["run"])
        public = snapshot.request(self.db, dict(operation="status", run=plan["run"]), self.verify)
        self.assertNotIn("private-fixture", json.dumps(public))
        result = self.check(plan)
        self.assertEqual("succeeded", result["state"])
        self.assertEqual("# private-fixture-source\ndef value():\n" + self.fields["replacement"], result["content"])
        self.assertTrue(result["receipts"][-1]["undo_exact"])
        self.assertEqual(0, result["receipts"][-1]["external_tests_run"])
        dump = "\n".join(self.db.iterdump())
        self.assertNotIn("private-fixture-source", dump)
        self.assertNotIn("private-fixture-replacement", dump)
        self.assertNotIn("synthetic fixture guidance", dump)
        with self.assertRaises(runs.Conflict):
            self.check(plan)

    def test_stale_digest_generation_and_snapshot_are_rejected(self):
        plan = self.plan()
        for changes in (dict(digest="0" * 64), dict(generation=plan["generation"] + 1),
                        dict(generation=True), dict(files=dict(self.files, **{"other.py": "x = 1\n"})),
                        dict(replacement="    return 3\n")):
            with self.subTest(changes=changes), self.assertRaises(runs.Conflict):
                self.check(plan, **changes)
        self.assertEqual("waiting", runs.get(self.db, plan["run"])["state"])
        self.assertEqual("succeeded", self.check(plan)["state"])

    def test_extra_missing_invalid_and_conflicting_submission(self):
        base = dict(operation="plan", submission="fixture", **self.fields)
        for request in (dict(base, command="never-run"), dict(base, start=True),
                        dict(base, path="../a.py"), dict(base, path="a.txt"),
                        dict(base, files={"a.py": "x", "A.py": "y"}),
                        dict(base, replacement=42), {k: v for k, v in base.items() if k != "end"}):
            with self.subTest(request=request), self.assertRaises((ValueError, LookupError)):
                snapshot.request(self.db, request, self.verify)
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM runs").fetchone()[0])
        plan = self.plan()
        with self.assertRaises(runs.Conflict):
            self.plan(replacement="    return 99\n")
        self.assertEqual(plan["run"], self.plan()["run"])
        with self.assertRaises(ValueError):
            snapshot.request(self.db, dict(operation="status", run=plan["run"], files=self.files), self.verify)

    def test_cancel_and_browser_rehearsal_cannot_read_snapshot(self):
        plan = self.plan()
        run = plan["run"]
        for operation in ("status", "cancel"):
            with self.subTest(operation=operation), self.assertRaises(LookupError):
                worker.request(self.db, dict(operation=operation, run=run))
        with self.assertRaises(ValueError):
            worker.request(self.db, dict(operation="plan", submission="x", **self.fields))
        self.assertEqual("cancelled", snapshot.request(self.db, dict(operation="cancel", run=run),
                                                        self.verify)["state"])
        self.assertEqual("cancelled", snapshot.request(self.db, dict(operation="status", run=run),
                                                        self.verify)["state"])
        with self.assertRaises(runs.Conflict):
            self.check(plan)

    def test_syntax_failure_returns_no_source(self):
        plan = self.plan(replacement="    return (\n")
        self.assertTrue(plan["diagnostics"])
        result = self.check(plan, replacement="    return (\n")
        self.assertEqual("failed", result["state"])
        self.assertTrue(result["diagnostics"])
        self.assertNotIn("content", result)
        self.assertGreater(result["receipts"][-1]["syntax_errors"], 0)

    def test_no_newline_and_exact_undo(self):
        from flicker_chat.projects import ProjectSnapshot
        from flicker_chat.workspace_edits import EditPlan
        files = {"a.py": "x = 1"}
        fields = dict(files=files, path="a.py", start=1, end=1, replacement="x = 2")
        plan = snapshot.request(self.db, dict(operation="plan", submission="no-newline", **fields), self.verify)
        self.assertIn("No newline at end of file", plan["diff"])
        result = snapshot.request(self.db, dict(operation="check", run=plan["run"],
            generation=plan["generation"], digest=plan["digest"], **fields), self.verify)
        self.assertEqual("x = 2", result["content"])
        base = ProjectSnapshot.create(snapshot.KIND, files)
        edit = EditPlan.replace_lines(base, "a.py", 1, 1, "x = 2")
        self.assertEqual(base, edit.undo(edit.apply(base)))

    def test_inspect_does_not_create_work(self):
        command = dict(operation="inspect", files=self.files, path="a.py",
                       pattern="**/*.py", query="return", start=2, end=3)
        output = io.StringIO()
        code = headless.execute(self.db, self.verify, source=io.BytesIO(json.dumps(command).encode()),
                                output=output)
        self.assertEqual(0, code)
        result = json.loads(output.getvalue())
        self.assertEqual(["a.py"], result["paths"])
        self.assertEqual([["value", 2, 3]], result["symbols"])
        self.assertEqual([2, "def value():"], result["lines"][0])
        self.assertEqual(["a.py", 3, "    return 1"], result["hits"][0])
        self.assertEqual("AGENTS.md", result["guidance"][0][0])
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM runs").fetchone()[0])

    def test_interrupted_between_wake_and_claim(self):
        plan = self.plan()
        row = runs.get(self.db, plan["run"])
        runs.wake(self.db, plan["run"], row["pending"], plan["digest"], "once")
        with self.assertRaises(runs.Conflict):
            self.check(plan, replacement="    return 9")
        self.assertEqual("succeeded", self.check(plan)["state"])

    def test_headless_duplicate_fields_and_oversize_are_rejected(self):
        for raw in (b'{"operation":"status","operation":"plan"}\n',
                    b'{"operation":"plan","files":{"a.py":"x","a.py":"y"}}\n', b"x" * 9217):
            output = io.StringIO()
            self.assertEqual(3, headless.execute(self.db, self.verify, source=io.BytesIO(raw), output=output))
            self.assertNotIn("private-fixture", output.getvalue())
