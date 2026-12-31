import tempfile
import unittest
from argparse import Namespace
from contextlib import closing
from pathlib import Path

from flicker_chat import memory, project_cli, project_memory, project_store


class ProjectMemoryTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.opts = Namespace(store=root / "store.sqlite3")
        result = project_cli.execute(self.opts, dict(operation="import", files={"a.py": "x = 1\n"}))
        self.project = result["project"]

    def invoke(self, op, **kw):
        return project_cli.execute(self.opts, dict(operation=op, project=self.project, **kw))

    def test_opt_in_isolation_span_staleness_and_explicit_removal(self):
        note = self.invoke("remember", revision=0, path="a.py", start=0, end=5)["id"]
        manual = self.invoke("remember", revision=0, text="Only selected on request")["id"]
        self.assertEqual(["file", "user"], [n["role"] for n in self.invoke("notes")["notes"]])
        with closing(memory.connect(self.opts.store)) as db:
            snapshot = project_store.load(db, self.project)
            self.assertEqual("fix", project_memory.pack(db, snapshot, "fix", []))
            packed = project_memory.pack(db, snapshot, "fix", [note])
            self.assertIn("x = 1", packed)
            self.assertNotIn("Only selected", packed)
            other = project_store.create(db, "other", {"a.py": "x = 1\n"})
            with self.assertRaises(LookupError):
                project_memory.pack(db, other, "fix", [note])
        plan = self.invoke("preview", path="a.py", start=1, end=1, replacement="x = 2\n")
        project_cli.execute(self.opts, plan["apply"])
        self.assertTrue(self.invoke("notes")["notes"][0]["stale"])
        with closing(memory.connect(self.opts.store)) as db:
            snapshot = project_store.load(db, self.project)
            with self.assertRaises(ValueError):
                project_memory.pack(db, snapshot, "fix", [note, manual])
        self.invoke("forget", id=note)
        self.assertEqual([manual], [n["id"] for n in self.invoke("notes")["notes"]])

    def test_bad_range_stale_revision_and_size(self):
        for fields in [dict(revision=1, text="wrong"), dict(revision=0, text="a"*2049),
                       dict(revision=0, path="a.py", start=0, end=99)]:
            with self.assertRaises(ValueError):
                self.invoke("remember", **fields)
        self.assertEqual([], self.invoke("notes")["notes"])
