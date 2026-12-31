import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from flicker_chat import project_store as store
from flicker_chat.projects import ProjectSnapshot
from flicker_chat.workspace_edits import EditPlan


class ProjectStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "workspace.sqlite3"
        self.files = {"src/nested/math.py": "def add(a, b):\n    return a - b\n",
                      "AGENTS.md": "Synthetic guidance"}
        with closing(self.connect()) as db:
            store.install(db)
            self.base = store.create(db, "fixture", self.files)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def plan(self):
        return EditPlan.replace_lines(self.base, "src/nested/math.py", 2, 2, "    return a + b\n")

    def test_restart_nested_edit_undo_and_aba_fencing(self):
        with closing(self.connect()) as db:
            store.install(db)
            changed = store.apply(db, "fixture", self.plan(), expected_revision=0)
            self.assertEqual(store.revision(db, "fixture"), 1)
        with closing(self.connect()) as db:
            self.assertEqual(store.load(db, "fixture"), changed)
            restored = store.undo(db, "fixture", changed.digest, expected_revision=1)
            self.assertEqual(restored, self.base)
            self.assertEqual(store.revision(db, "fixture"), 2)
            with self.assertRaises(store.StoreConflict):
                store.apply(db, "fixture", self.plan(), expected_revision=0)
            with self.assertRaises(store.StoreConflict):
                store.undo(db, "fixture", restored.digest, expected_revision=2)
            self.assertEqual(store.revision(db, "fixture"), 2)

    def test_multiple_undo_restores_previous_active_edits(self):
        with closing(self.connect()) as db:
            first = store.apply(db, "fixture", self.plan(), expected_revision=0)
            edit = EditPlan.replace_lines(first, "src/nested/math.py", 2, 2, "    return 42\n")
            second = store.apply(db, "fixture", edit, expected_revision=1)
            self.assertEqual(store.undo(db, "fixture", second.digest, expected_revision=2), first)
            self.assertEqual(store.undo(db, "fixture", first.digest, expected_revision=3), self.base)
            self.assertEqual(store.revision(db, "fixture"), 4)

    def test_racing_connections_have_exactly_one_winner(self):
        barrier = Barrier(2, timeout=5)
        def attempt():
            with closing(self.connect()) as db:
                barrier.wait()
                try:
                    store.apply(db, "fixture", self.plan(), expected_revision=0)
                    return "won"
                except store.StoreConflict:
                    return "stale"
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(attempt) for _ in range(2)]
            self.assertCountEqual([f.result(timeout=5) for f in futures], ["won", "stale"])
        with closing(self.connect()) as db:
            self.assertEqual(store.revision(db, "fixture"), 1)

    def test_interruption_between_append_and_head_rolls_back(self):
        with closing(self.connect()) as db:
            with patch.object(store, "_advance", wraps=store._advance) as advance:
                def interrupt(connection, snapshot, previous, target, operation):
                    store._append(connection, snapshot, previous + 1, target, operation)
                    raise KeyboardInterrupt()
                advance.side_effect = interrupt
                with self.assertRaises(KeyboardInterrupt):
                    store.apply(db, "fixture", self.plan(), expected_revision=0)
        with closing(self.connect()) as db:
            self.assertEqual(store.load(db, "fixture"), self.base)
            self.assertEqual(db.execute("SELECT count(*) FROM flicker_project_versions").fetchone()[0], 1)
            store.apply(db, "fixture", self.plan(), expected_revision=0)

    def test_rejects_unsafe_paths_before_any_write(self):
        paths = ["../x", "/etc/passwd", "a/../b", "./a", "a//b", "a/", "", "a\\b",
                 "a:b", "a\0b", ".env", ".env.local", ".git/config", ".ssh/id_rsa",
                 ".aws/config", ".data/chat", ".gnupg/key", "id_ed25519", "key.pem",
                 "private.key", "Safari/data", "Firefox/Profiles/x", "Microsoft/Edge/x",
                 "a/..", "a/.", "a/ b.", "a/x ", "a/\nfile", "a/\u200bfile",
                 "a/" + "x" * 256, "a/" + "x" * 4096, "a/．．/b", "a/／b",
                 "a/ＣＯＬＯＮ：x", "a/.ENV", "a/.GIT/config"]
        with closing(self.connect()) as db:
            for i, path in enumerate(paths):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    store.create(db, "bad" + str(i), {path: "synthetic"})
            self.assertEqual(db.execute("SELECT count(*) FROM flicker_project_heads").fetchone()[0], 1)

    def test_foreign_database_and_unsafe_durability_refused(self):
        other = self.root / "archive.sqlite3"
        with closing(sqlite3.connect(other)) as db:
            db.execute("CREATE TABLE archive (id INTEGER)")
            db.commit()
            with self.assertRaises(store.ProjectStoreError):
                store.install(db)
            self.assertEqual(db.execute("PRAGMA application_id").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT count(*) FROM archive").fetchone()[0], 0)
        with closing(self.connect()) as db:
            db.execute("PRAGMA synchronous=OFF")
            with self.assertRaises(store.ProjectStoreError):
                store.load(db, "fixture")
        with closing(sqlite3.connect(":memory:")) as db:
            with self.assertRaises(store.ProjectStoreError):
                store.install(db)

    def test_quota_and_undo_conflict_leave_history_intact(self):
        with closing(self.connect()) as db:
            with patch.object(store, "MAX_STORE_BYTES", 1):
                with self.assertRaises(store.ProjectStoreError):
                    store.apply(db, "fixture", self.plan(), expected_revision=0)
            self.assertEqual(store.revision(db, "fixture"), 0)
            changed = store.apply(db, "fixture", self.plan(), expected_revision=0)
            with self.assertRaises(store.StoreConflict):
                store.undo(db, "fixture", self.base.digest, expected_revision=1)
            with self.assertRaises(store.StoreConflict):
                store.undo(db, "fixture", changed.digest, expected_revision=0)
            self.assertEqual(store.load(db, "fixture"), changed)

    def test_snapshot_identity_and_corruption_fail_closed(self):
        with closing(self.connect()) as db:
            with self.assertRaises(ValueError):
                store.create(db, "other", ProjectSnapshot.create("fixture", self.files))
            db.execute("UPDATE flicker_project_versions SET content=? WHERE revision=0", (b"{}",))
            db.commit()
            with self.assertRaises(store.ProjectStoreError):
                store.load(db, "fixture")


if __name__ == "__main__":
    unittest.main()
