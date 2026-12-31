import errno
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flicker_chat.trusted_workspace import (
    IncompleteCheckpointReport,
    SkippedCheckpoint,
    TrustedWorkspace,
    WorkspaceConflict,
)
from flicker_chat.workspace_edits import EditPlan

CODE_ROOT = Path(__file__).resolve().parents[1]

# Child dies with os._exit(99) immediately after the named journal phase is
# durably recorded (or, for undo_ready_after_replace, immediately after the
# undo target replace). No cleanup handlers run in the child.
_CRASH_SCRIPT = r'''
import os, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from flicker_chat.trusted_workspace import TrustedWorkspace
from flicker_chat.workspace_edits import EditPlan
root, state, action, boundary = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
ws = TrustedWorkspace.bind(root, "fixture", ["src/nested/math.py"], state)
real_record = TrustedWorkspace._record
if boundary == "undo_ready_after_replace":
    real_replace = os.replace
    def replace(src, dst, **kwargs):
        result = real_replace(src, dst, **kwargs)
        if isinstance(src, str) and src.startswith(".flicker-"):
            os._exit(99)
        return result
    os.replace = replace
elif boundary == "after_final_fchmod":
    # Die after the final target-mode fchmod+fsync, before os.replace:
    # the patched replace exits before delegating for .flicker- temps.
    def replace(src, dst, **kwargs):
        if isinstance(src, str) and src.startswith(".flicker-"):
            os._exit(99)
        return real_replace(src, dst, **kwargs)
    real_replace = os.replace
    os.replace = replace
else:
    def record(self, st, token, journal):
        result = real_record(self, st, token, journal)
        if journal["phase"] == boundary:
            os._exit(99)
        return result
    TrustedWorkspace._record = record
if action == "apply":
    ws.apply(EditPlan.replace_lines(ws.load(), "src/nested/math.py", 2, 2, "    return a + b\n"))
else:
    ws.undo(sys.argv[6])
print("child completed without dying")
'''

# Fresh-process recovery through public APIs only. Discovers the token via
# incomplete_checkpoints(), tries preview_undo, then undo.
_RECOVERY_SCRIPT = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from flicker_chat.trusted_workspace import TrustedWorkspace, WorkspaceConflict
root, state = Path(sys.argv[2]), Path(sys.argv[3])
target = root / "src" / "nested" / "math.py"
ws = TrustedWorkspace.bind(root, "fixture", ["src/nested/math.py"], state)
report = ws.incomplete_checkpoints()
result = {"tokens": list(report.tokens),
          "skipped": [{"name": s.name, "reason": s.reason} for s in report.skipped],
          "preview": "absent",
          "undo": "absent", "content": target.read_text(),
          "mode": oct(target.stat().st_mode & 0o777)}
if result["tokens"]:
    token = result["tokens"][0]
    try:
        ws.preview_undo(token); result["preview"] = "ok"
    except WorkspaceConflict:
        result["preview"] = "refused"
    try:
        ws.undo(token); result["undo"] = "ok"
    except WorkspaceConflict:
        result["undo"] = "refused"
    result["content"] = target.read_text()
    result["mode"] = oct(target.stat().st_mode & 0o777)
    result["tokens_after"] = list(ws.incomplete_checkpoints().tokens)
print(json.dumps(result))
'''


class TrustedWorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = temp / "repo"
        self.state = temp / "private"
        (self.root / "src" / "nested").mkdir(parents=True)
        self.state.mkdir(mode=0o700)
        self.path = self.root / "src" / "nested" / "math.py"
        self.original = "def add(a, b):\n    return a - b\n"
        self.path.write_text(self.original)
        self.path.chmod(0o640)
        (self.root / "unselected.txt").write_text("private")
        self.paths = ["src/nested/math.py"]

    def bind(self):
        return TrustedWorkspace.bind(self.root, "fixture", self.paths, self.state)

    def plan(self, workspace):
        return EditPlan.replace_lines(workspace.load(), self.paths[0], 2, 2, "    return a + b\n")

    def file_state(self):
        data = self.path.read_bytes()
        return data, hashlib.sha256(data).hexdigest(), stat.S_IMODE(self.path.stat().st_mode)

    def original_state(self):
        return self.original.encode(), hashlib.sha256(self.original.encode()).hexdigest(), 0o640

    def journal(self, token=None):
        files = sorted(self.state.glob("*.json")) if token is None else [self.state / (token + ".json")]
        self.assertEqual(len(files), 1, files)
        return json.loads(files[0].read_text())

    def write_journal(self, data, token):
        path = self.state / (token + ".json")
        path.write_text(json.dumps(data))
        path.chmod(0o600)

    def parent_names(self):
        return sorted(p.name for p in self.path.parent.iterdir())

    def orphan_temps(self):
        return sorted(p for p in self.path.parent.iterdir()
                      if p.name.startswith(".flicker-"))

    def assert_orphan(self, expected_content, expected_mode):
        orphans = self.orphan_temps()
        self.assertEqual(len(orphans), 1, orphans)
        self.assertEqual(orphans[0].read_bytes(), expected_content)
        self.assertEqual(stat.S_IMODE(orphans[0].stat().st_mode), expected_mode)
        return orphans

    def run_script(self, script, name, *args):
        script_path = self.root.parent / name
        script_path.write_text(script)
        return subprocess.run(
            [sys.executable, "-B", str(script_path), str(CODE_ROOT),
             str(self.root), str(self.state), *args],
            capture_output=True, text=True, timeout=15, cwd=str(self.root.parent))

    def crash_apply(self, boundary):
        result = self.run_script(_CRASH_SCRIPT, "crash_child.py", "apply", boundary)
        self.assertEqual(result.returncode, 99, result.stderr)
        return result

    def crash_undo(self, token, boundary):
        result = self.run_script(_CRASH_SCRIPT, "crash_child.py", "undo", boundary, token)
        self.assertEqual(result.returncode, 99, result.stderr)
        return result

    def recover_fresh(self):
        result = self.run_script(_RECOVERY_SCRIPT, "recovery_child.py")
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_real_nested_edit_preview_restart_and_undo(self):
        with patch("os.scandir", side_effect=AssertionError("implicit scan")):
            workspace = self.bind()
            plan = self.plan(workspace)
            applied = workspace.apply(plan)
            self.assertIn("return a + b", self.path.read_text())
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o640)
            rebound = self.bind()
            inverse = rebound.preview_undo(applied.checkpoint)
            self.assertIn("+    return a - b", inverse.preview(rebound.load()))
            self.assertEqual(rebound.undo(applied.checkpoint).content(self.paths[0]), self.original)
            self.assertEqual(self.path.read_text(), self.original)
            self.assertEqual((self.root / "unselected.txt").read_text(), "private")

    def test_external_edit_and_replacement_conflict(self):
        workspace = self.bind()
        plan = self.plan(workspace)
        applied = workspace.apply(plan)
        self.path.write_text("external edit\n")
        for action in (workspace.preview_undo, workspace.undo):
            with self.assertRaises(WorkspaceConflict):
                action(applied.checkpoint)
        self.assertEqual(self.path.read_text(), "external edit\n")
        with self.assertRaises(WorkspaceConflict):
            workspace.apply(plan)

    def test_symlink_hardlink_and_directory_replacement_refused(self):
        workspace = self.bind()
        original_file = self.root / "other"
        os.link(self.path, original_file)
        with self.assertRaises(WorkspaceConflict):
            workspace.load()
        original_file.unlink()
        self.path.unlink()
        self.path.symlink_to(self.root / "unselected.txt")
        with self.assertRaises(WorkspaceConflict):
            workspace.load()
        self.path.unlink()
        self.path.write_text(self.original)
        nested = self.path.parent
        nested.rename(nested.with_name("moved"))
        nested.symlink_to(nested.with_name("moved"), target_is_directory=True)
        with self.assertRaises(WorkspaceConflict):
            workspace.load()

    def test_root_identity_and_checkpoint_directory_are_bound(self):
        workspace = self.bind()
        self.root.rename(self.root.with_name("old"))
        (self.root / "src" / "nested").mkdir(parents=True)
        self.path.write_text(self.original)
        with self.assertRaises(WorkspaceConflict):
            workspace.load()
        with self.assertRaises(WorkspaceConflict):
            TrustedWorkspace.bind(self.root, "fixture", self.paths, self.root)
        self.state.chmod(0o755)
        with self.assertRaises(WorkspaceConflict):
            self.bind()

    def test_failure_after_replace_rolls_back_exact_original(self):
        workspace = self.bind()
        plan = self.plan(workspace)
        record = TrustedWorkspace._record
        def fail_applied(instance, state, token, journal):
            if journal["phase"] == "applied":
                raise OSError("synthetic journal failure")
            return record(instance, state, token, journal)
        with patch.object(TrustedWorkspace, "_record", fail_applied):
            with self.assertRaises(OSError):
                workspace.apply(plan)
        self.assertEqual(self.path.read_text(), self.original)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o640)

    def test_successful_commit_control_from_baseline(self):
        workspace = self.bind()
        before_ino = self.path.stat().st_ino
        applied = workspace.apply(self.plan(workspace))
        data, digest, mode = self.file_state()
        self.assertIn(b"return a + b", data)
        self.assertEqual(mode, 0o640)
        self.assertNotEqual(self.path.stat().st_ino, before_ino)
        journal = self.journal(applied.checkpoint)
        self.assertEqual(journal["phase"], "applied")
        self.assertEqual(journal["original_hash"],
                         hashlib.sha256(self.original.encode()).hexdigest())
        self.assertEqual(journal["post_hash"], digest)
        self.assertEqual(workspace.incomplete_checkpoints(), IncompleteCheckpointReport((applied.checkpoint,), ()))
        self.assertEqual(workspace.undo(applied.checkpoint).content(self.paths[0]), self.original)
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(workspace.incomplete_checkpoints(), IncompleteCheckpointReport((), ()))
        self.assertEqual(self.journal(applied.checkpoint)["phase"], "undone")
        # Undo is idempotent once the restored post-state matches.
        self.assertEqual(workspace.undo(applied.checkpoint).content(self.paths[0]), self.original)

    def _record_failing(self, phases):
        real = TrustedWorkspace._record
        def fail(instance, state, token, journal):
            if journal["phase"] in phases:
                raise OSError("synthetic journal failure")
            return real(instance, state, token, journal)
        return fail

    def test_record_failure_at_prepared_leaves_original_and_no_journal(self):
        workspace = self.bind()
        before_ino = self.path.stat().st_ino
        with patch.object(TrustedWorkspace, "_record", self._record_failing({"prepared"})):
            with self.assertRaises(OSError):
                workspace.apply(self.plan(workspace))
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(self.path.stat().st_ino, before_ino)
        self.assertEqual(list(self.state.glob("*.json")), [])
        self.assertEqual(workspace.incomplete_checkpoints(), IncompleteCheckpointReport((), ()))

    def test_record_failure_at_ready_rolls_back_exact_original(self):
        workspace = self.bind()
        before_ino = self.path.stat().st_ino
        with patch.object(TrustedWorkspace, "_record", self._record_failing({"ready"})):
            with self.assertRaises(OSError):
                workspace.apply(self.plan(workspace))
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(self.path.stat().st_ino, before_ino)
        self.assertEqual(self.journal()["phase"], "undone")
        self.assertEqual(workspace.incomplete_checkpoints(), IncompleteCheckpointReport((), ()))
        self.assertEqual(self.parent_names(), ["math.py"])

    def test_target_replace_failure_refuses_and_marks_undone(self):
        workspace = self.bind()
        before_ino = self.path.stat().st_ino
        real_replace = os.replace
        def fail_target(src, dst, **kwargs):
            if isinstance(src, str) and src.startswith(".flicker-"):
                raise OSError("synthetic replace failure")
            return real_replace(src, dst, **kwargs)
        with patch("os.replace", fail_target):
            with self.assertRaises(OSError):
                workspace.apply(self.plan(workspace))
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(self.path.stat().st_ino, before_ino)
        self.assertEqual(self.journal()["phase"], "undone")
        self.assertEqual(self.parent_names(), ["math.py"])

    def _fsync_failing_at(self, call_number):
        real_fsync = os.fsync
        calls = []
        def fail(fd):
            calls.append(fd)
            if len(calls) == call_number:
                raise OSError("synthetic fsync failure")
            return real_fsync(fd)
        return fail

    def test_fsync_failure_before_replace_rolls_back_exact_original(self):
        # fsync sequence in apply: 1 journal file, 2 checkpoint dir,
        # 3 replacement temp file (0o600 stage), 4-5 ready journal,
        # 6 final-mode temp fsync, 7 parent dir, 8-9 applied journal.
        # Fail #3: target not yet replaced.
        workspace = self.bind()
        before_ino = self.path.stat().st_ino
        with patch("os.fsync", self._fsync_failing_at(3)):
            with self.assertRaises(OSError):
                workspace.apply(self.plan(workspace))
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(self.path.stat().st_ino, before_ino)
        self.assertEqual(self.journal()["phase"], "undone")
        self.assertEqual(self.parent_names(), ["math.py"])

    def test_fsync_failure_after_replace_rolls_back_to_original(self):
        # Fail #7 (parent directory fsync after the target os.replace):
        # replacement already happened, so rollback must restore bytes,
        # hash and mode (the inode necessarily differs after two replaces).
        workspace = self.bind()
        with patch("os.fsync", self._fsync_failing_at(7)):
            with self.assertRaises(OSError):
                workspace.apply(self.plan(workspace))
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(self.journal()["phase"], "undone")
        self.assertEqual(self.parent_names(), ["math.py"])

    def test_fsync_failure_at_final_mode_before_replace_no_orphan(self):
        # Fail #6: the fsync between final fchmod and os.replace. Target
        # not yet replaced; rollback marks undone and finally unlinks the
        # staged temp, so no orphan remains in this non-death failure.
        workspace = self.bind()
        before_ino = self.path.stat().st_ino
        with patch("os.fsync", self._fsync_failing_at(6)):
            with self.assertRaises(OSError):
                workspace.apply(self.plan(workspace))
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(self.path.stat().st_ino, before_ino)
        self.assertEqual(self.journal()["phase"], "undone")
        self.assertEqual(self.parent_names(), ["math.py"])

    def test_journal_replace_failure_after_replace_rolls_back(self):
        # Journal os.replace calls in apply: 1 prepared, 2 ready,
        # 3 applied. Fail #3: target already replaced.
        workspace = self.bind()
        real_replace = os.replace
        journal_replaces = []
        def fail_third(src, dst, **kwargs):
            if isinstance(src, str) and src.startswith(".journal-"):
                journal_replaces.append(src)
                if len(journal_replaces) == 3:
                    raise OSError("synthetic journal replace failure")
            return real_replace(src, dst, **kwargs)
        with patch("os.replace", fail_third):
            with self.assertRaises(OSError):
                workspace.apply(self.plan(workspace))
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(self.journal()["phase"], "undone")
        self.assertEqual([n for n in self.parent_names() if n.startswith(".flicker-")], [])
        self.assertEqual([p.name for p in self.state.iterdir() if p.name.startswith(".journal-")], [])

    def test_rollback_record_failure_leaves_recoverable_ready_checkpoint(self):
        # Applied record fails, then the rollback's undo_ready record also
        # fails: post-state stays on disk under a "ready" journal that a
        # fresh binding can discover and undo.
        workspace = self.bind()
        with patch.object(TrustedWorkspace, "_record",
                          self._record_failing({"applied", "undo_ready"})):
            with self.assertRaises(OSError):
                workspace.apply(self.plan(workspace))
        self.assertIn(b"return a + b", self.path.read_bytes())
        self.assertEqual(self.journal()["phase"], "ready")
        report = workspace.incomplete_checkpoints()
        self.assertEqual(len(report.tokens), 1)
        self.assertEqual(report.skipped, ())
        workspace.preview_undo(report.tokens[0])
        self.assertEqual(workspace.undo(report.tokens[0]).content(self.paths[0]), self.original)
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(workspace.incomplete_checkpoints(), IncompleteCheckpointReport((), ()))

    def test_external_modification_between_ready_and_replace_refused(self):
        # External (noncooperating) writer changes the target after the
        # ready journal is recorded but before the recheck/replace.
        workspace = self.bind()
        real = TrustedWorkspace._record
        def mutate_after_ready(instance, state, token, journal):
            result = real(instance, state, token, journal)
            if journal["phase"] == "ready":
                self.path.write_text("external edit\n")
            return result
        with patch.object(TrustedWorkspace, "_record", mutate_after_ready):
            with self.assertRaises(WorkspaceConflict):
                workspace.apply(self.plan(workspace))
        external = self.path.read_bytes()
        self.assertEqual(external, b"external edit\n")
        # The journal stays ready/incomplete and both recovery APIs refuse
        # without touching the external bytes.
        self.assertEqual(self.journal()["phase"], "ready")
        token = list(self.state.glob("*.json"))[0].stem
        self.assertEqual(workspace.incomplete_checkpoints(), IncompleteCheckpointReport((token,), ()))
        for action in (workspace.preview_undo, workspace.undo):
            with self.assertRaises(WorkspaceConflict):
                action(token)
        self.assertEqual(self.path.read_bytes(), external)
        self.assertEqual(self.parent_names(), ["math.py"])

    def test_preview_then_external_change_blocks_undo(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        workspace.preview_undo(applied.checkpoint)
        self.path.write_text("external edit\n")
        with self.assertRaises(WorkspaceConflict):
            workspace.undo(applied.checkpoint)
        self.assertEqual(self.path.read_text(), "external edit\n")

    def test_truncated_journal_refused_without_mutation(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        post_state = self.file_state()
        path = self.state / (applied.checkpoint + ".json")
        raw = path.read_bytes()
        path.write_bytes(raw[:len(raw) // 2])
        path.chmod(0o600)
        for action in (workspace.preview_undo, workspace.undo):
            with self.assertRaises(WorkspaceConflict):
                action(applied.checkpoint)
        self.assertEqual(self.file_state(), post_state)

    def test_invalid_phase_journal_refused_without_mutation(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        post_state = self.file_state()
        valid = self.journal(applied.checkpoint)
        for phase in ("bogus", "appliedd", "", 123, None):
            with self.subTest(phase=phase):
                mutated = dict(valid, phase=phase)
                self.write_journal(mutated, applied.checkpoint)
                for action in (workspace.preview_undo, workspace.undo):
                    with self.assertRaises(WorkspaceConflict):
                        action(applied.checkpoint)
                self.assertEqual(self.file_state(), post_state)

    def test_journal_wrong_field_types_refused_without_mutation(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        post_state = self.file_state()
        valid = self.journal(applied.checkpoint)
        mutations = {
            "original int": dict(valid, original=123),
            "post_hash int": dict(valid, post_hash=123),
            "original_state short": dict(valid, original_state=valid["original_state"][:2]),
            "original_state mode str": dict(
                valid, original_state=[valid["original_state"][0], "640", valid["original_state"][2]]),
            "original_state identity str": dict(
                valid, original_state=["identity", valid["original_state"][1], valid["original_state"][2]]),
            "post_identity str": dict(valid, post_identity="identity"),
            "missing phase": {k: v for k, v in valid.items() if k != "phase"},
            "missing original_state": {k: v for k, v in valid.items() if k != "original_state"},
        }
        for label, mutated in mutations.items():
            with self.subTest(label=label):
                self.write_journal(mutated, applied.checkpoint)
                for action in (workspace.preview_undo, workspace.undo):
                    with self.assertRaises(WorkspaceConflict):
                        action(applied.checkpoint)
                self.assertEqual(self.file_state(), post_state)

    def test_missing_symlink_and_foreign_journal_refused(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        post_state = self.file_state()
        for action in (workspace.preview_undo, workspace.undo):
            with self.assertRaises(WorkspaceConflict):
                action("0" * 32)
        other = TrustedWorkspace.bind(self.root, "other-project", self.paths, self.state)
        for action in (other.preview_undo, other.undo):
            with self.assertRaises(WorkspaceConflict):
                action(applied.checkpoint)
        self.assertEqual(self.file_state(), post_state)
        # A symlink journal (even to a valid copy) is refused specifically.
        journal_path = self.state / (applied.checkpoint + ".json")
        target = self.state / "copy.json"
        target.write_bytes(journal_path.read_bytes())
        target.chmod(0o600)
        journal_path.unlink()
        journal_path.symlink_to(target)
        for action in (workspace.preview_undo, workspace.undo):
            with self.assertRaises(WorkspaceConflict):
                action(applied.checkpoint)
        self.assertEqual(self.file_state(), post_state)

    def test_deleted_target_refused_without_recreation(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        self.path.unlink()
        for action in (workspace.preview_undo, workspace.undo):
            with self.assertRaises(WorkspaceConflict):
                action(applied.checkpoint)
        self.assertFalse(self.path.exists())

    def test_incomplete_listing_is_readonly_and_reports_skipped(self):
        workspace = self.bind()
        # Read-only: listing a fresh binding creates nothing in the
        # checkpoint directory (not even the cooperative lock file).
        self.assertEqual(workspace.incomplete_checkpoints(), IncompleteCheckpointReport((), ()))
        self.assertEqual(list(self.state.iterdir()), [])
        applied = workspace.apply(self.plan(workspace))
        corrupt = self.state / ("f" * 32 + ".json")
        corrupt.write_text("not json")
        corrupt.chmod(0o600)
        (self.state / "notes.txt").write_text("unrelated")
        journal_before = (self.state / (applied.checkpoint + ".json")).read_bytes()
        post_state = self.file_state()
        self.assertEqual(
            workspace.incomplete_checkpoints(),
            IncompleteCheckpointReport(
                (applied.checkpoint,),
                (SkippedCheckpoint("f" * 32 + ".json", "corrupt"),)))
        self.assertEqual((self.state / (applied.checkpoint + ".json")).read_bytes(), journal_before)
        self.assertEqual(self.file_state(), post_state)

    def test_listing_lone_corrupt_truncated_is_unknown_not_clean(self):
        workspace = self.bind()
        token = "a" * 32
        path = self.state / (token + ".json")
        path.write_text('{"phase": "ready", "orig')
        path.chmod(0o600)
        report = workspace.incomplete_checkpoints()
        self.assertEqual(report, IncompleteCheckpointReport(
            (), (SkippedCheckpoint(token + ".json", "corrupt"),)))
        # Skipped reports carry name/reason only, never journal contents.
        self.assertNotIn("orig", report.skipped[0].name)

    def test_listing_unsafe_symlink_not_followed(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        valid_bytes = (self.state / (applied.checkpoint + ".json")).read_bytes()
        target = self.state / "elsewhere.json"
        target.write_bytes(valid_bytes)
        target.chmod(0o600)
        link_token = "b" * 32
        link = self.state / (link_token + ".json")
        link.symlink_to(target)
        report = workspace.incomplete_checkpoints()
        self.assertEqual(report.tokens, (applied.checkpoint,))
        self.assertEqual(report.skipped, (SkippedCheckpoint(link_token + ".json", "unsafe"),))
        # The symlink target was not followed as a token for the link name.
        self.assertNotIn(link_token, report.tokens)

    def test_listing_foreign_journal(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        foreign = dict(self.journal(applied.checkpoint), project="other-project")
        self.write_journal(foreign, "c" * 32)
        report = workspace.incomplete_checkpoints()
        self.assertEqual(report.tokens, (applied.checkpoint,))
        self.assertEqual(report.skipped, (SkippedCheckpoint("c" * 32 + ".json", "foreign"),))

    def test_listing_invalid_unicode_original_is_corrupt_and_valid_still_listed(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        valid = self.journal(applied.checkpoint)
        bad_token = "a" * 32
        bad = dict(valid, original=valid["original"] + "\ud800")
        bad_path = self.state / (bad_token + ".json")
        bad_raw = json.dumps(bad, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        self.assertIn(b"\\ud800", bad_raw)
        self.assertEqual(json.loads(bad_raw)["original"], bad["original"])
        bad_path.write_bytes(bad_raw)
        bad_path.chmod(0o600)

        def snapshot():
            return {
                p.name: (p.read_bytes(), hashlib.sha256(p.read_bytes()).hexdigest(),
                         stat.S_IMODE(p.stat().st_mode))
                for p in sorted(self.state.iterdir()) if p.is_file()
            }

        before = snapshot()
        post_state = self.file_state()
        report = workspace.incomplete_checkpoints()
        self.assertEqual(
            report,
            IncompleteCheckpointReport(
                (applied.checkpoint,),
                (SkippedCheckpoint(bad_token + ".json", "corrupt"),)))
        self.assertEqual(snapshot(), before)
        self.assertEqual(self.file_state(), post_state)

    def test_listing_unreadable_entry(self):
        workspace = self.bind()
        token = "d" * 32
        path = self.state / (token + ".json")
        path.write_text("{}")
        path.chmod(0o000)
        try:
            report = workspace.incomplete_checkpoints()
        finally:
            path.chmod(0o600)
        self.assertEqual(report, IncompleteCheckpointReport(
            (), (SkippedCheckpoint(token + ".json", "unreadable"),)))

    def test_listing_ordering_deterministic_and_undone_omitted(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        # Two skipped entries created in reverse name order.
        for token, text in (("f" * 32, "bad"), ("a" * 32, "bad")):
            entry = self.state / (token + ".json")
            entry.write_text(text)
            entry.chmod(0o600)
        report = workspace.incomplete_checkpoints()
        self.assertEqual(report.tokens, (applied.checkpoint,))
        self.assertEqual([s.name for s in report.skipped],
                         ["a" * 32 + ".json", "f" * 32 + ".json"])
        # Undone valid journals are omitted from both collections.
        workspace.undo(applied.checkpoint)
        report = workspace.incomplete_checkpoints()
        self.assertEqual(report.tokens, ())
        self.assertEqual([s.name for s in report.skipped],
                         ["a" * 32 + ".json", "f" * 32 + ".json"])

    def test_listing_root_enumeration_failure_raises(self):
        workspace = self.bind()
        with patch("os.listdir", side_effect=OSError(errno.EIO, "synthetic enum failure")):
            with self.assertRaises(OSError) as caught:
                workspace.incomplete_checkpoints()
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertNotIsInstance(caught.exception, WorkspaceConflict)

    def test_child_death_at_prepared_recovers_as_noop_undo(self):
        before_ino = self.path.stat().st_ino
        self.crash_apply("prepared")
        self.assertEqual(self.journal()["phase"], "prepared")
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(self.path.stat().st_ino, before_ino)
        self.assertEqual(self.parent_names(), ["math.py"])
        recovered = self.recover_fresh()
        self.assertEqual(len(recovered["tokens"]), 1)
        self.assertEqual(recovered["preview"], "refused")
        self.assertEqual(recovered["undo"], "ok")
        self.assertEqual(recovered["content"], self.original)
        self.assertEqual(recovered["tokens_after"], [])
        self.assertEqual(self.journal()["phase"], "undone")

    def test_child_death_at_ready_leaves_original_and_orphan_temp(self):
        self.crash_apply("ready")
        self.assertEqual(self.journal()["phase"], "ready")
        self.assertEqual(self.file_state(), self.original_state())
        # Staged temp was 0o600 through the ready journal (target is
        # 0o640): exact candidate contents at exact 0o600. Recovery
        # cannot know its name, so it remains as an orphan.
        candidate = self.original.replace("a - b", "a + b").encode()
        orphans = self.assert_orphan(candidate, 0o600)
        recovered = self.recover_fresh()
        self.assertEqual(recovered["preview"], "refused")
        self.assertEqual(recovered["undo"], "ok")
        self.assertEqual(recovered["content"], self.original)
        self.assertEqual(recovered["tokens_after"], [])
        self.assertEqual(self.orphan_temps(), orphans)

    def test_child_death_at_applied_recovers_via_fresh_preview_and_undo(self):
        self.crash_apply("applied")
        self.assertEqual(self.journal()["phase"], "applied")
        self.assertIn(b"return a + b", self.path.read_bytes())
        self.assertEqual(self.parent_names(), ["math.py"])
        recovered = self.recover_fresh()
        self.assertEqual(len(recovered["tokens"]), 1)
        self.assertEqual(recovered["preview"], "ok")
        self.assertEqual(recovered["undo"], "ok")
        self.assertEqual(recovered["content"], self.original)
        self.assertEqual(recovered["mode"], "0o640")
        self.assertEqual(recovered["tokens_after"], [])
        self.assertEqual(self.file_state(), self.original_state())

    def test_child_death_at_undo_ready_before_replace_recovers(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        self.crash_undo(applied.checkpoint, "undo_ready")
        journal = self.journal(applied.checkpoint)
        self.assertEqual(journal["phase"], "undo_ready")
        self.assertIn("undo_identity", journal)
        self.assertIn(b"return a + b", self.path.read_bytes())
        # Undo temp staged at exact 0o600 through undo_ready, with the
        # exact original contents that recovery will install.
        self.assert_orphan(self.original.encode(), 0o600)
        recovered = self.recover_fresh()
        self.assertEqual(recovered["tokens"], [applied.checkpoint])
        self.assertEqual(recovered["preview"], "ok")
        self.assertEqual(recovered["undo"], "ok")
        self.assertEqual(recovered["content"], self.original)
        self.assertEqual(recovered["tokens_after"], [])

    def test_child_death_at_undo_ready_after_replace_recovers(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        self.crash_undo(applied.checkpoint, "undo_ready_after_replace")
        journal = self.journal(applied.checkpoint)
        self.assertEqual(journal["phase"], "undo_ready")
        # Replace already happened: file is the restored original under
        # the recorded undo identity, but the journal never reached undone.
        self.assertEqual(self.file_state(), self.original_state())
        self.assertEqual(self.parent_names(), ["math.py"])
        recovered = self.recover_fresh()
        self.assertEqual(recovered["tokens"], [applied.checkpoint])
        self.assertEqual(recovered["preview"], "refused")
        self.assertEqual(recovered["undo"], "ok")
        self.assertEqual(recovered["content"], self.original)
        self.assertEqual(recovered["tokens_after"], [])
        self.assertEqual(self.journal(applied.checkpoint)["phase"], "undone")

    def test_child_death_at_ready_executable_target_orphan_0600(self):
        self.path.chmod(0o755)
        self.crash_apply("ready")
        self.assertEqual(self.journal()["phase"], "ready")
        candidate = self.original.replace("a - b", "a + b").encode()
        self.assert_orphan(candidate, 0o600)
        data, digest, mode = self.file_state()
        self.assertEqual((data, mode), (self.original.encode(), 0o755))
        recovered = self.recover_fresh()
        self.assertEqual(recovered["undo"], "ok")
        self.assertEqual(recovered["content"], self.original)
        self.assertEqual(recovered["mode"], "0o755")
        self.assertEqual(self.file_state()[2], 0o755)

    def test_child_death_at_undo_ready_executable_orphan_0600(self):
        self.path.chmod(0o755)
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        data, _digest, mode = self.file_state()
        self.assertIn(b"return a + b", data)
        self.assertEqual(mode, 0o755)  # successful apply final mode
        self.crash_undo(applied.checkpoint, "undo_ready")
        self.assertEqual(self.journal(applied.checkpoint)["phase"], "undo_ready")
        self.assert_orphan(self.original.encode(), 0o600)
        recovered = self.recover_fresh()
        self.assertEqual(recovered["preview"], "ok")
        self.assertEqual(recovered["undo"], "ok")
        self.assertEqual(recovered["content"], self.original)
        self.assertEqual(recovered["mode"], "0o755")  # successful undo final mode
        self.assertEqual(self.file_state(),
                         (self.original.encode(),
                          hashlib.sha256(self.original.encode()).hexdigest(), 0o755))

    def test_successful_executable_apply_and_undo_modes(self):
        self.path.chmod(0o755)
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        data, digest, mode = self.file_state()
        self.assertEqual(data, self.original.replace("a - b", "a + b").encode())
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        self.assertEqual(mode, 0o755)
        self.assertEqual(self.orphan_temps(), [])
        workspace.undo(applied.checkpoint)
        self.assertEqual(self.file_state(),
                         (self.original.encode(),
                          hashlib.sha256(self.original.encode()).hexdigest(), 0o755))
        self.assertEqual(self.orphan_temps(), [])

    def test_child_death_after_final_fchmod_apply_target_mode_orphan(self):
        # Residual window: death after final fchmod, before replace,
        # leaves a target-mode (0o640) orphan with candidate contents.
        # Recovery completes the journal but does not clean the orphan.
        self.crash_apply("after_final_fchmod")
        self.assertEqual(self.journal()["phase"], "ready")
        self.assertEqual(self.file_state(), self.original_state())
        candidate = self.original.replace("a - b", "a + b").encode()
        orphans = self.assert_orphan(candidate, 0o640)
        recovered = self.recover_fresh()
        self.assertEqual(recovered["preview"], "refused")
        self.assertEqual(recovered["undo"], "ok")
        self.assertEqual(recovered["content"], self.original)
        self.assertEqual(recovered["tokens_after"], [])
        self.assertEqual(self.orphan_temps(), orphans)
        self.assertEqual(stat.S_IMODE(orphans[0].stat().st_mode), 0o640)

    def test_child_death_after_final_fchmod_undo_target_mode_orphan(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        self.crash_undo(applied.checkpoint, "after_final_fchmod")
        self.assertEqual(self.journal(applied.checkpoint)["phase"], "undo_ready")
        self.assertIn(b"return a + b", self.path.read_bytes())
        orphans = self.assert_orphan(self.original.encode(), 0o640)
        recovered = self.recover_fresh()
        self.assertEqual(recovered["tokens"], [applied.checkpoint])
        self.assertEqual(recovered["preview"], "ok")
        self.assertEqual(recovered["undo"], "ok")
        self.assertEqual(recovered["content"], self.original)
        self.assertEqual(recovered["mode"], "0o640")
        self.assertEqual(self.orphan_temps(), orphans)

    def test_raw_oserror_dup_preserved_no_mutation(self):
        workspace = self.bind()
        post = self.file_state()
        with patch("os.dup", side_effect=OSError(errno.EIO, "synthetic dup failure")):
            with self.assertRaises(OSError) as caught:
                workspace.load()
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertNotIsInstance(caught.exception, WorkspaceConflict)
        self.assertEqual(self.file_state(), post)

    def test_raw_oserror_flock_preserved_no_mutation(self):
        import fcntl
        workspace = self.bind()
        post = self.file_state()
        with patch.object(fcntl, "flock",
                          side_effect=OSError(errno.EIO, "synthetic flock failure")):
            with self.assertRaises(OSError) as caught:
                workspace.apply(self.plan(workspace))
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertNotIsInstance(caught.exception, WorkspaceConflict)
        self.assertEqual(self.file_state(), post)
        self.assertEqual(list(self.state.glob("*.json")), [])

    def test_raw_oserror_journal_fstat_preserved_no_mutation(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        post = self.file_state()
        real_fstat = os.fstat
        def failing_fstat(fd):
            info = real_fstat(fd)
            # Journals are the only large regular files fstat-ed here.
            if stat.S_ISREG(info.st_mode) and info.st_size > 200:
                raise OSError(errno.EIO, "synthetic journal fstat failure")
            return info
        with patch("os.fstat", side_effect=failing_fstat):
            with self.assertRaises(OSError) as caught:
                workspace.preview_undo(applied.checkpoint)
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertNotIsInstance(caught.exception, WorkspaceConflict)
        self.assertEqual(self.file_state(), post)

    def test_raw_oserror_journal_read_preserved_no_mutation(self):
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        post = self.file_state()
        real_read = os.read
        real_fstat = os.fstat
        def failing_read(fd, count):
            info = real_fstat(fd)
            if stat.S_ISREG(info.st_mode) and info.st_size > 200:
                raise OSError(errno.EIO, "synthetic journal read failure")
            return real_read(fd, count)
        with patch("os.read", side_effect=failing_read):
            with self.assertRaises(OSError) as caught:
                workspace.preview_undo(applied.checkpoint)
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertNotIsInstance(caught.exception, WorkspaceConflict)
        self.assertEqual(self.file_state(), post)

    def test_corrupt_journal_is_workspace_conflict_not_raw(self):
        # Contrast with raw-syscall preservation: truncation/corruption
        # remains WorkspaceConflict (existing truncated test covers
        # preview/undo; here the listing classification agrees).
        workspace = self.bind()
        applied = workspace.apply(self.plan(workspace))
        post = self.file_state()
        path = self.state / (applied.checkpoint + ".json")
        raw = path.read_bytes()
        path.write_bytes(raw[: len(raw) // 2])
        path.chmod(0o600)
        with self.assertRaises(WorkspaceConflict):
            workspace.preview_undo(applied.checkpoint)
        self.assertEqual(self.file_state(), post)
        report = workspace.incomplete_checkpoints()
        self.assertEqual(report.skipped,
                         (SkippedCheckpoint(applied.checkpoint + ".json", "corrupt"),))

    def test_unsafe_paths_noop_and_home_root_refused(self):
        for path in ("../escape", "/etc/passwd", ".env", ".git/config", ".ssh/key", "src//file"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                TrustedWorkspace.bind(self.root, "fixture", [path], self.state)
        with self.assertRaises(WorkspaceConflict):
            TrustedWorkspace.bind(Path.home().resolve(), "fixture", self.paths, self.state)
        workspace = self.bind()
        base = workspace.load()
        noop = EditPlan("fixture", base.digest, self.paths[0], self.original, self.original)
        with self.assertRaises(WorkspaceConflict):
            workspace.apply(noop)


if __name__ == "__main__":
    unittest.main()
