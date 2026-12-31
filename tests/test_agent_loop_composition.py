"""AFK Slice 2 tests-only agent-loop composition fixture (Delphi Q2).

Composition over existing public seams only -- no production orchestrator,
no direct SQLite run-row writes, no monkeypatched durability:

* ``runs.submit/claim_next/pause/wake/finish/cancel/sweep/get/events/
  artifact/replay`` for durable lifecycle (fake clock supplied by the
  fixture; the DB is a temporary synthetic file, closed and reopened for
  the restart case).
* ``tool_loop.plan()`` with a deterministic scripted responder for the
  initial proposal (search -> read -> propose alone), bound to the
  live claim by a ``check_live`` fence like ``worker.advance``.
* ``development.repair()/run_tests()`` for the real unittest subprocess
  in a disposable snapshot copy (trusted execution, not a sandbox and
  not independent grading), with a fresh approval callback per test
  effect and a real ``ResourceWatchdog`` monitor. A focused direct
  ``development.run_tests()`` case exercises pass/fail/denied receipts
  outside ``repair()``.
* ``TrustedWorkspace.apply()`` / ``preview_undo()`` / ``undo()`` for the
  write effect, gated by a fresh approval bound to root/base/path/diff/
  candidate digest, applied only after a passed repair.

Exactly-once honesty: duplicate/stale wake and stale-finish inputs are
shown to yield one effect in this fixture (one wake winner, refused
duplicates, one apply). This fixture does NOT cover interruption
between the ``TrustedWorkspace.apply`` effect and the ``runs.finish``
durable recording, so it is not crash-safe exactly-once execution and
does not claim production durable orchestration.

Fixture-only report fields (not production statuses): the hand-built
reports for cases where no repair ran carry ``fixture_outcome``
(``workspace_drift`` / ``aborted_before_repair``) instead of a repair
status, and every fixture report's ``apply_status``
(applied/denied/not_attempted/not_needed/conflict) is fixture
vocabulary. Neither is a ``development.RepairResult.status`` value.
``repair_status`` appears only in reports built by ``_report`` from an
actual repair result, where it is that result's status. Durable run
states/reasons remain runs.py vocabulary; no durable status is
invented for a fixture outcome.

Status mapping (actual vocabularies, verified against the code at
2fed06b -- no new terminal vocabulary is invented; the specific repair
outcome is preserved in the durable ``reviewing`` artifact posted by
``runs.finish``):

development RepairResult.status / last DevelopmentResult
  passed    -> finish(verified=True) ONLY when the changed candidate was
               applied via TrustedWorkspace (apply_status="applied") or
               no change was needed ("not_needed"):
               run state succeeded / reason checks_passed.
               Passed-but-write-denied -> finish(verified=False):
               failed / verification_failed, report repair_status=
               "passed", apply_status="denied".
  failed    -> a per-receipt status only; repair() never returns it as
               terminal (it loops, then returns limit/error/stalled/
               cancelled/denied). Preserved per receipt in the artifact.
  error     -> finish(verified=False) -> failed / verification_failed;
               report repair_status="error" plus the receipt reason
               (e.g. development_checks_failed for a malformed/test-file
               planner proposal, supervision_incomplete /
               supervision_unavailable / discovery_failed /
               empty_or_skipped_tests for run_tests errors).
  limit     -> finish(verified=False) -> failed / verification_failed;
               report repair_status="limit", attempts == max_attempts.
  stalled   -> finish(verified=False) -> failed / verification_failed;
               report repair_status="stalled" (candidate digest repeat).
  denied    -> finish(verified=False) -> failed / verification_failed;
               report repair_status="denied", receipt reason
               command_not_approved, zero launches for that effect.
  cancelled -> runs.cancel() -> cancelled / owner_cancelled (via
               cancel_requested), never finish().

runs.py vocabulary used directly, without finish(): waiting (pause with
reason approval/event and a sha256-expected proposal artifact),
queued/resumed (wake), blocked/admission_denied (claim admit=False),
failed/budget_exhausted (claim at step/deadline limit),
cancelled/expired (sweep of a deadline-passed or restart-expired
waiting run), uncertain/lost_worker (sweep of an expired running claim).
A development pass additionally requires cleanup_unconfirmed is False
on every launched receipt (Slice 1 gate); receipts that fail that gate
surface as repair error / supervision_incomplete, never as passed.
"""

import hashlib
import json
import stat
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from flicker_chat import development, memory, runs, tool_loop
from flicker_chat.resource_watchdog import ResourceWatchdog
from flicker_chat.trusted_workspace import (
    IncompleteCheckpointReport,
    TrustedWorkspace,
    WorkspaceConflict,
)
from flicker_chat.workspace_edits import EditConflict, EditPlan

KIND = "agent-loop-composition-v1"
PROJECT = "composition-fixture"
ARITHMETIC = "arithmetic.py"
TEST_FILE = "test_arithmetic.py"
PATHS = [ARITHMETIC, TEST_FILE]
GOAL = "Repair value() to return 2."
ARITHMETIC_BEFORE = "def value():\n    return 0\n"
ARITHMETIC_AFTER = "def value():\n    return 2\n"
TEST_BEFORE = (
    "import unittest\n"
    "from arithmetic import value\n"
    "class TestValue(unittest.TestCase):\n"
    "    def test_value(self):\n"
    "        self.assertEqual(value(), 2)\n"
)


class AgentLoopCompositionTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.temp / "repo"
        self.root.mkdir()
        self.state = self.temp / "private"
        self.state.mkdir(mode=0o700)
        self.arithmetic = self.root / ARITHMETIC
        self.test_file = self.root / TEST_FILE
        self.arithmetic.write_text(ARITHMETIC_BEFORE)
        self.arithmetic.chmod(0o640)
        self.test_file.write_text(TEST_BEFORE)
        self.test_file.chmod(0o640)
        self.db_path = self.temp / "runs.sqlite3"
        self.now_ms = 1_700_000_000_000
        self.test_approvals = []
        self.write_approvals = []
        self.planner_calls = 0
        self.planner_snapshots = []
        self.apply_calls = 0
        self._uid_seq = 0
        self.db = self._open_db()
        self.ws = self._bind()
        self.base = self.ws.load()
        self.assertEqual(self.base.content(ARITHMETIC), ARITHMETIC_BEFORE)
        self.monitor = self._new_monitor()

    # -- fixture plumbing -------------------------------------------------
    def _clock(self):
        return self.now_ms

    def _uid(self, prefix):
        self._uid_seq += 1
        return f"{prefix}-{self._uid_seq}"

    def _open_db(self):
        db = self.enterContext(closing(memory.connect(self.db_path)))
        runs.install(db)
        return db

    def _bind(self):
        return TrustedWorkspace.bind(self.root, PROJECT, PATHS, self.state)

    def _new_monitor(self):
        return self.enterContext(ResourceWatchdog(
            group_limit_bytes=2 * 1024**3, aggregate_limit_bytes=4 * 1024**3))

    def _restart(self):
        """Process-equivalent restart: close monitor+DB, reopen both,
        and rebind the workspace as a fresh object."""
        self.monitor.close()
        self.db.close()
        self.db = self._open_db()
        self.ws = self._bind()
        self.assertEqual(self.ws.load(), self.base)
        self.monitor = self._new_monitor()

    def _file_state(self, path=None):
        path = path or self.arithmetic
        data = path.read_bytes()
        return data, hashlib.sha256(data).hexdigest(), stat.S_IMODE(path.stat().st_mode)

    def _original_state(self):
        data = ARITHMETIC_BEFORE.encode()
        return data, hashlib.sha256(data).hexdigest(), 0o640

    def _assert_workspace_unchanged(self):
        self.assertEqual(self.ws.load(), self.base)
        self.assertEqual(self._file_state(), self._original_state())
        self.assertEqual(self.ws.incomplete_checkpoints(),
                         IncompleteCheckpointReport((), ()))

    # -- phase A: claim + tool_loop plan + durable pause ------------------
    def _live_check(self, job, run):
        def check():
            live = runs.get(self.db, run)
            if (live["claim"] != job["claim"]
                    or live["generation"] != job["generation"]
                    or live["lease_ms"] <= self.now_ms):
                raise runs.Conflict("Run was cancelled.")
        return check

    def _responder(self):
        script = iter((
            ("project.search", dict(query="def value")),
            ("project.read", dict(path=ARITHMETIC, start=1, end=2)),
            ("project.propose", dict(path=ARITHMETIC, start=2, end=2,
                                     replacement="    return 2\n")),
        ))
        counter = {"n": 0}

        def respond(body):
            name, args = next(script)
            description = next(d.description for d in tool_loop.TOOLS
                                if d.name == name)
            native = next(t["function"]["name"] for t in body["tools"]
                          if t["function"]["description"] == description)
            counter["n"] += 1
            call = dict(type="function", id=f"call_{counter['n']}",
                        function=dict(name=native,
                                      arguments=json.dumps(args)))
            return {"choices": [{"message": {"tool_calls": [call]}}]}
        return respond

    def _begin(self, *, reason="approval", max_steps=8, timeout_ms=300_000,
               lease_ms=15_000):
        run = runs.submit(self.db, KIND, self._uid("submission"),
                          max_steps=max_steps, timeout_ms=timeout_ms,
                          clock=self._clock)
        job = runs.claim_next(self.db, KIND, run=run,
                              admit=lambda row: True, clock=self._clock,
                              lease_ms=lease_ms)
        self.assertEqual((job["id"], job["state"], job["steps"]),
                         (run, "running", 1))
        plan = tool_loop.plan(self.base, GOAL, self._responder(),
                              check_live=self._live_check(job, run))
        self.assertEqual(plan.snapshot, self.base.digest)
        self.assertEqual(plan.edit.path, ARITHMETIC)
        proposal = dict(
            kind=KIND, action="run_tests_then_apply_if_passed",
            project=PROJECT, base_digest=self.base.digest, path=ARITHMETIC,
            original=plan.edit.original, replacement=plan.edit.replacement,
            candidate_digest=plan.edit.apply(self.base).digest,
            diff=plan.edit.preview(self.base), goal=GOAL,
            plan_rounds=len(plan.rounds),
            snapshot_digest_at_plan=plan.snapshot,
        )
        paused = runs.pause(self.db, job, proposal, reason=reason,
                            clock=self._clock)
        self.assertEqual((paused["state"], paused["reason"]),
                         ("waiting", reason))
        self.assertEqual(runs.artifact(self.db, run, paused["generation"]),
                         proposal)
        return dict(run=run, job=job, plan=plan, proposal=proposal,
                    paused=paused)

    def _begin_already_passed(self):
        """Begin a pause whose live workspace already passes.

        Used only to exercise _cycle's passed-with-no-change
        (apply_status="not_needed") branch: tool_loop.plan() on an
        already-correct line would be a no-change proposal, so this
        synthetic begin persists the same proposal shape directly via
        runs.pause() from the freshly loaded workspace snapshot. No
        tool_loop claim is made for this subcase.
        """
        current = self.ws.load()
        proposal = dict(
            kind=KIND, action="run_tests_then_apply_if_passed",
            project=PROJECT, base_digest=current.digest, path=ARITHMETIC,
            original=current.content(ARITHMETIC),
            replacement=current.content(ARITHMETIC),
            candidate_digest=current.digest, diff="", goal=GOAL,
            plan_rounds=0, snapshot_digest_at_plan=current.digest,
        )
        run = runs.submit(self.db, KIND, self._uid("submission"),
                          clock=self._clock)
        job = runs.claim_next(self.db, KIND, run=run,
                              admit=lambda row: True, clock=self._clock)
        self.assertEqual((job["id"], job["state"], job["steps"]),
                         (run, "running", 1))
        paused = runs.pause(self.db, job, proposal, reason="approval",
                            clock=self._clock)
        self.assertEqual((paused["state"], paused["reason"]),
                         ("waiting", "approval"))
        self.assertEqual(runs.artifact(self.db, run, paused["generation"]),
                         proposal)
        return dict(run=run, job=job, plan=None, proposal=proposal,
                    paused=paused)

    def _wake_claim(self, run, *, wake_id=None, pending=None, expected=None,
                    lease_ms=15_000, db=None):
        db = db or self.db
        row = runs.get(db, run)
        queued = runs.wake(db, run, pending if pending is not None else row["pending"],
                           expected if expected is not None else row["expected"],
                           wake_id or self._uid("wake"), clock=self._clock)
        job = runs.claim_next(db, KIND, run=run, admit=lambda r: True,
                              clock=self._clock, lease_ms=lease_ms)
        self.assertIsNotNone(job)
        return job, queued

    def _reconstruct(self, proposal, base=None):
        # base defaults to the setUp snapshot for pre-restart cycles; the
        # restart case passes its freshly loaded post-restart snapshot.
        base = self.base if base is None else base
        edit = EditPlan(PROJECT, proposal["base_digest"], proposal["path"],
                        proposal["original"], proposal["replacement"])
        self.assertEqual(edit.preview(base), proposal["diff"])
        self.assertEqual(edit.apply(base).digest,
                         proposal["candidate_digest"])
        return edit

    # -- approvals, planner, repair ---------------------------------------
    def _approve_tests(self, decide=True):
        # The helper decision binds BOTH the snapshot digest and the
        # command identity: production's fixed argv modulo its temp
        # directory (sys.executable -I -S -B <bootstrap> <project>
        # <report>, all three temp paths sharing one parent). Exact
        # temp-path values are never asserted. A fresh callback per
        # effect plus this check means an approval for one command/
        # digest does not transfer to another; the recorded argv_ok
        # field makes that assertion inspectable in each case.
        state = {"n": 0}

        def approve(argv, digest, snapshot):
            state["n"] += 1
            argv = tuple(argv)
            argv_ok = (len(argv) == 7 and argv[0] == sys.executable
                       and argv[1:4] == ("-I", "-S", "-B")
                       and Path(argv[4]).name == "unittest_runner.py"
                       and Path(argv[5]).name == "project"
                       and Path(argv[6]).name == "report.json"
                       and len({str(Path(p).parent) for p in argv[4:7]}) == 1)
            self.test_approvals.append(dict(
                n=state["n"], digest=digest,
                snapshot_match=digest == snapshot.digest, argv=argv,
                argv_ok=argv_ok))
            ok = decide(state["n"], digest) if callable(decide) else decide
            return ok is True and digest == snapshot.digest and argv_ok
        return approve

    def _binding(self, edit, base):
        return dict(root=str(self.ws.root), base=base.digest, path=edit.path,
                    diff=edit.preview(base),
                    candidate=edit.apply(base).digest)

    def _approve_write(self, expected_binding, decide=True):
        def gate(binding):
            matched = binding == expected_binding
            granted = bool(decide and matched)
            self.write_approvals.append(dict(binding=binding, matched=matched,
                                             granted=granted))
            return granted
        return gate

    def _apply_with_gate(self, edit, gate, base):
        binding = self._binding(edit, base)
        if gate(binding) is not True:
            return "denied", None, binding
        self.apply_calls += 1
        applied = self.ws.apply(edit)
        return "applied", applied.checkpoint, binding

    def _planner(self, mode):
        def planner(snapshot, goal):
            self.planner_calls += 1
            self.planner_snapshots.append(snapshot.digest)

            def edit_to(replacement, path=ARITHMETIC, line=2):
                plan = EditPlan.replace_lines(snapshot, path, line, line,
                                              replacement)
                return tool_loop.Plan(plan, (), snapshot.digest)
            current = snapshot.content(ARITHMETIC)
            if mode == "good":
                return edit_to("    return 2\n")
            if mode == "limit":
                return edit_to("    return 1\n" if "return 0" in current
                               else "    return 3\n")
            if mode == "stalled":
                return edit_to("    return 1\n" if "return 0" in current
                               else "    return 0\n")
            if mode == "malformed":
                good = EditPlan.replace_lines(snapshot, ARITHMETIC, 2, 2,
                                              "    return 2\n")
                return tool_loop.Plan(good, (), "0" * 64)
            if mode == "test_edit":
                if "return 0" in current:
                    return edit_to("    return 1\n")
                return edit_to("        pass\n", path=TEST_FILE, line=5)
            raise AssertionError(mode)
        return planner

    def _repair(self, base, mode, approve, *, max_attempts=3, cancel=None,
                on_result=None):
        return development.repair(
            base, GOAL, planner=self._planner(mode), approve=approve,
            monitor=self.monitor, max_attempts=max_attempts, cancel=cancel,
            on_result=on_result)

    @staticmethod
    def _receipt_summary(result):
        receipt = result.receipt
        resource = result.process.resource_receipt if result.process else None
        return dict(
            status=result.status, reason=result.reason,
            tests_run=receipt.tests_run if receipt else None,
            failures=receipt.failures if receipt else None,
            errors=receipt.errors if receipt else None,
            skipped=receipt.skipped if receipt else None,
            snapshot_digest=receipt.snapshot_digest if receipt else None,
            final_digest=receipt.final_digest if receipt else None,
            launched=result.process is not None,
            cleanup_unconfirmed=(resource.cleanup_unconfirmed
                                 if resource is not None else None),
            resource_reason=resource.reason if resource is not None else None,
        )

    def _report(self, repair, *, base, apply_status, checkpoint=None):
        summaries = [self._receipt_summary(r) for r in repair.receipts]
        digests = [hashlib.sha256(json.dumps(s, sort_keys=True).encode())
                   .hexdigest() for s in summaries]
        return dict(
            composition="agent-loop-v1", repair_status=repair.status,
            attempts=repair.attempts,
            base_digest=base.digest, candidate_digest=repair.snapshot.digest,
            receipts=summaries, receipt_digests=digests,
            applied=apply_status == "applied", apply_status=apply_status,
            checkpoint=checkpoint,
        )

    def _cycle(self, *, mode="good", test_decide=True, write_decide=True,
               max_attempts=3, cancel=None, on_result=None, reason="approval",
               apply_mode="correct", begin_override=None):
        """pause -> wake -> claim -> revalidate -> repair -> gated apply
        (only after passed) -> finish/cancel. Returns an outcome dict.

        begin_override (already-passed subcase only) supplies a begin
        dict from _begin_already_passed() instead of _begin()."""
        marks = (len(self.test_approvals), len(self.write_approvals),
                 self.planner_calls, self.apply_calls)
        begin = begin_override if begin_override is not None else self._begin(reason=reason)
        run = begin["run"]
        self.assertEqual(len(self.test_approvals), marks[0])
        job, _queued = self._wake_claim(run)
        current = self.ws.load()
        paused_edit = self._reconstruct(begin["proposal"], current)
        self.assertEqual(current.digest, begin["proposal"]["base_digest"])
        repair = self._repair(current, mode, self._approve_tests(test_decide),
                              max_attempts=max_attempts, cancel=cancel,
                              on_result=on_result)
        checkpoint = None
        apply_status = "not_attempted"
        wrong = None
        if repair.status == "passed" and repair.snapshot != current:
            changed = [p for p in current.tree()
                       if current.content(p) != repair.snapshot.content(p)]
            self.assertEqual(changed, [ARITHMETIC])
            edit = EditPlan(PROJECT, current.digest, ARITHMETIC,
                            current.content(ARITHMETIC),
                            repair.snapshot.content(ARITHMETIC))
            self.assertEqual(edit.apply(current), repair.snapshot)
            if apply_mode == "wrong_then_correct":
                wrong_edit = EditPlan.replace_lines(
                    current, ARITHMETIC, 2, 2, "    return 3\n")
                gate = self._approve_write(self._binding(edit, current),
                                           decide=True)
                wrong_status, _cp, wrong_binding = self._apply_with_gate(
                    wrong_edit, gate, current)
                wrong = dict(status=wrong_status, binding=wrong_binding,
                             apply_calls_at_attempt=self.apply_calls)
                self.assertEqual(wrong_status, "denied")
            gate = self._approve_write(self._binding(edit, current),
                                       decide=write_decide)
            apply_status, checkpoint, _binding = self._apply_with_gate(
                edit, gate, current)
        elif repair.status == "passed":
            apply_status = "not_needed"
        outcome = dict(run=run, job=job, begin=begin, paused_edit=paused_edit,
                       repair=repair, checkpoint=checkpoint,
                       apply_status=apply_status, wrong=wrong,
                       marks=marks)
        if repair.status == "cancelled":
            outcome["done"] = runs.cancel(self.db, run, clock=self._clock)
            outcome["report"] = None
            return outcome
        verified = repair.status == "passed" and apply_status in (
            "applied", "not_needed")
        report = self._report(repair, base=current,
                              apply_status=apply_status,
                              checkpoint=checkpoint)
        outcome["report"] = report
        outcome["done"] = runs.finish(self.db, job, report,
                                      verified=verified, clock=self._clock)
        return outcome

    def _delta(self, outcome):
        t0, w0, p0, a0 = outcome["marks"]
        return dict(
            test_approvals=len(self.test_approvals) - t0,
            write_approvals=len(self.write_approvals) - w0,
            planner_calls=self.planner_calls - p0,
            apply_calls=self.apply_calls - a0,
            launches=sum(1 for r in outcome["repair"].receipts
                         if r.process is not None),
        )

    def _undo_with_gate(self, checkpoint):
        current = self.ws.load()
        inverse = self.ws.preview_undo(checkpoint)
        binding = dict(root=str(self.ws.root), checkpoint=checkpoint,
                       path=inverse.path, diff=inverse.preview(current),
                       base=current.digest)
        gate = self._approve_write(binding, decide=True)
        self.assertTrue(gate(binding))
        return self.ws.undo(checkpoint)

    def _assert_replay(self, run, state, reason=None):
        replayed = runs.replay(self.db, run, KIND)
        self.assertEqual(replayed["state"], state)
        if reason is not None:
            self.assertEqual(replayed["reason"], reason)
        return replayed

    def _assert_receipts_cleanup_confirmed(self, repair):
        for result in repair.receipts:
            if result.process is not None:
                self.assertIsNotNone(result.process.resource_receipt)
                self.assertIs(result.process.resource_receipt.cleanup_unconfirmed,
                              False)
                self.assertEqual(result.process.resource_receipt.reason,
                                 "completed")

    # -- case 1: passed, apply, undo --------------------------------------
    def test_passed_applies_after_verification_then_undo_restores_exact(self):
        outcome = self._cycle(mode="good")
        repair = outcome["repair"]
        self.assertEqual(repair.status, "passed")
        self.assertEqual(repair.attempts, 1)
        self.assertEqual([r.status for r in repair.receipts],
                         ["failed", "passed"])
        self.assertEqual(repair.receipts[0].reason,
                         "development_checks_failed")
        self.assertEqual(repair.receipts[1].reason,
                         "development_checks_passed")
        delta = self._delta(outcome)
        self.assertEqual(delta, dict(test_approvals=2, write_approvals=1,
                                     planner_calls=1, apply_calls=1,
                                     launches=2))
        self.assertEqual([a["digest"] for a in self.test_approvals],
                         [self.base.digest, repair.snapshot.digest])
        self.assertTrue(all(a["snapshot_match"] for a in self.test_approvals))
        self.assertTrue(all(a["argv_ok"] for a in self.test_approvals))
        self._assert_receipts_cleanup_confirmed(repair)
        # The paused tool_loop candidate is the candidate that passed
        # and was applied; the write approval bound exactly that diff.
        self.assertEqual(outcome["paused_edit"].apply(self.base), repair.snapshot)
        write = self.write_approvals[-1]
        self.assertEqual((write["matched"], write["granted"]), (True, True))
        self.assertEqual(write["binding"]["candidate"],
                         repair.snapshot.digest)
        self.assertEqual(write["binding"]["path"], ARITHMETIC)
        self.assertIn("+    return 2", write["binding"]["diff"])
        checkpoint = outcome["checkpoint"]
        self.assertRegex(checkpoint, r"^[0-9a-f]{32}$")
        self.assertEqual(outcome["apply_status"], "applied")
        done = outcome["done"]
        self.assertEqual((done["state"], done["reason"]),
                         ("succeeded", "checks_passed"))
        replayed = self._assert_replay(outcome["run"], "succeeded",
                                       "checks_passed")
        self.assertEqual([e["state"] for e in replayed["events"]],
                         ["queued", "admitted", "running", "waiting",
                          "queued", "admitted", "running", "reviewing",
                          "succeeded"])
        self.assertEqual(replayed["artifacts"][0], outcome["begin"]["proposal"])
        report = replayed["artifacts"][-1]
        self.assertEqual(report, outcome["report"])
        self.assertEqual(report["repair_status"], "passed")
        self.assertEqual(report["checkpoint"], checkpoint)
        self.assertEqual(report["receipts"][-1]["tests_run"], 1)
        self.assertIs(report["receipts"][-1]["cleanup_unconfirmed"], False)
        # Applied bytes/hash/mode on disk before undo.
        applied_data = ARITHMETIC_AFTER.encode()
        self.assertEqual(self._file_state(),
                         (applied_data, hashlib.sha256(applied_data).hexdigest(),
                          0o640))
        self.assertEqual(self.ws.incomplete_checkpoints().tokens, (checkpoint,))
        # Fresh approval for the undo effect, bound to this checkpoint.
        current = self.ws.load()
        inverse = self.ws.preview_undo(checkpoint)
        self.assertIn("+    return 0", inverse.preview(current))
        undo_binding = dict(root=str(self.ws.root), checkpoint=checkpoint,
                            path=inverse.path, diff=inverse.preview(current),
                            base=current.digest)
        undo_gate = self._approve_write(undo_binding, decide=True)
        self.assertTrue(undo_gate(undo_binding))
        restored = self.ws.undo(checkpoint)
        self.assertEqual(restored, self.base)
        self.assertEqual(self._file_state(), self._original_state())
        self.assertEqual(self.ws.incomplete_checkpoints(),
                         IncompleteCheckpointReport((), ()))
        self.assertEqual(len(self.write_approvals), 2)
        self.assertEqual(self.apply_calls, 1)

    # -- case 2: failed / error never apply --------------------------------
    def test_failed_receipts_and_error_never_apply(self):
        # Malformed planner proposal (wrong snapshot binding): the first
        # receipt is a genuine test failure, repair terminal is error.
        outcome = self._cycle(mode="malformed")
        repair = outcome["repair"]
        self.assertEqual(repair.status, "error")
        self.assertEqual(repair.attempts, 0)
        self.assertEqual([r.status for r in repair.receipts], ["failed"])
        self.assertEqual(repair.receipts[0].reason,
                         "development_checks_failed")
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=1, write_approvals=0,
                              planner_calls=1, apply_calls=0, launches=1))
        self.assertEqual((outcome["done"]["state"], outcome["done"]["reason"]),
                         ("failed", "verification_failed"))
        replayed = self._assert_replay(outcome["run"], "failed",
                                       "verification_failed")
        self.assertEqual(replayed["artifacts"][-1]["repair_status"], "error")
        self.assertEqual(replayed["artifacts"][-1]["receipts"][0]["status"],
                         "failed")
        self._assert_workspace_unchanged()
        # Test-file edit proposal: two failing receipts, then error.
        outcome = self._cycle(mode="test_edit")
        repair = outcome["repair"]
        self.assertEqual(repair.status, "error")
        self.assertEqual(repair.attempts, 1)
        self.assertEqual([r.status for r in repair.receipts],
                         ["failed", "failed"])
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=2, write_approvals=0,
                              planner_calls=2, apply_calls=0, launches=2))
        self._assert_receipts_cleanup_confirmed(repair)
        replayed = self._assert_replay(outcome["run"], "failed",
                                       "verification_failed")
        self.assertEqual(replayed["artifacts"][-1]["repair_status"], "error")
        self.assertEqual([r["status"] for r in
                          replayed["artifacts"][-1]["receipts"]],
                         ["failed", "failed"])
        self._assert_workspace_unchanged()

    # -- case 3: retry limit ------------------------------------------------
    def test_retry_limit_exhausts_bounded_attempts_without_apply(self):
        outcome = self._cycle(mode="limit", max_attempts=2)
        repair = outcome["repair"]
        self.assertEqual(repair.status, "limit")
        self.assertEqual(repair.attempts, 2)
        self.assertEqual([r.status for r in repair.receipts],
                         ["failed", "failed", "failed"])
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=3, write_approvals=0,
                              planner_calls=2, apply_calls=0, launches=3))
        digests = [a["digest"] for a in self.test_approvals]
        self.assertEqual(len(set(digests)), 3)
        self.assertEqual(digests[0], self.base.digest)
        self.assertEqual(digests[-1], repair.snapshot.digest)
        self._assert_receipts_cleanup_confirmed(repair)
        replayed = self._assert_replay(outcome["run"], "failed",
                                       "verification_failed")
        report = replayed["artifacts"][-1]
        self.assertEqual((report["repair_status"], report["attempts"]),
                         ("limit", 2))
        self.assertEqual(report["applied"], False)
        self._assert_workspace_unchanged()

    # -- case 4: stalled -----------------------------------------------------
    def test_stalled_on_repeated_candidate_digest_without_replay(self):
        outcome = self._cycle(mode="stalled")
        repair = outcome["repair"]
        # Planner oscillates 0 -> 1 -> 0; the return-to-base candidate
        # digest repeats the initial snapshot, so repair stalls after
        # exactly two test receipts and proposes nothing further.
        self.assertEqual(repair.status, "stalled")
        self.assertEqual(repair.attempts, 1)
        self.assertEqual([r.status for r in repair.receipts],
                         ["failed", "failed"])
        # repair() reports the last tested candidate (return 1); the
        # repeated candidate it refused was the return-to-base edit.
        self.assertEqual(repair.snapshot.content(ARITHMETIC),
                         "def value():\n    return 1\n")
        self.assertNotEqual(repair.snapshot, self.base)
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=2, write_approvals=0,
                              planner_calls=2, apply_calls=0, launches=2))
        replayed = self._assert_replay(outcome["run"], "failed",
                                       "verification_failed")
        self.assertEqual(replayed["artifacts"][-1]["repair_status"], "stalled")
        self.assertEqual(replayed["artifacts"][-1]["candidate_digest"],
                         repair.snapshot.digest)
        self.assertNotEqual(replayed["artifacts"][-1]["candidate_digest"],
                            self.base.digest)
        self._assert_workspace_unchanged()

    # -- case 5: denied test / denied write / approval binding -------------
    def test_denied_effects_launch_nothing_and_approvals_do_not_transfer(self):
        # (a) Test approval denied at the first effect: zero launches.
        outcome = self._cycle(mode="good", test_decide=False)
        repair = outcome["repair"]
        self.assertEqual(repair.status, "denied")
        self.assertEqual(repair.attempts, 0)
        self.assertEqual([r.status for r in repair.receipts], ["denied"])
        self.assertEqual(repair.receipts[0].reason, "command_not_approved")
        self.assertIsNone(repair.receipts[0].process)
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=1, write_approvals=0,
                              planner_calls=0, apply_calls=0, launches=0))
        replayed = self._assert_replay(outcome["run"], "failed",
                                       "verification_failed")
        self.assertEqual(replayed["artifacts"][-1]["repair_status"], "denied")
        self._assert_workspace_unchanged()
        # (b) Approval bound to the base digest does not approve the
        # retest of the candidate snapshot: exactly one launch.
        outcome = self._cycle(
            mode="good",
            test_decide=lambda n, digest: digest == self.base.digest)
        repair = outcome["repair"]
        self.assertEqual(repair.status, "denied")
        self.assertEqual(repair.attempts, 1)
        self.assertEqual([r.status for r in repair.receipts],
                         ["failed", "denied"])
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=2, write_approvals=0,
                              planner_calls=1, apply_calls=0, launches=1))
        self.assertEqual([a["digest"] for a in self.test_approvals[-2:]],
                         [self.base.digest, repair.snapshot.digest])
        replayed = self._assert_replay(outcome["run"], "failed",
                                       "verification_failed")
        self.assertEqual(replayed["artifacts"][-1]["repair_status"], "denied")
        self.assertEqual(replayed["artifacts"][-1]["receipts"][-1]["status"],
                         "denied")
        self._assert_workspace_unchanged()
        # (c) Repair passes but the fresh write approval is denied:
        # passed alone never applies or succeeds durably.
        outcome = self._cycle(mode="good", write_decide=False)
        repair = outcome["repair"]
        self.assertEqual(repair.status, "passed")
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=2, write_approvals=1,
                              planner_calls=1, apply_calls=0, launches=2))
        write = self.write_approvals[-1]
        self.assertEqual((write["matched"], write["granted"]), (True, False))
        self.assertEqual(outcome["apply_status"], "denied")
        self.assertEqual((outcome["done"]["state"], outcome["done"]["reason"]),
                         ("failed", "verification_failed"))
        replayed = self._assert_replay(outcome["run"], "failed",
                                       "verification_failed")
        report = replayed["artifacts"][-1]
        self.assertEqual((report["repair_status"], report["apply_status"],
                          report["applied"], report["checkpoint"]),
                         ("passed", "denied", False, None))
        self._assert_workspace_unchanged()
        # (d) A write approval bound to the correct candidate does not
        # approve a different candidate edit; the correct edit then
        # applies under its own fresh approval, yielding one effect.
        outcome = self._cycle(mode="good", apply_mode="wrong_then_correct")
        self.assertEqual(outcome["wrong"]["status"], "denied")
        self.assertEqual(outcome["wrong"]["apply_calls_at_attempt"], 0)
        self.assertNotEqual(outcome["wrong"]["binding"]["candidate"],
                            outcome["repair"].snapshot.digest)
        self.assertNotEqual(outcome["wrong"]["binding"]["diff"],
                            self.write_approvals[-1]["binding"]["diff"])
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=2, write_approvals=2,
                              planner_calls=1, apply_calls=1, launches=2))
        self.assertEqual([w["matched"] for w in self.write_approvals[-2:]],
                         [False, True])
        self.assertEqual((outcome["done"]["state"], outcome["done"]["reason"]),
                         ("succeeded", "checks_passed"))
        replayed = self._assert_replay(outcome["run"], "succeeded",
                                       "checks_passed")
        report = replayed["artifacts"][-1]
        self.assertEqual((report["repair_status"], report["apply_status"],
                          report["applied"]),
                         ("passed", "applied", True))
        self.assertEqual(report["checkpoint"], outcome["checkpoint"])
        self.assertEqual(self.ws.load(), outcome["repair"].snapshot)
        # Restore via the gated undo path; the earlier apply stands in
        # the durable report either way.
        self.assertEqual(self._undo_with_gate(outcome["checkpoint"]), self.base)
        self._assert_workspace_unchanged()

    # -- case 6: cancelled repair -------------------------------------------
    def test_cancelled_before_launch_and_after_first_failure(self):
        # (a) Cancelled before approval: no approval prompt, no launch.
        outcome = self._cycle(mode="good", cancel=lambda: True)
        repair = outcome["repair"]
        self.assertEqual(repair.status, "cancelled")
        self.assertEqual(repair.attempts, 0)
        self.assertEqual([r.status for r in repair.receipts], ["cancelled"])
        self.assertEqual(repair.receipts[0].reason, "cancelled_before_approval")
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=0, write_approvals=0,
                              planner_calls=0, apply_calls=0, launches=0))
        self.assertEqual((outcome["done"]["state"], outcome["done"]["reason"]),
                         ("cancelled", "owner_cancelled"))
        self._assert_replay(outcome["run"], "cancelled", "owner_cancelled")
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, outcome["job"], {}, verified=True,
                        clock=self._clock)
        self._assert_workspace_unchanged()
        # (b) Cancellation lands after the first failed receipt: repair
        # stops before planning; the one launch already happened.
        flag = {"cancelled": False}

        def on_result(result):
            if result.status == "failed":
                flag["cancelled"] = True
        outcome = self._cycle(mode="good",
                              cancel=lambda: flag["cancelled"],
                              on_result=on_result)
        repair = outcome["repair"]
        self.assertEqual(repair.status, "cancelled")
        self.assertEqual(repair.attempts, 0)
        self.assertEqual([r.status for r in repair.receipts], ["failed"])
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=1, write_approvals=0,
                              planner_calls=0, apply_calls=0, launches=1))
        self.assertEqual((outcome["done"]["state"], outcome["done"]["reason"]),
                         ("cancelled", "owner_cancelled"))
        self._assert_replay(outcome["run"], "cancelled", "owner_cancelled")
        self._assert_workspace_unchanged()

    # -- case 7: waiting -> restart -> duplicate/stale wake one effect -----
    def test_waiting_resume_across_restart_duplicate_and_stale_inputs_one_effect(self):
        begin = self._begin(reason="event")
        run, stale_job = begin["run"], begin["job"]
        paused = runs.get(self.db, run)
        waiting_generation = paused["generation"]
        self.assertEqual((paused["state"], paused["reason"]),
                         ("waiting", "event"))
        self._restart()
        # Event waits survive a restart sweep; approval waits do not
        # (see case 10), which is the existing runs.py semantics.
        self.assertEqual(runs.sweep(self.db, restart=True,
                                    clock=self._clock), 0)
        row = runs.get(self.db, run)
        self.assertEqual((row["state"], row["generation"],
                          row["pending"], row["expected"]),
                         ("waiting", waiting_generation,
                          paused["pending"], paused["expected"]))
        replayed = self._assert_replay(run, "waiting", "event")
        self.assertEqual(replayed["artifacts"], [begin["proposal"]])
        # Post-restart resume inputs come from reopened durable state
        # and a fresh workspace load, not pre-restart objects. The
        # equality checks above/against begin["proposal"] and
        # self.base are retained only as cross-checks.
        durable_proposal = runs.artifact(self.db, run, waiting_generation)
        self.assertEqual(durable_proposal, begin["proposal"])
        self.assertEqual(durable_proposal, replayed["artifacts"][0])
        fresh_base = self.ws.load()
        self.assertEqual(fresh_base, self.base)
        self.assertEqual(fresh_base.digest,
                         durable_proposal["base_digest"])
        # Wrong pending / wrong expected are refused while waiting.
        for pending, expected in ((row["pending"], "0" * 64),
                                  ("f" * 32, row["expected"])):
            with self.assertRaises(runs.Conflict):
                runs.wake(self.db, run, pending, expected,
                          self._uid("bad-wake"), clock=self._clock)
            self.assertEqual(runs.get(self.db, run)["state"], "waiting")
        # Concurrent wake race on separate connections: one winner
        # yields one wake effect; the run advances one generation.
        barrier = threading.Barrier(2)

        def race(index):
            with closing(memory.connect(self.db_path)) as db:
                barrier.wait(timeout=5)
                try:
                    runs.wake(db, run, row["pending"], row["expected"],
                              f"race-wake-{index}", clock=self._clock)
                    return "ok"
                except runs.Conflict:
                    return "conflict"
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = sorted(pool.map(race, range(2)))
        self.assertEqual(results, ["conflict", "ok"])
        after = runs.get(self.db, run)
        self.assertEqual((after["state"], after["reason"],
                          after["generation"]),
                         ("queued", "resumed", waiting_generation + 1))
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, row["pending"], row["expected"],
                      "late-wake", clock=self._clock)
        # Claim the resumed run and fence stale completions.
        job = runs.claim_next(self.db, KIND, run=run,
                              admit=lambda r: True, clock=self._clock)
        self.assertEqual((job["state"], job["steps"]), ("running", 2))
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, stale_job, {}, verified=True,
                        clock=self._clock)
        stale_claim = dict(job, claim=stale_job["claim"])
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, stale_claim, {}, verified=True,
                        clock=self._clock)
        self.assertEqual((len(self.test_approvals), self.apply_calls), (0, 0))
        # Resume completes the next step with one effect, driven only
        # by the reopened durable proposal and the fresh workspace
        # load above. This does not cover interruption between the
        # apply effect and runs.finish recording (see module docstring).
        fresh_base = self.ws.load()
        self.assertEqual(fresh_base.digest,
                         durable_proposal["base_digest"])
        paused_edit = self._reconstruct(durable_proposal, fresh_base)
        repair = self._repair(fresh_base, "good", self._approve_tests(True))
        self.assertEqual(repair.status, "passed")
        self.assertEqual(paused_edit.apply(fresh_base), repair.snapshot)
        edit = EditPlan(PROJECT, fresh_base.digest, ARITHMETIC,
                        fresh_base.content(ARITHMETIC),
                        repair.snapshot.content(ARITHMETIC))
        gate = self._approve_write(self._binding(edit, fresh_base),
                                   decide=True)
        status, checkpoint, _b = self._apply_with_gate(edit, gate, fresh_base)
        self.assertEqual(status, "applied")
        report = self._report(repair, base=fresh_base, apply_status=status,
                              checkpoint=checkpoint)
        done = runs.finish(self.db, job, report, verified=True,
                           clock=self._clock)
        self.assertEqual((done["state"], done["reason"]),
                         ("succeeded", "checks_passed"))
        self.assertEqual((len(self.test_approvals),
                          len(self.write_approvals), self.apply_calls),
                         (2, 1, 1))
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, job, report, verified=True,
                        clock=self._clock)
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, row["pending"], row["expected"],
                      "post-finish-wake", clock=self._clock)
        self.assertEqual(self.apply_calls, 1)
        replayed = self._assert_replay(run, "succeeded", "checks_passed")
        self.assertEqual(replayed["artifacts"][-1], report)
        self.assertEqual(self._undo_with_gate(checkpoint), self.base)
        self._assert_workspace_unchanged()

    # -- case 8: workspace drift while waiting -------------------------------
    def test_workspace_drift_while_waiting_blocks_resume_without_apply(self):
        begin = self._begin(reason="approval")
        run = begin["run"]
        drift = "def value():\n    return 99\n"
        self.arithmetic.write_text(drift)
        self.arithmetic.chmod(0o640)
        drift_state = (drift.encode(),
                       hashlib.sha256(drift.encode()).hexdigest(), 0o640)
        self.assertEqual(self._file_state(), drift_state)
        job, _queued = self._wake_claim(run)
        current = self.ws.load()
        self.assertNotEqual(current.digest, begin["proposal"]["base_digest"])
        paused_edit = EditPlan(PROJECT, begin["proposal"]["base_digest"],
                               ARITHMETIC, begin["proposal"]["original"],
                               begin["proposal"]["replacement"])
        with self.assertRaises(EditConflict):
            paused_edit.apply(current)
        # Gated path first: _apply_with_gate re-derives the approval
        # binding from the drifted current snapshot and raises
        # EditConflict before the gate is ever consulted, so no
        # approval is requested or granted for the stale edit and no
        # apply is counted. (The gate prepared here is bound to the
        # reviewed original candidate, as in the normal flow.)
        gate = self._approve_write(self._binding(paused_edit, self.base),
                                   decide=True)
        with self.assertRaises(EditConflict):
            self._apply_with_gate(paused_edit, gate, current)
        self.assertEqual((len(self.write_approvals), self.apply_calls),
                         (0, 0))
        # Ungated workspace-refusal probe ONLY: this direct ws.apply()
        # deliberately bypasses _apply_with_gate to prove the
        # TrustedWorkspace itself refuses the stale edit. The fixture
        # gate invariant is NOT claimed for this sub-probe; the gated
        # invariant above is the claimed one.
        with self.assertRaises(WorkspaceConflict):
            self.ws.apply(paused_edit)
        self.assertEqual(self._file_state(), drift_state)
        # fixture_outcome/apply_status here are fixture vocabulary
        # only (see module docstring), not RepairResult statuses; the
        # durable terminal remains failed/verification_failed.
        report = dict(composition="agent-loop-v1",
                      fixture_outcome="workspace_drift",
                      base_digest=begin["proposal"]["base_digest"],
                      current_digest=current.digest,
                      applied=False, apply_status="conflict",
                      checkpoint=None)
        done = runs.finish(self.db, job, report, verified=False,
                           clock=self._clock)
        self.assertEqual((done["state"], done["reason"]),
                         ("failed", "verification_failed"))
        replayed = self._assert_replay(run, "failed", "verification_failed")
        self.assertEqual(replayed["artifacts"][-1], report)
        self.assertEqual((len(self.test_approvals),
                          len(self.write_approvals), self.apply_calls),
                         (0, 0, 0))
        self.assertEqual(self._file_state(), drift_state)
        self.assertEqual(self.ws.incomplete_checkpoints(),
                         IncompleteCheckpointReport((), ()))

    # -- case 9: cancel before resume; stale wake after cancel/finish -------
    def test_cancel_before_resume_and_stale_wake_after_terminal(self):
        begin = self._begin(reason="approval")
        run, job = begin["run"], begin["job"]
        row = runs.get(self.db, run)
        cancelled = runs.cancel(self.db, run, clock=self._clock)
        self.assertEqual((cancelled["state"], cancelled["reason"]),
                         ("cancelled", "owner_cancelled"))
        self._assert_replay(run, "cancelled", "owner_cancelled")
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, row["pending"], row["expected"],
                      "wake-after-cancel", clock=self._clock)
        self.assertIsNone(runs.claim_next(
            self.db, KIND, run=run, admit=lambda r: True,
            clock=self._clock))
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, job, {}, verified=False,
                        clock=self._clock)
        self.assertEqual((len(self.test_approvals),
                          len(self.write_approvals), self.apply_calls),
                         (0, 0, 0))
        self._assert_workspace_unchanged()
        # Stale wake after a finished run is likewise refused.
        begin = self._begin(reason="approval")
        run = begin["run"]
        row = runs.get(self.db, run)
        job, _queued = self._wake_claim(run)
        # fixture_outcome (not repair_status): no repair ran in this
        # subcase, so this is fixture vocabulary only; the durable
        # terminal remains failed/verification_failed.
        report = dict(composition="agent-loop-v1",
                      fixture_outcome="aborted_before_repair",
                      applied=False, apply_status="not_attempted")
        done = runs.finish(self.db, job, report, verified=False,
                           clock=self._clock)
        self.assertEqual((done["state"], done["reason"]),
                         ("failed", "verification_failed"))
        replayed = self._assert_replay(run, "failed", "verification_failed")
        self.assertEqual(replayed["artifacts"][-1], report)
        self.assertEqual(replayed["artifacts"][-1]["fixture_outcome"],
                         "aborted_before_repair")
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, row["pending"], row["expected"],
                      "wake-after-finish", clock=self._clock)
        self.assertEqual((len(self.test_approvals), self.apply_calls), (0, 0))
        self._assert_workspace_unchanged()

    # -- case 10: step budget, deadline, lease expiry, admission ------------
    def test_budget_deadline_lease_and_admission_fencing(self):
        # Step budget: max_steps=1 is spent by the first claim; after
        # wake the next claim fails closed as failed/budget_exhausted.
        begin = self._begin(reason="approval", max_steps=1)
        run = begin["run"]
        row = runs.get(self.db, run)
        runs.wake(self.db, run, row["pending"], row["expected"],
                  self._uid("wake"), clock=self._clock)
        self.assertIsNone(runs.claim_next(
            self.db, KIND, run=run, admit=lambda r: True,
            clock=self._clock))
        self.assertEqual((runs.get(self.db, run)["state"],
                          runs.get(self.db, run)["reason"]),
                         ("failed", "budget_exhausted"))
        self._assert_replay(run, "failed", "budget_exhausted")
        # Deadline while waiting: wake is refused at the deadline and
        # sweep expires the wait as cancelled/expired.
        submitted_at = self.now_ms
        begin = self._begin(reason="approval", timeout_ms=5_000)
        run = begin["run"]
        row = runs.get(self.db, run)
        self.assertEqual(row["deadline_ms"], submitted_at + 5_000)
        self.now_ms = row["deadline_ms"]
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, row["pending"], row["expected"],
                      self._uid("wake"), clock=self._clock)
        self.assertEqual(runs.get(self.db, run)["state"], "waiting")
        waiting_replay = self._assert_replay(run, "waiting", "approval")
        self.assertEqual(waiting_replay["generation"],
                         runs.get(self.db, run)["generation"])
        self.assertEqual(runs.sweep(self.db, clock=self._clock), 1)
        self.assertEqual((runs.get(self.db, run)["state"],
                          runs.get(self.db, run)["reason"]),
                         ("cancelled", "expired"))
        expired_replay = self._assert_replay(run, "cancelled", "expired")
        self.assertEqual(expired_replay["generation"],
                         runs.get(self.db, run)["generation"])
        self.assertEqual(expired_replay["events"][-1]["state"], "cancelled")
        with self.assertRaises(runs.Conflict):
            runs.wake(self.db, run, row["pending"], row["expected"],
                      self._uid("wake"), clock=self._clock)
        # Lease expiry while running: heartbeat and finish are fenced,
        # sweep marks the run uncertain/lost_worker, never replays it.
        run = runs.submit(self.db, KIND, self._uid("submission"),
                          clock=self._clock)
        job = runs.claim_next(self.db, KIND, run=run,
                              admit=lambda r: True, clock=self._clock,
                              lease_ms=10_000)
        self.now_ms += 10_001
        with self.assertRaises(runs.Conflict):
            runs.heartbeat(self.db, job, clock=self._clock)
        with self.assertRaises(runs.Conflict):
            runs.finish(self.db, job, {}, verified=True,
                        clock=self._clock)
        self.assertEqual(runs.sweep(self.db, clock=self._clock), 1)
        self.assertEqual((runs.get(self.db, run)["state"],
                          runs.get(self.db, run)["reason"]),
                         ("uncertain", "lost_worker"))
        lease_replay = self._assert_replay(run, "uncertain", "lost_worker")
        self.assertEqual(lease_replay["generation"],
                         runs.get(self.db, run)["generation"])
        self.assertEqual([e["state"] for e in lease_replay["events"]],
                         ["queued", "admitted", "running", "uncertain"])
        self.assertIsNone(runs.claim_next(
            self.db, KIND, run=run, admit=lambda r: True,
            clock=self._clock))
        # Admission denial: blocked/admission_denied, no claim issued.
        run = runs.submit(self.db, KIND, self._uid("submission"),
                          clock=self._clock)
        self.assertIsNone(runs.claim_next(
            self.db, KIND, run=run, admit=lambda r: False,
            clock=self._clock))
        self.assertEqual((runs.get(self.db, run)["state"],
                          runs.get(self.db, run)["reason"]),
                         ("blocked", "admission_denied"))
        blocked_replay = self._assert_replay(run, "blocked",
                                             "admission_denied")
        self.assertEqual(blocked_replay["generation"],
                         runs.get(self.db, run)["generation"])
        self.assertEqual([e["state"] for e in blocked_replay["events"]],
                         ["queued", "blocked"])
        self.assertEqual((len(self.test_approvals),
                          len(self.write_approvals), self.apply_calls),
                         (0, 0, 0))
        self._assert_workspace_unchanged()

    # -- case 11: direct run_tests receipts (outside repair) ----------------
    def test_direct_run_tests_pass_fail_and_denied_receipts(self):
        # Direct development.run_tests() on the failing base snapshot:
        # a genuine failed receipt, with a launched process whose
        # cleanup is confirmed.
        failed = development.run_tests(
            self.base, approve=self._approve_tests(True),
            monitor=self.monitor)
        self.assertEqual((failed.status, failed.reason),
                         ("failed", "development_checks_failed"))
        self.assertIsNotNone(failed.receipt)
        self.assertEqual((failed.receipt.tests_run, failed.receipt.failures,
                          failed.receipt.errors, failed.receipt.skipped),
                         (1, 1, 0, 0))
        self.assertEqual(failed.receipt.snapshot_digest, self.base.digest)
        self.assertIsNotNone(failed.process)
        self.assertIs(failed.process.resource_receipt.cleanup_unconfirmed,
                      False)
        # Direct run_tests() on the corrected candidate snapshot:
        # passed receipt handling without any planner/repair loop.
        candidate = EditPlan.replace_lines(
            self.base, ARITHMETIC, 2, 2,
            "    return 2\n").apply(self.base)
        passed = development.run_tests(
            candidate, approve=self._approve_tests(True),
            monitor=self.monitor)
        self.assertEqual((passed.status, passed.reason),
                         ("passed", "development_checks_passed"))
        self.assertEqual((passed.receipt.tests_run, passed.receipt.failures),
                         (1, 0))
        self.assertEqual(passed.receipt.snapshot_digest, candidate.digest)
        self.assertEqual(passed.receipt.final_digest, candidate.digest)
        self.assertIs(passed.process.resource_receipt.cleanup_unconfirmed,
                      False)
        # Direct run_tests() denied: no launch, denied receipt reason.
        denied = development.run_tests(
            candidate, approve=self._approve_tests(False),
            monitor=self.monitor)
        self.assertEqual((denied.status, denied.reason),
                         ("denied", "command_not_approved"))
        self.assertIsNone(denied.receipt)
        self.assertIsNone(denied.process)
        self.assertEqual([a["digest"] for a in self.test_approvals],
                         [self.base.digest, candidate.digest,
                          candidate.digest])
        self.assertTrue(all(a["argv_ok"] for a in self.test_approvals))
        self.assertTrue(all(a["snapshot_match"]
                            for a in self.test_approvals))
        self.assertEqual((len(self.write_approvals), self.planner_calls,
                          self.apply_calls), (0, 0, 0))
        self._assert_workspace_unchanged()

    # -- case 12: passed with no change needed (not_needed helper path) -----
    def test_passed_without_change_not_needed_succeeds_without_apply(self):
        # Pre-apply the corrected candidate through the normal gate so
        # the live workspace already passes; _cycle's not_needed branch
        # (passed and snapshot == current) is then exercised for real.
        edit = EditPlan.replace_lines(self.base, ARITHMETIC, 2, 2,
                                      "    return 2\n")
        candidate = edit.apply(self.base)
        gate = self._approve_write(self._binding(edit, self.base),
                                   decide=True)
        status, checkpoint, _b = self._apply_with_gate(edit, gate, self.base)
        self.assertEqual(status, "applied")
        self.assertEqual(self.ws.load(), candidate)
        outcome = self._cycle(mode="good",
                              begin_override=self._begin_already_passed())
        repair = outcome["repair"]
        self.assertEqual(repair.status, "passed")
        self.assertEqual(repair.snapshot, candidate)
        self.assertEqual(repair.attempts, 0)
        self.assertEqual([r.status for r in repair.receipts], ["passed"])
        self.assertEqual(outcome["apply_status"], "not_needed")
        self.assertEqual(self._delta(outcome),
                         dict(test_approvals=1, write_approvals=0,
                              planner_calls=0, apply_calls=0, launches=1))
        self.assertTrue(self.test_approvals[-1]["argv_ok"])
        self._assert_receipts_cleanup_confirmed(repair)
        self.assertEqual((outcome["done"]["state"], outcome["done"]["reason"]),
                         ("succeeded", "checks_passed"))
        replayed = self._assert_replay(outcome["run"], "succeeded",
                                       "checks_passed")
        report = replayed["artifacts"][-1]
        self.assertEqual((report["repair_status"], report["apply_status"],
                          report["applied"], report["checkpoint"]),
                         ("passed", "not_needed", False, None))
        # No second apply happened; undo the pre-apply to restore.
        self.assertEqual(self.apply_calls, 1)
        self.assertEqual(self._undo_with_gate(checkpoint), self.base)
        self._assert_workspace_unchanged()


if __name__ == "__main__":
    unittest.main()
