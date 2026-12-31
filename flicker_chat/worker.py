"""A durable, network-free rehearsal. Only the built-in synthetic project is runnable."""
import ast
import json
import secrets
import threading

from . import runs, tool_loop
from .hooks import HookConfig, HookRule
from .projects import ProjectSnapshot
from .trajectory import SyntheticTrajectory
from .verification import new_diagnostics
from .workspace_edits import EditPlan

KIND = "synthetic-repair-v1"
PATH = "arithmetic.py"
BEFORE = "def add(left, right):\n    return left - right\n"
AFTER = "    return left + right\n"


def project():
    return ProjectSnapshot.create(KIND, {PATH: BEFORE})


def fixture_provider():
    """Scripted responses exercise native envelopes, never a live model."""
    script = iter((
        ("project.search", dict(query="def add")),
        ("project.read", dict(path=PATH, start=1, end=2)),
        ("project.propose", dict(path=PATH, start=2, end=2, replacement=AFTER)),
    ))
    def respond(body):
        name, args = next(script)
        # The wire tool name comes from the actual serialized schema.
        description = next(d.description for d in tool_loop.TOOLS if d.name == name)
        native = next(t["function"]["name"] for t in body["tools"]
                      if t["function"]["description"] == description)
        call = dict(type="function", id=f"call_{len(body['messages'])}",
                    function=dict(name=native, arguments=json.dumps(args)))
        return {"choices": [{"message": {"tool_calls": [call]}}]}
    return respond


def _plan(check):
    base = project()
    responder = SyntheticTrajectory.rehearsal(fixture_provider())
    hooks = HookConfig("fixture_v1", (HookRule("read_source", "pre_finish", required_tool="project.read"),))
    plan = tool_loop.plan(base, "Repair add(left, right).", responder, check_live=check, hooks=hooks)
    return dict(kind=KIND, base=base.digest, path=PATH, diff=plan.edit.preview(base),
                trace=plan.rounds, trajectory=responder.export(), hooks=hooks.revision,
                verification="AST and undo only. No test process or model.")


def _check_plan(proposal):
    base = project()
    edit = EditPlan.replace_lines(base, PATH, 2, 2, AFTER)
    if (proposal.get("kind"), proposal.get("base"), proposal.get("path"), proposal.get("diff")) != (
            KIND, base.digest, PATH, edit.preview(base)):
        raise ValueError("The synthetic proposal changed.")
    updated = edit.apply(base)
    diagnostics = new_diagnostics(base, updated, PATH)
    # Verify the expected tree structurally. No project code is executed.
    tree = ast.parse(updated.content(PATH))
    expected = ast.parse("def add(left, right): return left + right")
    matches = ast.dump(tree) == ast.dump(expected)
    restored = edit.undo(updated)
    report = dict(kind=KIND, edited=updated.digest, syntax_errors=diagnostics,
                  expected_ast=matches, undo_exact=restored == base, external_tests_run=0,
                  verification="Synthetic AST comparison and in-memory undo")
    return report, matches and not diagnostics and restored == base


def advance(db, verify_association, *, run=None):
    """Run at most one bounded step. The database is idle during planning."""
    verify_association()
    job = runs.claim_next(db, KIND, run=run, admit=lambda row: row["steps"] in (0, 1))
    if not job:
        return False
    run = job["id"]

    def check():
        live = runs.get(db, run)
        if (live["claim"] != job["claim"] or live["generation"] != job["generation"]
                or live["lease_ms"] <= runs._now()):
            raise runs.Conflict("Run was cancelled.")

    try:
        if job["steps"] == 1:
            proposal = _plan(check)
            verify_association()
            # This event only advances a local demonstration. It conveys no permissions.
            runs.pause(db, job, proposal, reason="event")
        else:
            evidence = next(e for e in runs.events(db, run) if e["state"] == "waiting")
            report, verified = _check_plan(runs.artifact(db, run, evidence["seq"]))
            verify_association()
            runs.finish(db, job, report, verified=verified)
    except runs.Conflict:
        runs.sweep(db)
    except (LookupError, ValueError, StopIteration, TimeoutError):
        try:
            runs.finish(db, job, {"error": "invalid_rehearsal"}, verified=False)
        except runs.Conflict:
            runs.sweep(db)
    return True


def status(db, run):
    """Public projection excludes owner credentials, pending secrets and claims."""
    return dict(version=1, **runs.replay(db, run, KIND))


def request(db, data):
    """Only the fixed rehearsal is exposed. No user paths, command or code fields."""
    operation = data.get("operation")
    fields = {"list": set(), "submit": {"submission"}, "status": {"run"},
              "cancel": {"run"}, "resume": {"run", "generation", "digest"}}
    if operation not in fields or set(data) != fields[operation] | {"operation"}:
        raise ValueError("Invalid rehearsal fields.")
    if operation == "list":
        return dict(state="listed", events=[], jobs=[dict(r) for r in db.execute(
            "SELECT id,state,updated_ms FROM runs WHERE kind=? ORDER BY updated_ms DESC LIMIT 20", (KIND,))])
    if operation == "submit":
        run = runs.submit(db, KIND, data["submission"], max_steps=2)
    else:
        run = data["run"]
        if type(run) is not str:
            raise ValueError("Invalid rehearsal ID.")
        row = runs.get(db, run)
        if row["kind"] != KIND:
            raise LookupError("Unknown rehearsal.")
        if operation == "resume":
            if (type(data["generation"]) is not int or row["generation"] != data["generation"]
                    or row["reason"] != "event"):
                raise runs.Conflict("The rehearsal is no longer waiting for this event.")
            runs.wake(db, run, row["pending"], data["digest"], secrets.token_hex(16))
        elif operation == "cancel":
            runs.cancel(db, run)
        elif operation != "status":
            raise ValueError("Unknown rehearsal operation.")
    return status(db, run)


class Worker:
    def __init__(self, open_db, verify):
        from .watchdog import Watchdog
        self.open_db = open_db
        self.verify = verify
        self.signal = threading.Event()
        self.stopped = threading.Event()
        self.failure = False
        self.watchdog = Watchdog(open_db, verify, self._watchdog_failed)
        self.thread = threading.Thread(target=self._work, name="flicker-rehearsal")

    def _watchdog_failed(self):
        self.failure = True
        self.stopped.set()
        self.signal.set()

    def start(self):
        self.verify()
        with self.open_db() as db:
            runs.sweep(db, restart=True)
        self.watchdog.start()
        self.thread.start()

    def close(self):
        self.stopped.set()
        self.signal.set()
        self.watchdog.close()
        if self.thread.ident is not None:
            self.thread.join()

    def _work(self):
        import sqlite3
        try:
            while not self.stopped.is_set():
                self.signal.clear()
                with self.open_db() as db:
                    while not self.stopped.is_set() and advance(db, self.verify):
                        pass
                self.signal.wait(5)
        except (sqlite3.Error, OSError, RuntimeError, ValueError):
            # Storage or audit failure must not lead to retries.
            self.failure = True
        finally:
            self.stopped.set()
            self.watchdog.stopped.set()
