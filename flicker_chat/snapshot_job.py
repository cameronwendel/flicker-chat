"""Headless Python edit previews. Code and diffs live only in the invoking process.

A waiting job stores hashes. Checking it requires resupplying the whole snapshot
and the exact edit. No model, host path, interpreter or test runner is invoked.
"""
import hashlib
import secrets
import warnings

from . import runs
from .projects import ProjectSnapshot
from .workspace_edits import EditPlan

KIND = "snapshot-edit-v1"
_FIELDS = {"operation", "files", "path", "start", "end", "replacement"}


def _hash(value):
    return hashlib.sha256(runs._value(value)).hexdigest()


def _status(db, run):
    result = runs.replay(db, run, KIND)
    result["receipts"] = result.pop("artifacts")
    return result


def _claim(db, run, step):
    job = runs.claim_next(db, KIND, run=run, admit=lambda r: r["steps"] == step)
    if not job:
        raise runs.Conflict("Snapshot job is no longer available.")
    return job


def _inspect(data):
    """Read only the supplied snapshot, with explicit optional focus fields."""
    if set(data) - {"operation", "files", "pattern", "query", "path", "start", "end"}:
        raise ValueError("Unexpected inspection field.")
    base = ProjectSnapshot.create(KIND, data["files"])
    result = dict(state="inspected", base=base.digest, events=[])
    page = (base.glob_page(data["pattern"], limit=200, max_bytes=16384) if "pattern" in data
            else base.tree_page(limit=200, max_bytes=16384))
    result.update(paths=page.items, paths_truncated=page.next_cursor is not None)
    if "query" in data:
        hits = base.search_page(data["query"], max_bytes=16384)
        result.update(hits=hits.items, hits_truncated=hits.next_cursor is not None)
    if "path" in data:
        path = data["path"]
        result.update(lines=base.read(path, data.get("start", 1), data.get("end")),
                      guidance=base.guidance(path), file_hash=base.file_hash(path))
        if path.endswith(".py"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result["diagnostics"] = base.diagnostics(path)
                if not result["diagnostics"]:
                    result["symbols"] = base.symbols(path)
    elif "start" in data or "end" in data:
        raise ValueError("A path is required for a line range.")
    return result


def request(db, data, verify):
    op = data["operation"]
    if op == "inspect":
        return _inspect(data)
    if op in ("status", "cancel"):
        if set(data) != {"operation", "run"}:
            raise ValueError("Invalid snapshot operation.")
        status = _status(db, data["run"])
        if op == "cancel":
            runs.cancel(db, data["run"])
            return _status(db, data["run"])
        return status

    extra = {"submission"} if op == "plan" else {"run", "generation", "digest"}
    if op not in ("plan", "check") or set(data) != _FIELDS | extra:
        raise ValueError("Invalid snapshot fields.")
    base = ProjectSnapshot.create(KIND, data["files"])
    path = data["path"]
    edit = EditPlan.replace_lines(base, path, data["start"], data["end"], data["replacement"])
    if not path.endswith(".py"):
        raise ValueError("Python target required.")
    guidance = [name for name, _ in base.guidance(path)]
    changed = edit.apply(base)
    proposal = dict(kind=KIND, base=base.digest, edited=changed.digest,
                    change=_hash([path, data["start"], data["end"], data["replacement"]]))
    digest = _hash(proposal)
    # Parse only bounded source supplied on stdin. Do not echo Python warnings
    # (which may include source lines) on the diagnostic stream.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        errors = changed.diagnostics(path)
        previous = base.diagnostics(path)
    verify()
    if op == "plan":
        key = data["submission"]
        if type(key) is not str or not 1 <= len(key) <= 128:
            raise ValueError("Invalid submission.")
        run = runs.submit(db, KIND, "snapshot:" + _hash(key), max_steps=2)
        row = runs.get(db, run)
        if row["state"] == "queued" and row["steps"] == 0:
            row = runs.pause(db, _claim(db, run, 0), proposal, reason="event")
        if (row["state"] != "waiting" or row["expected"] != digest
                or runs.artifact(db, run, row["generation"]) != proposal):
            raise runs.Conflict("Submission is already bound.")
        return dict(_status(db, run), digest=digest, diff=edit.preview(base),
                    diagnostics=errors, new_diagnostics=[e for e in errors if e not in previous],
                    guidance_paths=guidance)

    run = data["run"]
    row = runs.get(db, run)
    generation = data["generation"]
    if row["kind"] != KIND or type(generation) is not int or data["digest"] != digest:
        raise runs.Conflict("The preview changed or expired.")
    if row["reason"] == "event" and generation == row["generation"]:
        runs.wake(db, run, row["pending"], digest, secrets.token_hex(16))
    elif not (row["state"] == "queued" and row["reason"] == "resumed"
              and generation == row["generation"] - 1
              and runs.artifact(db, run, generation) == proposal):
        # A crash between wake and claim can only resume the exact same check.
        raise runs.Conflict("The preview changed or expired.")
    job = _claim(db, run, 1)
    report = dict(kind=KIND, digest=digest, edited=changed.digest,
                  syntax_errors=len(errors), undo_exact=edit.undo(changed) == base,
                  external_tests_run=0, verification="Python AST parse and in-memory undo only")
    passed = not errors and report["undo_exact"]
    verify()
    runs.finish(db, job, report, verified=passed)
    result = dict(_status(db, run), diagnostics=errors)
    if passed:
        result["content"] = changed.content(path)
    return result
