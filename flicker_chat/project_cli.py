"""Operate on a private, managed copy. Project paths never name host files."""
import argparse
import hashlib
import json
import secrets
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from . import backup, memory, project_memory, project_store, providers, runtime_startup
from .headless import _unique
from .native_runtime import python_diagnostics
from .owner import Owner
from .workspace_edits import EditPlan

_MAX_COMMAND = 8 * 1024 * 1024


def _fields(data, *names):
    if set(data) != {"operation", *names}:
        raise ValueError("Unexpected command fields.")


def _summary(snapshot, revision):
    return dict(project=snapshot.project_id, revision=revision, digest=snapshot.digest)


def _preview(snapshot, revision, edit):
    changed = edit.apply(snapshot)
    change = dict(**_summary(snapshot, revision), path=edit.path, content=edit.replacement)
    raw = json.dumps(change, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    errors = ()
    if edit.path.endswith(".py"):
        errors = python_diagnostics(changed, edit.path)
    return dict(state="preview", diff=edit.preview(snapshot), diagnostics=errors,
                candidate=changed.digest, external_tests_run=0,
                apply=None if errors else dict(operation="apply", **change, review=digest))


def _local_edit(db, snapshot, revision, original_goal, options, verify, selection):
    from . import local_planner
    from .__main__ import _open_archive, _verify_current_archive
    if not options.agent_db or not options.model or not options.port:
        raise ValueError("Explicit agent archive, model and port required.")
    goal = project_memory.pack(db, snapshot, original_goal, selection)
    if type(goal) is not str or not goal.strip() or len(goal.encode()) > 2048:
        raise ValueError("Invalid planning goal.")
    with backup.lease(options.agent_db) as archive:
        _verify_current_archive(archive.path, agent_mode=True)
        pair = runtime_startup.startup(archive)

        def check():
            verify()
            if runtime_startup.association(archive) != pair[1]:
                raise RuntimeError("Archive association changed.")
            pair[0].assert_association(pair[1])
            if project_store.revision(db, snapshot.project_id) != revision:
                raise RuntimeError("Project changed.")
            if project_store.load(db, snapshot.project_id).digest != snapshot.digest:
                raise RuntimeError("Snapshot changed.")
            if project_memory.pack(db, snapshot, original_goal, selection) != goal:
                raise RuntimeError("Selected notes changed.")
            return local_planner.Binding(options.model, options.port, snapshot.digest, str(revision))

        transport = providers.transport_policy(offline_only=True)
        owner = Owner(transport, pair, verify=check)
        with providers.use_transport_policy(transport), _open_archive(archive) as receipts:
            plan = local_planner.plan(snapshot, goal, model=options.model, port=options.port,
                                      input_limit=8192, max_output=512, check_live=check, owner=owner,
                                      receipt_db=receipts)
        check()
        return dict(_preview(snapshot, revision, plan.edit), rounds=plan.rounds)


def _command(db, data, options, verify):
    op = data["operation"]
    project = data["project"]
    if type(project) is not str:
        raise ValueError("Invalid project.")
    verify()
    version = project_store.revision(db, project)
    current = project_store.load(db, project)
    if version != project_store.revision(db, project):
        raise RuntimeError("Project changed during read.")
    if op == "export":
        _fields(data, "project")
        return dict(state="exported", **_summary(current, version), files=dict(current.files))
    if op == "inspect":
        from .snapshot_job import _inspect
        if "files" in data:
            raise ValueError("Unexpected file input.")
        request = dict(data, files=dict(current.files))
        del request["project"]
        result = _inspect(request)
        del result["base"], result["events"]
        return dict(result, **_summary(current, version))
    if op == "notes":
        _fields(data, "project")
        return dict(state="listed", **_summary(current, version), notes=project_memory.inventory(db, current))
    if op == "remember":
        fields = ("text",) if "text" in data else ("path", "start", "end")
        _fields(data, "project", "revision", *fields)
        key = project_memory.remember(db, project, data["revision"], **{k: data[k] for k in fields})
        return dict(state="saved", id=key)
    if op == "forget":
        _fields(data, "project", "id")
        project_memory.forget(db, project, data["id"])
        return dict(state="removed")
    if op == "plan":
        _fields(data, "project", "goal", *(["notes"] if "notes" in data else []))
        return _local_edit(db, current, version, data["goal"], options, verify, data.get("notes", []))
    if op == "preview":
        if "find" in data:
            _fields(data, "project", "path", "find", "replacement")
            edit = EditPlan.replace_block(current, data["path"], data["find"], data["replacement"])
        else:
            _fields(data, "project", "path", "start", "end", "replacement")
            edit = EditPlan.replace_lines(current, data["path"], data["start"], data["end"], data["replacement"])
        return _preview(current, version, edit)
    if (type(data.get("revision")) is not int or data["revision"] != version
            or data.get("digest") != current.digest):
        raise ValueError("Stale revision.")
    if op == "apply":
        _fields(data, "project", "revision", "digest", "review", "path", "content")
        path = data["path"]
        edit = EditPlan(project, current.digest, path, current.content(path), data["content"])
        if edit.original == edit.replacement or _preview(current, version, edit)["apply"] != data:
            raise ValueError("Invalid edit receipt.")
        verify()
        saved = project_store.apply(db, project, edit, expected_revision=version)
    elif op == "undo":
        _fields(data, "project", "revision", "digest")
        verify()
        saved = project_store.undo(db, project, current.digest, expected_revision=version)
    else:
        raise ValueError("Unknown operation.")
    return dict(state="applied" if op == "apply" else "undone",
                **_summary(saved, project_store.revision(db, project)), external_tests_run=0)


def execute(options, data):
    if type(data) is not dict:
        raise ValueError("Expected command.")
    with backup.lease(options.store) as lease:
        if data["operation"] == "import":
            _fields(data, "files")
            if lease.path.exists():
                raise ValueError("Use a fresh store.")
            project = secrets.token_hex(16)
            with tempfile.TemporaryDirectory(dir=lease.path.parent) as stage:
                path = Path(stage) / "project.sqlite3"
                path.touch(mode=0o600, exist_ok=False)
                with closing(memory.connect(path)) as db:
                    project_store.install(db)
                    snapshot = project_store.create(db, project, data["files"])
                    version = project_store.revision(db, project)
                lease.publish_new(path)
            return dict(state="imported", **_summary(snapshot, version))
        backup._identity(lease.path)
        with closing(memory.connect(lease.path.as_uri() + "?mode=rw", uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            return _command(db, data, options, lease.assert_identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--agent-db", type=Path, help="Existing agent archive for interactive planning only")
    parser.add_argument("--model")
    parser.add_argument("--port", type=int)
    options = parser.parse_args()
    try:
        raw = sys.stdin.buffer.readline(_MAX_COMMAND + 1)
        if len(raw) > _MAX_COMMAND:
            raise ValueError("Oversized command.")
        data = json.loads(raw.decode(), object_pairs_hook=_unique)
        result = execute(options, data)
    except (ValueError, RuntimeError, TypeError, LookupError, OverflowError, OSError, sqlite3.Error):
        print(json.dumps(dict(state="failed", reason="invalid_or_unavailable_project_operation")))
        return 3
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
