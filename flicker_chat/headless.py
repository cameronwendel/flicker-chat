"""One JSON command per invocation. Local rehearsals and explicit snapshot edits."""
import json
import sys

from . import runs, snapshot_job, worker


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return fields


def execute(db, verify, *, source=None, output=None):
    source = sys.stdin.buffer if source is None else source
    output = sys.stdout if output is None else output

    def emit(**fields):
        print(json.dumps(dict(version=1, **fields), separators=(",", ":"), allow_nan=False),
              file=output, flush=True)
    try:
        raw = source.readline(9217)
        if len(raw) > 9216:
            raise ValueError
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        if type(data) is not dict or (len(raw) > 8192 and data.get("operation") != "check"):
            raise ValueError
        if "run" in data and type(data["run"]) is not str:
            raise ValueError
        verify()
        runs.sweep(db, restart=True)
        op = data["operation"]
        if op in ("inspect", "plan", "check") or (op in ("status", "cancel") and
                runs.get(db, data["run"])["kind"] == snapshot_job.KIND):
            result = snapshot_job.request(db, data, verify)
        else:
            result = worker.request(db, data)
        if data["operation"] in {"submit", "resume"}:
            # Do not run other clients' work merely because a CLI job arrived.
            if result["state"] == "queued":
                worker.advance(db, verify, run=result["run"])
                result = worker.status(db, result["run"])
        for event in result.pop("events"):
            emit(type="event", event=event)
        emit(type="status", **{k: v for k, v in result.items() if k != "version"})
        return {"inspected": 0, "listed": 0, "succeeded": 0, "waiting": 2, "blocked": 2, "uncertain": 4}.get(result["state"], 3)
    except (ValueError, LookupError, TypeError, RuntimeError, OverflowError):
        emit(type="status", state="failed", reason="invalid_or_unavailable_run")
        return 3
