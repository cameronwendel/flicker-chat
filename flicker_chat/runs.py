"""Local durable work. Every transition and its receipt share a write transaction."""
import hashlib
import json
import secrets
import time
from contextlib import contextmanager


def install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS runs(
        id TEXT PRIMARY KEY, submission TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
        state TEXT NOT NULL, generation INTEGER NOT NULL, claim TEXT,
        lease_ms INTEGER, deadline_ms INTEGER NOT NULL, steps INTEGER NOT NULL,
        max_steps INTEGER NOT NULL, timeout_ms INTEGER NOT NULL, reason TEXT NOT NULL, pending TEXT,
        expected TEXT, updated_ms INTEGER NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS run_events(
        run_id TEXT NOT NULL REFERENCES runs(id), seq INTEGER NOT NULL,
        state TEXT NOT NULL, reason TEXT NOT NULL, ts_ms INTEGER NOT NULL,
        artifact_hash TEXT, wake_id TEXT UNIQUE, PRIMARY KEY(run_id,seq))""")
    db.execute("""CREATE TABLE IF NOT EXISTS run_artifacts(
        run_id TEXT NOT NULL REFERENCES runs(id), seq INTEGER NOT NULL,
        digest TEXT NOT NULL, size INTEGER NOT NULL, content BLOB NOT NULL,
        PRIMARY KEY(run_id,seq))""")
    db.execute("""CREATE TABLE IF NOT EXISTS run_budgets(
        envelope TEXT PRIMARY KEY, ceiling INTEGER NOT NULL CHECK(ceiling>=0))""")
    db.execute("""CREATE TABLE IF NOT EXISTS run_reservations(
        run_id TEXT NOT NULL REFERENCES runs(id), envelope TEXT NOT NULL REFERENCES run_budgets(envelope),
        action TEXT NOT NULL, amount INTEGER NOT NULL CHECK(amount>=0), status TEXT NOT NULL,
        PRIMARY KEY(run_id,envelope,action))""")
    from . import scheduler
    scheduler.install(db)


class Conflict(RuntimeError):
    """An obsolete worker, event or operator tried to advance a job."""


def _now():
    return time.time_ns() // 1_000_000


@contextmanager
def transaction(db):
    if db.in_transaction:
        raise RuntimeError("A run transition needs a short independent transaction.")
    with db:
        db.execute("BEGIN IMMEDIATE")
        yield


def _value(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(encoded) > 65536:
        raise ValueError("Artifact exceeds the 64 KiB limit.")
    return encoded


def _event(db, row, *, artifact=None, wake=None):
    digest = None
    if artifact is not None:
        content = _value(artifact)
        digest = hashlib.sha256(content).hexdigest()
        db.execute("INSERT INTO run_artifacts VALUES(?,?,?,?,?)",
                   (row["id"], row["generation"], digest, len(content), content))
    db.execute("INSERT INTO run_events VALUES(?,?,?,?,?,?,?)",
               (row["id"], row["generation"], row["state"], row["reason"],
                row["updated_ms"], digest, wake))


def get(db, run):
    row = db.execute("SELECT * FROM runs WHERE id=?", (run,)).fetchone()
    if row is None:
        raise LookupError("Unknown run.")
    return dict(row)


def events(db, run, after=-1):
    return [dict(r) for r in db.execute(
        "SELECT run_id,seq,state,reason,ts_ms,artifact_hash FROM run_events "
        "WHERE run_id=? AND seq>? ORDER BY seq LIMIT 200", (run, after))]


def artifact(db, run, seq):
    row = db.execute("""SELECT content,size,digest,artifact_hash FROM run_artifacts
        JOIN run_events USING(run_id,seq) WHERE run_id=? AND seq=?""", (run, seq)).fetchone()
    if not row:
        raise LookupError("Missing artifact.")
    content, size, digest, expected = row
    if len(content) != size or digest != expected or hashlib.sha256(content).hexdigest() != digest:
        raise Conflict("Artifact failed integrity checks.")
    return json.loads(content)


def replay(db, run, kind):
    """Read one consistent history and reconstruct public state without dispatch.

    Heartbeats can change updated_ms without advancing the event cursor. Never
    recreate a private claim or wake token from a public projection.
    """
    if db.in_transaction:
        raise RuntimeError("Replay requires an idle connection.")
    with db:
        db.execute("BEGIN")
        row = get(db, run)
        if row["kind"] != kind:
            raise LookupError("Unknown run.")
        history, artifacts = [], []
        after = -1
        while True:
            page = events(db, run, after)
            if not page:
                break
            for event in page:
                if event["seq"] != after + 1 or event["seq"] > 4 * row["max_steps"] + 4:
                    raise Conflict("Invalid run history.")
                if event["artifact_hash"]:
                    artifacts.append(artifact(db, run, event["seq"]))
                history.append(event)
                after = event["seq"]
        if (not history or history[0]["state"] != "queued" or after != row["generation"]
                or any(history[-1][field] != row[field] for field in ("state", "reason"))
                or sum(e["state"] == "running" for e in history) != row["steps"]):
            raise Conflict("Run state differs from its history.")
        return dict(run=run, state=history[-1]["state"], reason=history[-1]["reason"],
                    generation=after, updated_ms=row["updated_ms"], deadline_ms=row["deadline_ms"],
                    events=history, artifacts=artifacts)


def submit(db, kind, submission, *, max_steps=8, timeout_ms=300000, clock=_now):
    if (type(kind) is not str or not 0 < len(kind) <= 64 or
            type(submission) is not str or not 0 < len(submission) <= 128 or
            type(max_steps) is not int or not 1 <= max_steps <= 128 or
            type(timeout_ms) is not int or not 0 < timeout_ms <= 86400000):
        raise ValueError("Invalid job limits or identity.")
    with transaction(db):
        old = db.execute("SELECT id,kind,max_steps,timeout_ms FROM runs WHERE submission=?", (submission,)).fetchone()
        if old:
            if old[1] != kind or old[2] != max_steps or old[3] != timeout_ms:
                raise Conflict("Submission already bound to a different job.")
            return old[0]
        run, now = secrets.token_hex(16), clock()
        db.execute("""INSERT INTO runs VALUES(?,?,?,'queued',0,NULL,NULL,?,0,?,?,
                      'submitted',NULL,NULL,?)""",
                   (run, submission, kind, now + timeout_ms, max_steps, timeout_ms, now))
        _event(db, get(db, run))
        return run


def _move(db, row, state, reason, now, *, claim=None, lease=None, pending=None,
          expected=None, artifact=None, wake=None):
    changed = db.execute("""UPDATE runs SET state=?,reason=?,generation=generation+1,
        claim=?,lease_ms=?,pending=?,expected=?,updated_ms=?,steps=steps+?
        WHERE id=? AND generation=? AND state=? AND claim IS ?""",
        (state, reason, claim, lease, pending, expected, now, int(state == "running"),
         row["id"], row["generation"], row["state"], row["claim"]))
    if changed.rowcount != 1:
        raise Conflict("Run ownership changed.")
    updated = get(db, row["id"])
    _event(db, updated, artifact=artifact, wake=wake)
    return updated


def claim_next(db, kind, *, admit, clock=_now, lease_ms=15000, run=None):
    """admit is a synchronous, no-I/O predicate over trusted runtime facts."""
    if type(lease_ms) is not int or not 0 < lease_ms <= 60000:
        raise ValueError("Invalid lease.")
    with transaction(db):
        record = db.execute("SELECT * FROM runs WHERE state='queued' AND kind=? "
                            "AND (? IS NULL OR id=?) ORDER BY updated_ms,rowid LIMIT 1", (kind, run, run)).fetchone()
        if not record:
            return None
        row, now = dict(record), clock()
        if now >= row["deadline_ms"] or row["steps"] >= row["max_steps"]:
            _move(db, row, "failed", "budget_exhausted", now)
            return None
        if admit(dict(row)) is not True:
            _move(db, row, "blocked", "admission_denied", now)
            return None
        row = _move(db, row, "admitted", "checked", now)
        return _move(db, row, "running", "claimed", now, claim=secrets.token_hex(32),
                     lease=min(now + lease_ms, row["deadline_ms"]))


def _owned(db, job, now):
    row = get(db, job["id"])
    if (row["state"] != "running" or row["generation"] != job["generation"]
            or row["claim"] != job["claim"] or row["lease_ms"] <= now):
        raise Conflict("Worker claim expired or was revoked.")
    return row


def heartbeat(db, job, *, clock=_now):
    with transaction(db):
        now = clock()
        row = _owned(db, job, now)
        db.execute("UPDATE runs SET lease_ms=?,updated_ms=? WHERE id=?",
                   (min(now + 15000, row["deadline_ms"]), now, row["id"]))


def pause(db, job, proposal, *, reason="approval", clock=_now):
    if reason not in {"approval", "takeover", "event"}:
        raise ValueError("Unknown wait type.")
    with transaction(db):
        now = clock()
        row = _owned(db, job, now)
        return _move(db, row, "waiting", reason, now, pending=secrets.token_hex(16),
                     expected=hashlib.sha256(_value(proposal)).hexdigest(), artifact=proposal)


def wake(db, run, pending, expected, wake_id, *, clock=_now):
    """Trusted caller authenticates the owner or event source before calling."""
    with transaction(db):
        row, now = get(db, run), clock()
        if (row["state"] != "waiting" or pending != row["pending"] or expected != row["expected"]
                or type(wake_id) is not str or not 0 < len(wake_id) <= 128 or
                now >= row["deadline_ms"] or db.execute(
                    "SELECT 1 FROM run_events WHERE wake_id=?", (wake_id,)).fetchone()):
            raise Conflict("Stale or duplicate wake.")
        proposal = artifact(db, run, row["generation"])
        if hashlib.sha256(_value(proposal)).hexdigest() != expected:
            raise Conflict("Pending action does not match the stored proposal.")
        return _move(db, row, "queued", "resumed", now, wake=wake_id)


def finish(db, job, report, *, verified, clock=_now):
    with transaction(db):
        now = clock()
        row = _owned(db, job, now)
        row = _move(db, row, "reviewing", "receipt", now, artifact=report)
        if verified is True:
            return _move(db, row, "succeeded", "checks_passed", now)
        return _move(db, row, "failed", "verification_failed", now)


def cancel(db, run, *, clock=_now):
    with transaction(db):
        row = get(db, run)
        if row["state"] in ("cancelled", "succeeded", "failed", "uncertain"):
            return row
        row = _move(db, row, "cancel_requested", "owner_cancelled", clock())
        return _move(db, row, "cancelled", "owner_cancelled", clock())


def sweep(db, *, restart=False, clock=_now):
    """Reconcile dead claims. Never send ambiguous work back to the queue."""
    with transaction(db):
        now = clock()
        expired = db.execute("""SELECT * FROM runs WHERE
            (state='running' AND (? OR lease_ms<=?)) OR
            (state IN ('waiting','queued') AND (deadline_ms<=? OR
            (? AND state='waiting' AND reason IN ('approval','takeover'))))""",
                             (restart, now, now, restart)).fetchall()
        for row in expired:
            if row["state"] == "running":
                _move(db, row, "uncertain", "lost_worker", now)
            else:
                _move(db, row, "cancelled", "expired", now)
        return len(expired)
