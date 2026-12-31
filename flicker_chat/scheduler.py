"""Local, opt-in triggers. Fires create approval waits, never executable jobs.

All management functions and the current-profile map must be supplied by the
trusted owner process. Event tokens authenticate only a single local inbox.
There is no listener, dispatch, spend authorization or catch-up replay here.
Daily wall times use the first occurrence of a fold and skip DST gaps.
"""
import hashlib
import hmac
import json
import secrets
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import runs


class SchedulerDenied(RuntimeError):
    """A trigger or inbox request was not admitted."""


def install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS agent_schedules(
        id TEXT PRIMARY KEY, profile TEXT NOT NULL, revision TEXT NOT NULL,
        zone TEXT NOT NULL, hour INTEGER NOT NULL, minute INTEGER NOT NULL,
        next_ms INTEGER NOT NULL, expires_ms INTEGER NOT NULL, state TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS agent_trigger_fires(
        source TEXT NOT NULL, fire TEXT NOT NULL, digest TEXT NOT NULL,
        run_id TEXT NOT NULL REFERENCES runs(id), PRIMARY KEY(source,fire))""")
    db.execute("""CREATE TABLE IF NOT EXISTS agent_inboxes(
        id TEXT PRIMARY KEY, profile TEXT NOT NULL, revision TEXT NOT NULL,
        token_hash TEXT NOT NULL, expires_ms INTEGER NOT NULL, state TEXT NOT NULL)""")


def _text(value):
    if type(value) is not str or not 0 < len(value) <= 128:
        raise SchedulerDenied("Invalid trigger identity.")
    return value


def _ms(value):
    if type(value) is not int or not 0 <= value <= 253402300799000:
        raise SchedulerDenied("Invalid wall clock.")
    return value


def _zone(name):
    try:
        return ZoneInfo(_text(name))
    except (ZoneInfoNotFoundError, ValueError):
        raise SchedulerDenied("Unknown time zone.") from None


def next_daily(after_ms, zone, hour, minute):
    """First valid local daily occurrence strictly after the supplied instant."""
    _ms(after_ms)
    tz = _zone(zone)
    if type(hour) is not int or not 0 <= hour <= 23 or type(minute) is not int or not 0 <= minute <= 59:
        raise SchedulerDenied("Invalid daily time.")
    try:
        local = datetime.fromtimestamp(after_ms / 1000, timezone.utc).astimezone(tz)
        for offset in range(370):
            day = local.date() + timedelta(days=offset)
            naive = datetime(day.year, day.month, day.day, hour, minute)
            candidates = []
            for fold in (0, 1):
                instant = naive.replace(tzinfo=tz, fold=fold).astimezone(timezone.utc)
                if instant.astimezone(tz).replace(tzinfo=None) == naive:
                    candidates.append(int(instant.timestamp()) * 1000)
            # A repeated wall time fires only at its first occurrence.
            if candidates and min(candidates) > after_ms:
                return min(candidates)
    except (OverflowError, OSError, ValueError):
        pass
    raise SchedulerDenied("No supported next daily occurrence.")


def create_schedule(db, id, profile, revision, *, zone, hour, minute, now_ms, expires_ms):
    """Create paused. Activation is a separate trusted owner operation."""
    for value in (id, profile, revision):
        _text(value)
    if _ms(expires_ms) <= _ms(now_ms):
        raise SchedulerDenied("Schedule already expired.")
    next_ms = next_daily(now_ms, zone, hour, minute)
    with runs.transaction(db):
        if db.execute("SELECT 1 FROM agent_schedules WHERE id=?", (id,)).fetchone():
            raise SchedulerDenied("Schedule already exists.")
        db.execute("INSERT INTO agent_schedules VALUES(?,?,?,?,?,?,?,?, 'paused')",
                   (id, profile, revision, zone, hour, minute, next_ms, expires_ms))


def activate(db, id, *, revision, now_ms):
    _text(id)
    _text(revision)
    _ms(now_ms)
    with runs.transaction(db):
        row = db.execute("SELECT * FROM agent_schedules WHERE id=?", (id,)).fetchone()
        if not row or row["revision"] != revision or row["expires_ms"] <= now_ms:
            raise SchedulerDenied("Schedule expired or revision changed.")
        nxt = next_daily(now_ms, row["zone"], row["hour"], row["minute"])
        db.execute("UPDATE agent_schedules SET state='active',next_ms=? WHERE id=?", (nxt, id))


def pause(db, id):
    with runs.transaction(db):
        if db.execute("UPDATE agent_schedules SET state='paused' WHERE id=?", (_text(id),)).rowcount != 1:
            raise SchedulerDenied("Unknown schedule.")


def _waiting_run(db, source, fire, digest, profile, revision, now_ms):
    existing = db.execute("SELECT digest,run_id FROM agent_trigger_fires WHERE source=? AND fire=?",
                          (source, fire)).fetchone()
    if existing:
        if existing[0] != digest:
            raise SchedulerDenied("Trigger identity reused with different content.")
        return existing[1]
    submission = "trigger:" + hashlib.sha256(json.dumps([source, fire]).encode()).hexdigest()
    if db.execute("SELECT 1 FROM runs WHERE submission=?", (submission,)).fetchone():
        raise SchedulerDenied("Trigger submission identity already occupied.")
    run = secrets.token_hex(16)
    db.execute("""INSERT INTO runs VALUES(?,?,?,'queued',0,NULL,NULL,?,0,8,300000,
                  'submitted',NULL,NULL,?)""",
               (run, submission, "trigger_approval", now_ms + 300000, now_ms))
    row = runs.get(db, run)
    runs._event(db, row)
    proposal = dict(source=source, fire=fire, digest=digest, profile=profile, revision=revision)
    runs._move(db, row, "waiting", "approval", now_ms, pending=secrets.token_hex(16),
               expected=hashlib.sha256(runs._value(proposal)).hexdigest(), artifact=proposal)
    db.execute("INSERT INTO agent_trigger_fires VALUES(?,?,?,?)", (source, fire, digest, run))
    return run


def tick(db, *, now_ms, profiles):
    """Fire at most once per due schedule. Skip fires over 60 seconds late."""
    _ms(now_ms)
    created = []
    with runs.transaction(db):
        rows = db.execute("SELECT * FROM agent_schedules WHERE state='active' AND next_ms<=?",
                          (now_ms,)).fetchall()
        for row in rows:
            if row["expires_ms"] <= now_ms:
                db.execute("UPDATE agent_schedules SET state='expired' WHERE id=?", (row["id"],))
                continue
            if profiles.get(row["profile"]) != row["revision"]:
                db.execute("UPDATE agent_schedules SET state='paused' WHERE id=?", (row["id"],))
                continue
            if now_ms - row["next_ms"] <= 60000:
                fire = str(row["next_ms"])
                digest = hashlib.sha256(json.dumps([row["profile"], row["revision"]]).encode()).hexdigest()
                created.append(_waiting_run(db, "schedule:" + row["id"], fire, digest,
                                            row["profile"], row["revision"], now_ms))
            nxt = next_daily(now_ms, row["zone"], row["hour"], row["minute"])
            db.execute("UPDATE agent_schedules SET next_ms=? WHERE id=?", (nxt, row["id"]))
    return created


def create_inbox(db, id, profile, revision, *, now_ms, expires_ms):
    """Create a scoped local inbox. Return the token once to its trusted owner."""
    for value in (id, profile, revision):
        _text(value)
    if _ms(expires_ms) <= _ms(now_ms):
        raise SchedulerDenied("Inbox already expired.")
    token = secrets.token_hex(32)
    digest = hashlib.sha256(token.encode()).hexdigest()
    with runs.transaction(db):
        if db.execute("SELECT 1 FROM agent_inboxes WHERE id=?", (id,)).fetchone():
            raise SchedulerDenied("Inbox already exists.")
        db.execute("INSERT INTO agent_inboxes VALUES(?,?,?,?,?,'active')",
                   (id, profile, revision, digest, expires_ms))
    return token


def revoke_inbox(db, id):
    with runs.transaction(db):
        if db.execute("UPDATE agent_inboxes SET state='revoked' WHERE id=?", (_text(id),)).rowcount != 1:
            raise SchedulerDenied("Unknown inbox.")


def receive(db, id, token, event_id, payload, *, now_ms, profiles):
    """Authenticate a local event and enqueue only an approval wait.

    Payload is bounded and hashed, never interpreted as instructions or stored.
    """
    _text(id)
    _text(event_id)
    _ms(now_ms)
    if type(token) is not str or len(token) != 64:
        raise SchedulerDenied("Inbox authentication failed.")
    digest = hashlib.sha256(runs._value(payload)).hexdigest()
    with runs.transaction(db):
        row = db.execute("SELECT * FROM agent_inboxes WHERE id=?", (id,)).fetchone()
        if (not row or row["state"] != "active" or row["expires_ms"] <= now_ms
                or not hmac.compare_digest(row["token_hash"], hashlib.sha256(token.encode()).hexdigest())
                or profiles.get(row["profile"]) != row["revision"]):
            raise SchedulerDenied("Inbox authentication or revision check failed.")
        return _waiting_run(db, "inbox:" + id, event_id, digest, row["profile"], row["revision"], now_ms)


def validate_trigger(db, run, *, now_ms, profiles):
    """Recheck the source before owner wake and again in the claim predicate.

    Revocation/expiry invalidates pending fires as well as future arrivals.
    This check grants no execution authority.
    """
    _ms(now_ms)
    rows = db.execute("SELECT source FROM agent_trigger_fires WHERE run_id=?", (run,)).fetchall()
    if len(rows) != 1:
        raise SchedulerDenied("Trigger source is missing or ambiguous.")
    source = rows[0][0]
    if source.startswith("schedule:"):
        row = db.execute("SELECT profile,revision,expires_ms,state FROM agent_schedules WHERE id=?",
                         (source[len("schedule:"):],)).fetchone()
        active = row and row["state"] == "active"
    elif source.startswith("inbox:"):
        row = db.execute("SELECT profile,revision,expires_ms,state FROM agent_inboxes WHERE id=?",
                         (source[len("inbox:"):],)).fetchone()
        active = row and row["state"] == "active"
    else:
        raise SchedulerDenied("Unknown trigger source.")
    if not active or row["expires_ms"] <= now_ms or profiles.get(row["profile"]) != row["revision"]:
        raise SchedulerDenied("Trigger expired, revoked or changed.")
    return True
