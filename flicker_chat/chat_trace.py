"""Bounded, local, content-free diagnostics for native chat attempts."""
import time
import uuid

from . import privacy_policy

MAX_ATTEMPTS = 500
MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000


def install(db):
    privacy_policy.install(db)
    db.execute("""CREATE TABLE IF NOT EXISTS chat_attempts(
        id TEXT PRIMARY KEY, thread TEXT REFERENCES threads(id) ON DELETE CASCADE,
        turn_id INTEGER REFERENCES turns(id) ON DELETE CASCADE,
        started_ms INTEGER NOT NULL, completed_ms INTEGER, status TEXT NOT NULL,
        provider TEXT, model TEXT, request_sha256 TEXT, input_tokens INTEGER,
        output_tokens INTEGER, cached_input_tokens INTEGER, finish_reason TEXT,
        cache_write_tokens INTEGER, reported_cost_usd REAL, assembly_sha256 TEXT,
        input_size INTEGER, input_unit TEXT, input_limit INTEGER, output_reserve INTEGER,
        source_count INTEGER, imported_source TEXT REFERENCES imported_chats(id) ON DELETE SET NULL
    )""")


def available(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chat_attempts'").fetchone() is not None


def prune(db, now_ms):
    days = privacy_policy.read(db)["retention_days"]
    if not days:
        clear(db)
        return
    cutoff = now_ms - days * (MAX_AGE_MS // 30)
    db.execute("DELETE FROM chat_attempts WHERE started_ms < ?", (cutoff,))
    db.execute("""DELETE FROM chat_attempts WHERE id NOT IN
               (SELECT id FROM chat_attempts ORDER BY started_ms DESC, rowid DESC LIMIT ?)""",
               (MAX_ATTEMPTS,))


def start(db, thread, provider, model, started_ms):
    if not privacy_policy.read(db)["retention_days"]:
        return None
    ident = uuid.uuid4().hex
    db.execute("INSERT INTO chat_attempts(id, thread, started_ms, status, provider, model) VALUES(?,?,?,?,?,?)",
               (ident, thread, started_ms, "pending", provider, model))
    prune(db, started_ms)
    return ident


def finish(db, ident, status, metadata, *, thread=None, turn_id=None):
    if ident is None:
        return
    # A replay may supply historical timestamps. Anchor the receipt to the exact
    # committed answer, leaving its source clock untouched.
    completed_ms = (db.execute("SELECT completed_ms FROM turns WHERE id=? AND thread=?",
                               (turn_id, thread)).fetchone()[0] if turn_id is not None
                    else int(time.time() * 1000))
    db.execute("""UPDATE chat_attempts SET status=?, completed_ms=?, thread=?, turn_id=?,
               request_sha256=?, input_tokens=?, output_tokens=?, cached_input_tokens=?, finish_reason=?,
               cache_write_tokens=?, reported_cost_usd=?, assembly_sha256=?, input_size=?,
               input_unit=?, input_limit=?, output_reserve=?, source_count=?, imported_source=?
               WHERE id=?""", (status, completed_ms, thread, turn_id,
               metadata.get("request_sha256"), metadata.get("input_tokens"),
               metadata.get("output_tokens"), metadata.get("cached_input_tokens"),
               metadata.get("finish_reason"), metadata.get("cache_write_tokens"),
               metadata.get("reported_cost_usd"), metadata.get("assembly_sha256"), metadata.get("input_size"),
               metadata.get("input_unit"), metadata.get("input_limit"), metadata.get("output_reserve"),
               metadata.get("source_count"), metadata.get("imported_source") if turn_id else None, ident))


def public_status(status):
    return status + "_or_interrupted" if status in ("pending", "embedding_pending") else status


def recent(db):
    prune(db, time.time_ns() // 1000000)
    rows = db.execute("SELECT * FROM chat_attempts ORDER BY started_ms DESC, rowid DESC").fetchall()
    columns = [d[0] for d in db.execute("SELECT * FROM chat_attempts LIMIT 0").description]
    result = [dict(zip(columns, row)) for row in rows]
    for item in result:
        item["status"] = public_status(item["status"])
    return result


def clear(db):
    db.execute("DELETE FROM chat_attempts")
