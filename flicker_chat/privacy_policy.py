"""Archive-local diagnostic preferences. Call under the archive transaction."""
import time
import uuid


def install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS privacy_preferences(
        singleton INTEGER PRIMARY KEY CHECK(singleton=1),
        request_preview INTEGER NOT NULL CHECK(request_preview IN (0,1)),
        retention_days INTEGER NOT NULL CHECK(retention_days IN (0,1,7,30)),
        revision TEXT NOT NULL
    )""")


def read(db, *, allowed=True):
    # The first schema-3 build and legacy agent pairs have no preference row.
    row = None
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='privacy_preferences'").fetchone():
        row = db.execute("SELECT request_preview, retention_days, revision FROM privacy_preferences WHERE singleton=1").fetchone()
    preview, days, revision = row or (0, 30, "initial")
    return dict(request_preview=allowed and preview == 1, preview_allowed=allowed,
                retention_days=days, revision=revision)


def _save(db, preview, days):
    install(db)
    db.execute("INSERT OR REPLACE INTO privacy_preferences VALUES (1,?,?,?)",
               (int(preview), days, uuid.uuid4().hex))


def clear(db):
    from . import chat_trace
    policy = read(db)
    # Advance the revision to invalidate opt-ins observed by in-flight requests.
    _save(db, policy["request_preview"], policy["retention_days"])
    chat_trace.clear(db)
    db.execute("UPDATE threads SET trace=NULL WHERE trace IS NOT NULL")


def update(db, data, *, allowed=True):
    from . import chat_trace
    current = read(db)
    preview = data.get("request_preview")
    days = data.get("retention_days")
    if data.get("policy_revision") != current["revision"]:
        raise ValueError("Privacy settings changed. Reopen Privacy & data and review your choices.")
    if type(preview) is not bool or (preview and not allowed):
        raise ValueError("Choose an available request preview setting.")
    if type(days) is not int or days not in (0, 1, 7, 30):
        raise ValueError("Choose off, one, seven or thirty days for diagnostics.")
    now = time.time_ns() // 1_000_000
    # Expired attempts cannot become visible again by increasing the window.
    chat_trace.prune(db, now)
    _save(db, preview, days)
    chat_trace.prune(db, now)
    if not preview:
        db.execute("UPDATE threads SET trace=NULL WHERE trace IS NOT NULL")
