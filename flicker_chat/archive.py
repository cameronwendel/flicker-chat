"""Read-only archive browsing, independent of the conversation request builder."""

import re
import secrets
import sqlite3
from datetime import date, datetime, time, timedelta
from unicodedata import normalize
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import chat_projects

_PAGE = 25
_EXCERPT = 240


def install(db):
    """Install under the caller's transaction. Existing timestamps stay unknown."""
    for table, columns in (
        ("threads", {"created_ms": "INTEGER"}),
        ("turns", {"started_ms": "INTEGER", "completed_ms": "INTEGER",
                   "provider": "TEXT", "model": "TEXT"}),
    ):
        present = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        for name, kind in columns.items():
            if name not in present:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
    db.execute("CREATE INDEX IF NOT EXISTS archive_dates ON turns(started_ms, id)")
    db.execute("CREATE INDEX IF NOT EXISTS archive_thread_dates ON turns(thread, started_ms, id)")
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='archive_fts'").fetchone()
    db.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS archive_fts USING fts5(
            user, assistant, content='turns', content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        )
    """)
    add = "INSERT INTO archive_fts(rowid,user,assistant) VALUES(new.id,new.user,new.assistant);"
    remove = """INSERT INTO archive_fts(archive_fts,rowid,user,assistant)
                VALUES('delete',old.id,old.user,old.assistant);"""
    for action, event, body in (
        ("insert", "INSERT", add),
        ("delete", "DELETE", remove),
        ("update", "UPDATE OF id,user,assistant", remove + add),
    ):
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS archive_{action}
                       AFTER {event} ON turns BEGIN {body} END""")
    if not exists:
        db.execute("INSERT INTO archive_fts(archive_fts) VALUES('rebuild')")


def check(db, repair=False):
    """Verify both the FTS index and agreement with turns. Never commit here."""
    try:
        db.execute("INSERT INTO archive_fts(archive_fts,rank) VALUES('integrity-check',1)")
    except sqlite3.DatabaseError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_CORRUPT_VTAB:
            raise
        if not repair:
            return False
        db.execute("INSERT INTO archive_fts(archive_fts) VALUES('rebuild')")
        return check(db)
    return True


def _midnight(value, zone, next_day=False):
    try:
        day = date.fromisoformat(value)
        if day.isoformat() != value:
            raise ValueError()
        if next_day:
            day += timedelta(days=1)
        return int(datetime.combine(day, time.min, tzinfo=zone).timestamp()) * 1000
    except (ValueError, OverflowError, OSError):
        raise ValueError("Choose a valid date in YYYY-MM-DD format.") from None


def _terms(query):
    # Only Unicode words enter the expression, including quoted FTS operators as data.
    words = dict.fromkeys(re.findall(r"[^\W_]+", normalize("NFC", query)))
    if not words:
        raise ValueError("Use literal search for punctuation.")
    if len(words) > 64:
        raise ValueError("Search for at most 64 distinct terms.")
    return " OR ".join(f'"{word}"' for word in words)


_REPLACEMENT = """
    LEFT JOIN supersessions s ON s.thread=t.thread AND s.older_id=t.id
    LEFT JOIN turns newer ON newer.thread=t.thread AND newer.id=s.newer_id
"""


def _result(row, role, position, length):
    text = row[role]
    width = max(_EXCERPT, length)
    start = max(0, min(position - (width - length) // 2, len(text) - width))
    end = min(start + width, len(text))
    return dict(thread=row["thread"], title=row["title"], seq=row["seq"],
                started_ms=row["started_ms"], mode=row["mode"], role=role,
                superseded_by_seq=row["superseded_by_seq"], excerpt=text[start:end],
                start=start, end=end)


def search(db, key, *, query="", scope="thread", match="terms", date_from="", date_to="",
           zone="UTC", undated=False, offset=0, sort="relevance", project=None):
    """Find one attributed excerpt per exchange. Literal search scans scoped originals."""
    if not all(isinstance(x, str) for x in (query, date_from, date_to, zone)):
        raise ValueError("Expected text search and date fields.")
    if scope not in ("thread", "all") or match not in ("terms", "literal"):
        raise ValueError("Invalid search scope or match mode.")
    if sort not in ("relevance", "newest") or type(offset) is not int or not 0 <= offset < 2**63:
        raise ValueError("Invalid sort or page offset.")
    if type(undated) is not bool or (undated and (date_from or date_to)):
        raise ValueError("Choose either a date range or undated exchanges.")
    if len(query) > 4096:
        raise ValueError("Search for at most 4,096 characters.")
    try:
        tz = ZoneInfo(zone)
    except (ValueError, ZoneInfoNotFoundError, OSError):
        raise ValueError("Choose a valid IANA time zone.") from None

    params = {}
    if scope == "thread":
        if not isinstance(key, str) or not key:
            raise ValueError("Choose a conversation.")
        filters = ["t.thread=:thread"]
        params["thread"] = key
    else:
        project = chat_projects.membership(db, key) if key else project
        if project:
            chat_projects.get(db, project)
            filters = ["t.mode != 'sample'", "t.thread IN (SELECT thread FROM project_chats WHERE project=:project)"]
            params["project"] = project
        else:
            filters = ["t.mode != 'sample'", chat_projects.personal_clause(db, "t.thread")]
    if undated:
        filters.append("t.started_ms IS NULL")
    if date_from:
        params["first"] = _midnight(date_from, tz)
        filters.append("t.started_ms >= :first")
    if date_to:
        params["until"] = _midnight(date_to, tz, next_day=True)
        filters.append("t.started_ms < :until")
    if date_from and date_to and date_from > date_to:
        raise ValueError("The start date must not follow the end date.")

    join = marks = ""
    order = "t.started_ms DESC, t.id DESC"
    literal = None
    if match == "terms" and query.strip():
        params["terms"] = _terms(query)
        join = "JOIN archive_fts ON archive_fts.rowid=t.id"
        filters.append("archive_fts MATCH :terms")
        # A fresh delimiter distinguishes hits from markup or control characters
        # in the source. Only raw source slices are returned to the browser.
        params["marker"] = "\x01" + secrets.token_hex(16) + "\x02"
        marks = """, highlight(archive_fts,0,:marker,:marker) AS marked_user,
                     highlight(archive_fts,1,:marker,:marker) AS marked_assistant"""
        if sort == "relevance":
            order = "bm25(archive_fts, 2, 1), " + order
    elif match == "literal" and query:
        literal = re.compile(re.escape(query), re.IGNORECASE)

    # Literal matches can include whitespace and punctuation that FTS never stores.
    # Stream them in date order, applying the offset only to verified matches.
    limit = ""
    if literal is None:
        limit = "LIMIT :limit OFFSET :offset"
        params.update(limit=_PAGE + 1, offset=offset)
    rows = db.execute(f"""
        SELECT t.thread,h.title,t.seq,t.started_ms,t.mode,t.user,t.assistant,
               newer.seq AS superseded_by_seq {marks}
        FROM turns t JOIN threads h ON h.id=t.thread {join}
        {_REPLACEMENT}
        WHERE {" AND ".join(filters)}
        ORDER BY {order} {limit}
    """, params)
    results = []
    for row in rows:
        for role in ("user", "assistant"):
            position = length = 0
            if literal is not None:
                hit = literal.search(row[role])
                if not hit:
                    continue
                if offset:
                    offset -= 1
                    break
                position, length = hit.start(), len(hit.group())
            elif marks:
                parts = row["marked_" + role].split(params["marker"], 2)
                if len(parts) < 3:
                    continue
                # SQLite highlight() can omit text after an embedded NUL.
                position = row[role].find(parts[1], len(parts[0]))
                length = len(parts[1])
            results.append(_result(row, role, position, length))
            break
        if len(results) > _PAGE:
            break
    return dict(results=results[:_PAGE], more=len(results) > _PAGE)


def around(db, key, seq):
    """Resolve a conversation-local sequence directly, even outside the current page."""
    if not isinstance(key, str) or type(seq) is not int or not 0 < seq < 2**63:
        raise ValueError("Invalid conversation or turn number.")
    rows = db.execute(f"""
        SELECT h.title,t.*,newer.seq AS superseded_by_seq
        FROM turns t JOIN threads h ON h.id=t.thread
        {_REPLACEMENT}
        WHERE t.thread=? AND t.seq BETWEEN ? AND ?
        ORDER BY t.seq
    """, (key, seq - 2, min(seq + 2, 2**63 - 1)))
    turns = [dict(row) for row in rows]
    if not any(row["seq"] == seq for row in turns):
        raise LookupError("Source not found")
    title = turns[0]["title"]
    for turn in turns:
        del turn["title"]
    return dict(thread=key, title=title, seq=seq, turns=turns)
