"""Explicit corrections and follow-ups linked to their original exchanges."""

import sqlite3


def install(db: sqlite3.Connection) -> None:
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS ledger_turns ON turns(thread, id)")
    db.execute("""
        CREATE TABLE IF NOT EXISTS supersessions(
            thread TEXT NOT NULL,
            older_id INTEGER NOT NULL,
            newer_id INTEGER NOT NULL,
            PRIMARY KEY(thread, older_id),
            CHECK(older_id != newer_id),
            FOREIGN KEY(thread, older_id) REFERENCES turns(thread, id) ON DELETE CASCADE,
            FOREIGN KEY(thread, newer_id) REFERENCES turns(thread, id) ON DELETE CASCADE
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS ledger_replacements ON supersessions(thread, newer_id)")
    db.execute("""
        CREATE TABLE IF NOT EXISTS retained_passages(
            id INTEGER PRIMARY KEY, thread TEXT NOT NULL,
            source_id INTEGER NOT NULL, replacement_id INTEGER NOT NULL,
            selection TEXT NOT NULL,
            FOREIGN KEY(thread, source_id) REFERENCES turns(thread, id) ON DELETE CASCADE,
            FOREIGN KEY(thread, replacement_id) REFERENCES turns(thread, id) ON DELETE CASCADE
        )
    """)

    db.execute("""
        CREATE TABLE IF NOT EXISTS followups(
            thread TEXT NOT NULL,
            source_id INTEGER NOT NULL,
            kind TEXT NOT NULL CHECK(kind IN ('question', 'commitment')),
            resolved_by INTEGER,
            PRIMARY KEY(thread, source_id),
            FOREIGN KEY(thread, source_id) REFERENCES turns(thread, id) ON DELETE CASCADE,
            FOREIGN KEY(thread, resolved_by) REFERENCES turns(thread, id) ON DELETE CASCADE
        )
    """)


def _validate_id(turn_id: int) -> None:
    if type(turn_id) is not int or not -(2**63) <= turn_id < 2**63:
        raise ValueError("Turn IDs must be integers in the SQLite integer range.")


def _invalidate_affected(db, key, turn_id):
    # A confirmation is tied to the exact correction chain that existed at confirmation.
    # The caller owns the transaction: select the affected ids first, then delete
    # with plain DELETEs. A leading WITH...DELETE would run in autocommit under
    # sqlite3's legacy isolation handling, escaping a caller rollback that restores
    # the supersession change, while a plain DELETE joins (or starts) that
    # transaction. Never commit or BEGIN here.
    rows = db.execute("""
        WITH RECURSIVE ancestors(id) AS (
            SELECT ? UNION
            SELECT s.older_id FROM supersessions s JOIN ancestors a ON s.newer_id=a.id
            WHERE s.thread=?
        )
        SELECT id FROM retained_passages WHERE thread=? AND
            (source_id IN (SELECT id FROM ancestors) OR replacement_id=?)
    """, (turn_id, key, key, turn_id)).fetchall()
    affected = [row[0] for row in rows]
    # Chunk below SQLite's bound-variable limit; no commit between chunks, so
    # the whole invalidation stays atomic with the caller's transaction.
    for offset in range(0, len(affected), 500):
        chunk = affected[offset:offset + 500]
        placeholders = ",".join("?" * len(chunk))
        db.execute(
            f"DELETE FROM retained_passages WHERE thread=? AND id IN ({placeholders})",
            (key, *chunk),
        )


def supersede(db: sqlite3.Connection, key: str, older_id: int, newer_id: int) -> None:
    """Set the direct replacement, keeping both archived exchanges intact."""
    _validate_id(older_id)
    _validate_id(newer_id)
    previous = db.execute("SELECT newer_id FROM supersessions WHERE thread=? AND older_id=?", (key, older_id)).fetchone()
    result = db.execute("""
        INSERT INTO supersessions(thread, older_id, newer_id)
        SELECT older.thread, older.id, newer.id
        FROM turns AS older
        JOIN turns AS newer ON newer.thread = older.thread
        WHERE older.thread = ? AND older.id = ? AND newer.id = ? AND older.seq < newer.seq
        ON CONFLICT(thread, older_id) DO UPDATE SET newer_id = excluded.newer_id
    """, (key, older_id, newer_id))
    if result.rowcount == 0:
        rows = db.execute("SELECT id FROM turns WHERE thread = ? AND id IN (?, ?)",
                          (key, older_id, newer_id))
        if {row[0] for row in rows} != {older_id, newer_id}:
            raise LookupError("Source not found")
        raise ValueError("The replacement must be a later exchange in the conversation.")
    if previous is None or previous[0] != newer_id:
        _invalidate_affected(db, key, older_id)


def undo(db: sqlite3.Connection, key: str, older_id: int) -> None:
    """Remove one explicit replacement without changing the archive."""
    _validate_id(older_id)
    if db.execute("SELECT 1 FROM supersessions WHERE thread=? AND older_id=?", (key, older_id)).fetchone():
        _invalidate_affected(db, key, older_id)
    db.execute("DELETE FROM supersessions WHERE thread = ? AND older_id = ?", (key, older_id))


def links(db: sqlite3.Connection, key: str) -> dict[int, int]:
    return dict(db.execute("SELECT older_id, newer_id FROM supersessions WHERE thread = ?", (key,)))


def current(db: sqlite3.Connection, key: str, turn_id: int) -> int:
    """Find the final archived exchange in a replacement chain."""
    _validate_id(turn_id)
    row = db.execute("""
        WITH RECURSIVE chain(id) AS (
            SELECT id FROM turns WHERE thread = :thread AND id = :turn
            UNION ALL
            SELECT supersessions.newer_id
            FROM chain JOIN supersessions ON supersessions.older_id = chain.id
            WHERE supersessions.thread = :thread
        )
        SELECT chain.id
        FROM chain
        LEFT JOIN supersessions ON supersessions.thread = :thread AND supersessions.older_id = chain.id
        WHERE supersessions.older_id IS NULL
    """, {"thread": key, "turn": turn_id}).fetchone()
    if row is None:
        raise LookupError("Source not found")
    return row[0]


def track(db, key, source_id, kind, resolved_by=None):
    """Track a user message. A later exchange can close it without rewriting either."""
    if kind not in ("question", "commitment", None):
        raise ValueError("Choose a question or commitment.")
    if current(db, key, source_id) != source_id:
        raise ValueError("Track the current replacement instead.")
    if kind is None:
        db.execute("DELETE FROM followups WHERE thread=? AND source_id=?", (key, source_id))
        return
    if resolved_by is not None:
        if current(db, key, resolved_by) != resolved_by:
            raise ValueError("Select the current resolution.")
        later = db.execute("""
            SELECT 1 FROM turns s JOIN turns r ON s.thread = r.thread
            WHERE s.thread=? AND s.id=? AND r.id=? AND r.seq > s.seq
        """, (key, source_id, resolved_by)).fetchone()
        if not later:
            raise ValueError("Choose a later exchange to resolve this item.")
    db.execute("""
        INSERT INTO followups(thread, source_id, kind, resolved_by) VALUES(?,?,?,?)
        ON CONFLICT(thread, source_id) DO UPDATE SET kind=excluded.kind, resolved_by=excluded.resolved_by
    """, (key, source_id, kind, resolved_by))


def followups(db, key, source_id=None):
    """A replaced origin is hidden. Replacing its resolution reopens it for review."""
    if source_id is not None:
        _validate_id(source_id)
    rows = db.execute("""
        SELECT f.source_id, f.kind, s.seq, substr(s.user, 1, 140) AS preview,
               CASE WHEN changed.older_id IS NULL THEN f.resolved_by END AS resolved_by,
               CASE WHEN changed.older_id IS NULL THEN r.seq END AS resolved_seq,
               changed.older_id IS NOT NULL AS needs_review
        FROM followups f
        JOIN turns s ON s.thread=f.thread AND s.id=f.source_id
        LEFT JOIN turns r ON r.thread=f.thread AND r.id=f.resolved_by
        LEFT JOIN supersessions old ON old.thread=f.thread AND old.older_id=f.source_id
        LEFT JOIN supersessions changed ON changed.thread=f.thread AND changed.older_id=f.resolved_by
        WHERE f.thread=? AND old.older_id IS NULL AND (? IS NULL OR f.source_id=?)
        ORDER BY s.seq DESC
    """, (key, source_id, source_id))
    return [dict(row) for row in rows]
