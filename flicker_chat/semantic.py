"""Optional conversation-scoped recall using embeddings from a loopback server."""

import hashlib
import heapq
import http.client
import json
import math
import sqlite3
import struct
import time
from contextlib import closing
from itertools import islice

from . import chat_imports, chat_trace, egress, providers, recall

_BATCH_LIMIT = 32
_RECENT_TURNS = 3
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_MAX_DIMENSIONS = 8192
_ASSOCIATION_ANCHORS = 5
_ASSOCIATION_RESULTS = 3
# Character limits apply before adding the profile prefix or speaker labels.
_USER_LIMIT = 1200
_ASSISTANT_LIMIT = 800
_PREFIXES = {
    "plain": ("", ""),
    "minilm": ("", ""),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
    "qwen3": ("Instruct: Given a question about a conversation, retrieve relevant passages that answer the question\nQuery: ", ""),
    "bge": ("Represent this sentence for searching relevant passages: ", ""),
    "e5": ("query: ", "passage: "),
}


def install(db: sqlite3.Connection) -> None:
    """Leave legacy float64 embeddings intact. Each space pins its first valid width."""
    db.execute("""
        CREATE TABLE IF NOT EXISTS vector_spaces(
            space TEXT PRIMARY KEY,
            dimensions INTEGER NOT NULL CHECK(dimensions BETWEEN 1 AND 8192)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS vector_data(
            thread TEXT NOT NULL,
            space TEXT NOT NULL REFERENCES vector_spaces(space) ON DELETE CASCADE,
            turn_id INTEGER NOT NULL,
            source_hash BLOB NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY(thread, space, turn_id),
            FOREIGN KEY(thread, turn_id) REFERENCES turns(thread, id) ON DELETE CASCADE
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS vector_source ON vector_data(thread, turn_id)")
    db.execute("""
        CREATE TABLE IF NOT EXISTS vector_jobs(
            thread TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
            space TEXT NOT NULL,
            through_seq INTEGER NOT NULL,
            done_seq INTEGER NOT NULL DEFAULT 0,
            attempts INTEGER NOT NULL DEFAULT 0,
            retry_at REAL NOT NULL DEFAULT 0,
            token BLOB NOT NULL DEFAULT (randomblob(16)),
            PRIMARY KEY(thread, space)
        )
    """)
    db.execute("""
        CREATE INDEX IF NOT EXISTS vector_due ON vector_jobs(space, retry_at)
        WHERE done_seq < through_seq
    """)
    # Invalidate in-flight work as well as stored vectors on source changes.
    for event, name in (("UPDATE OF user, assistant", "edit"), ("DELETE", "delete")):
        db.execute(f"""
            CREATE TRIGGER IF NOT EXISTS vector_{name} AFTER {event} ON turns
            BEGIN
                DELETE FROM vector_data WHERE thread = OLD.thread AND turn_id = OLD.id;
                UPDATE vector_jobs SET token = randomblob(16), done_seq = min(done_seq, OLD.seq - 1)
                WHERE thread = OLD.thread AND through_seq >= OLD.seq;
            END
        """)


def validate_settings(model, port, *, profile="plain", revision="unversioned", threshold=0.50):
    if not isinstance(model, str) or not model.strip() or len(model) > 256:
        raise ValueError("Enter an embedding model ID of up to 256 characters.")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Use an embedding server port between 1 and 65535.")
    if not isinstance(profile, str) or profile not in _PREFIXES:
        raise ValueError("Unknown embedding profile.")
    if not isinstance(revision, str) or not revision.strip() or len(revision) > 256:
        raise ValueError("Enter an embedding revision of up to 256 characters.")
    if type(threshold) not in (int, float) or not -1 <= threshold <= 1:
        raise ValueError("Use a cosine threshold between -1 and 1.")


def fingerprint(model, port, *, profile="plain", revision="unversioned", threshold=0.50):
    validate_settings(model, port, profile=profile, revision=revision, threshold=threshold)
    # Width is learned from the server and bound separately. Ranking policy can change freely.
    identity = ["turn-v1", _USER_LIMIT, _ASSISTANT_LIMIT, "unit-f32le", model, port,
                revision, profile, *_PREFIXES[profile]]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[:width - 1] + "…"


def _unit_vector(values):
    if (not isinstance(values, list) or not 1 <= len(values) <= _MAX_DIMENSIONS
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)):
        raise ValueError("Invalid vector")
    scale = max(map(abs, values))
    if not scale:
        raise ValueError("Invalid zero vector")
    scaled = [value / scale for value in values]
    length = math.hypot(*scaled)
    return tuple(value / length for value in scaled)


def _embed(model: str, port: int, inputs: list[str]) -> list[tuple[float, ...]]:
    providers.validate_port(port)
    body = json.dumps({"model": model, "input": inputs}, ensure_ascii=False).encode()
    try:
        with closing(providers.model_connection(f"loopback:{port}", "embeddings", timeout=15)) as connection:
            providers.send_request(connection, f"loopback:{port}", "embeddings", "POST", "/v1/embeddings", body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            egress.reject_redirect(response.status)
            if response.status != 200:
                raise RuntimeError(f"Local embedding server returned HTTP {response.status}.")
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(raw) > _MAX_RESPONSE_BYTES:
                raise RuntimeError("The local embedding response exceeded 8 MiB.")
    except (OSError, http.client.HTTPException):
        raise RuntimeError("Cannot reach the local embedding server.") from None

    try:
        data = json.loads(raw)["data"]
        if not isinstance(data, list) or len(data) != len(inputs):
            raise ValueError("Unexpected embedding count")
        vectors = {}
        for item in data:
            index = item["index"]
            if type(index) is not int or not 0 <= index < len(inputs) or index in vectors:
                raise ValueError("Invalid embedding index")
            vectors[index] = _unit_vector(item["embedding"])
        if len({len(vector) for vector in vectors.values()}) != 1:
            raise ValueError("Inconsistent embedding dimensions")
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise RuntimeError("Invalid response from the local embedding server.") from None
    return [vectors[index] for index in range(len(inputs))]


def _source_hash(row):
    return hashlib.sha256(json.dumps([row["user"], row["assistant"]],
                                     ensure_ascii=False).encode()).digest()


def _batch(db, key, space, after, through, limit):
    if chat_imports.imported_thread(db, key):
        return []
    return db.execute("""
        SELECT t.id, t.seq, t.user, t.assistant FROM turns t
        WHERE t.thread = ? AND t.seq > ? AND t.seq <= ?
          AND NOT EXISTS (SELECT 1 FROM vector_data v
                          WHERE v.thread = t.thread AND v.turn_id = t.id AND v.space = ?)
        ORDER BY t.seq LIMIT ?
    """, (key, after, through, space, min(limit, _BATCH_LIMIT))).fetchall()


def _query_input(query, profile):
    return _PREFIXES[profile][0] + _clip(query, _USER_LIMIT)


def _document_input(user, assistant, profile):
    prefix = _PREFIXES[profile][1]
    return (f"{prefix}User: {_clip(user, _USER_LIMIT)}" +
            (f"\nAssistant: {_clip(assistant, _ASSISTANT_LIMIT)}" if assistant else ""))


def _documents(rows, model, port, profile):
    inputs = [_document_input(row["user"], row["assistant"], profile) for row in rows]
    return _embed(model, port, inputs)


def _check_dimensions(expected, size):
    if expected != size:
        raise RuntimeError("Embedding dimensions changed. Verify the model and set a new revision.")


def _store(db, key, space, rows, vectors):
    size = len(vectors[0])
    db.execute("INSERT INTO vector_spaces VALUES (?, ?) ON CONFLICT DO NOTHING", (space, size))
    width = db.execute("SELECT dimensions FROM vector_spaces WHERE space = ?", (space,)).fetchone()
    _check_dimensions(width[0], size)
    # A deleted rowid can be reused. Match the exact source within the original thread.
    insert = db.executemany("""
        INSERT INTO vector_data(thread, space, turn_id, source_hash, vector)
        SELECT thread, ?, id, ?, ? FROM turns
        WHERE thread = ? AND id = ? AND seq = ? AND user = ? AND assistant = ?
        ON CONFLICT DO NOTHING
    """, ((space, _source_hash(row), struct.pack(f"<{size}f", *vector),
           key, row["id"], row["seq"], row["user"], row["assistant"])
          for row, vector in zip(rows, vectors, strict=True)))
    return insert.rowcount


def _cold_through(db, key):
    return db.execute("SELECT coalesce(max(seq), 0) - ? FROM turns WHERE thread = ?",
                      (_RECENT_TURNS, key)).fetchone()[0]


def backfill(db, key, model, port, limit=32, *, profile="plain", revision="unversioned",
             threshold=0.50):
    """Synchronous one-batch helper. The caller owns the transaction."""
    space = fingerprint(model, port, profile=profile, revision=revision, threshold=threshold)
    if limit <= 0:
        return 0
    rows = _batch(db, key, space, 0, _cold_through(db, key), limit)
    if not rows:
        return 0
    return _store(db, key, space, rows, _documents(rows, model, port, profile))


def archive_space(settings):
    """User-only vectors never share a space with combined exchanges."""
    return hashlib.sha256(("archive-user-v1:" + fingerprint(**settings)).encode()).hexdigest()


def enqueue_archive(db, settings):
    """Include short and inactive conversations in the opt-in local index."""
    exclude = ("AND id NOT IN (SELECT thread FROM local_context WHERE kind='import')"
               if chat_imports.available(db) else "")
    db.execute(f"""
        INSERT INTO vector_jobs(thread, space, through_seq)
        SELECT id, ?, (SELECT max(seq) FROM turns WHERE thread=threads.id)
        FROM threads WHERE sample=0 {exclude} AND EXISTS (SELECT 1 FROM turns WHERE thread=threads.id)
        ON CONFLICT(thread, space) DO UPDATE SET through_seq=excluded.through_seq
        WHERE vector_jobs.through_seq < excluded.through_seq
    """, (archive_space(settings),))


def enqueue(db, key, settings):
    """Advance this conversation's durable watermark inside the successful send transaction."""
    if chat_imports.imported_thread(db, key):
        return 0
    space = fingerprint(**settings)
    through = _cold_through(db, key)
    if through <= 0:
        return 0
    return db.execute("""
        INSERT INTO vector_jobs(thread, space, through_seq) VALUES (?, ?, ?)
        ON CONFLICT(thread, space) DO UPDATE SET through_seq = excluded.through_seq
        WHERE vector_jobs.through_seq < excluded.through_seq
    """, (key, space, through)).rowcount


def status(db, key, settings):
    """Number of queued sequence positions and consecutive failed batches."""
    row = db.execute("""
        SELECT through_seq - done_seq AS pending, attempts, retry_at FROM vector_jobs
        WHERE thread = ? AND space = ?
    """, (key, fingerprint(**settings))).fetchone()
    if not row:
        return dict(pending=0, attempts=0)
    result = dict(pending=row["pending"], attempts=row["attempts"])
    if row["retry_at"] < 0:
        result["blocked"] = True
    return result


def unblock(db, key, settings):
    """Explicit owner retry after policy remediation; never called by polling."""
    return db.execute("""
        UPDATE vector_jobs SET retry_at=0, attempts=0, token=randomblob(16)
        WHERE thread=? AND space=? AND retry_at < 0
    """, (key, fingerprint(**settings))).rowcount


def run_pending(db, settings, limit=8, *, cross_chat=False):
    """Run one due batch on a dedicated connection without holding a lock across HTTP."""
    space = fingerprint(**settings)
    if limit <= 0:
        return 0
    if db.in_transaction:
        raise ValueError("Use a dedicated idle connection for vector jobs.")
    other = archive_space(settings) if cross_chat else space
    job = db.execute("""
        SELECT * FROM vector_jobs
        WHERE space IN (?, ?) AND done_seq < through_seq AND retry_at >= 0 AND retry_at <= ?
        ORDER BY retry_at LIMIT 1
    """, (space, other, time.time())).fetchone()
    if not job:
        return 0
    key = job["thread"]
    space = job["space"]
    rows = _batch(db, key, space, job["done_seq"], job["through_seq"], limit)

    def check_source():
        # Approval can wait after the batch was read. Edits and deletion rotate
        # the token before any obsolete text is sent.
        current = db.execute("""
            SELECT token FROM vector_jobs WHERE thread=? AND space=?
        """, (key, space)).fetchone()
        if (current is None or current[0] != job["token"]
                or chat_imports.imported_thread(db, key)):
            raise SourceRevoked("The embedding source changed before dispatch.")

    class SourceRevoked(RuntimeError):
        pass

    attempt = None
    metadata = {}
    response_received = False

    def finish(status):
        # A concurrent deletion also removes its receipt. Never reattach a
        # receipt to a missing thread or recreate one after diagnostics clear.
        thread = key if db.execute("SELECT 1 FROM threads WHERE id=?", (key,)).fetchone() else None
        details = dict(metadata, finish_reason=("response_received" if response_received else
                                               "dispatch_uncertain" if metadata.get("dispatched") else
                                               "not_dispatched"))
        chat_trace.finish(db, attempt, status, details, thread=thread)

    try:
        if rows:
            # The write lock protects the existence check and FK insertion;
            # it is released before approval or HTTP.
            with db:
                db.execute("BEGIN IMMEDIATE")
                check_source()
                if chat_trace.available(db):
                    attempt = chat_trace.start(db, key, "local", None,
                                               time.time_ns() // 1_000_000)
                    if attempt is not None:
                        db.execute("UPDATE chat_attempts SET status='embedding_pending' WHERE id=?", (attempt,))
            with (providers.vector_scope(key), providers.source_guard(check_source),
                  providers.embedding_observer(metadata.update)):
                documents = ([dict(user=r["user"], assistant="") for r in rows]
                             if cross_chat and space == other else rows)
                vectors = _documents(documents, settings["model"], settings["port"],
                                     settings.get("profile", "plain"))
                response_received = True
        # Compare and swap protects against deletion, edits and duplicate workers.
        with db:
            db.execute("BEGIN IMMEDIATE")
            if rows and chat_imports.imported_thread(db, key):
                finish("embedding_revoked")
                return 0
            updated = db.execute("""
                UPDATE vector_jobs SET done_seq = ?, attempts = 0, retry_at = ?, token = randomblob(16)
                WHERE thread = ? AND space = ? AND token = ?
            """, (rows[-1]["seq"] if rows else job["through_seq"], time.time(),
                  key, space, job["token"]))
            if not updated.rowcount or not rows:
                if rows:
                    finish("embedding_revoked")
                return 0
            stored = _store(db, key, space, rows, vectors)
            finish("embedding_committed")
            return stored
    except RuntimeError as exc:
        # Endpoint admission failures are policy decisions, not transient model failures.
        if isinstance(exc, egress.EgressDenied) and not isinstance(exc, egress.RedirectRefused):
            # Negative retry_at is a durable blocked state in the existing schema.
            # A later enqueue must not silently unblock it.
            with db:
                db.execute("""
                    UPDATE vector_jobs SET retry_at=-1, token=randomblob(16)
                    WHERE thread=? AND space=? AND token=?
                """, (key, space, job["token"]))
                finish("embedding_failed")
            raise
        with db:
            db.execute("""
                UPDATE vector_jobs SET attempts = attempts + 1, retry_at = ?, token = randomblob(16)
                WHERE thread = ? AND space = ? AND token = ?
            """, (time.time() + min(300, 2 ** min(job["attempts"] + 1, 9)), key, space, job["token"]))
            finish("embedding_revoked" if isinstance(exc, SourceRevoked) else
                   "embedding_uncertain" if metadata.get("dispatched") and not response_received else
                   "embedding_failed")
        raise


def _dot(left, right):
    if hasattr(math, "sumprod"):
        return math.sumprod(left, right)
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def query_vector(db, key, query, model, port, *, profile="plain", revision="unversioned",
                 threshold=0.50, cross_chat=False):
    """Embed once when any eligible conversation has compatible vectors."""
    space = fingerprint(model, port, profile=profile, revision=revision, threshold=threshold)
    if cross_chat:
        archive = archive_space(dict(model=model, port=port, profile=profile, revision=revision))
        available = db.execute("""SELECT 1 FROM vector_data v JOIN threads t ON t.id=v.thread
                                  WHERE t.sample=0 AND ((v.space=? AND v.thread=?)
                                  OR (v.space=? AND v.thread IS NOT ?)) LIMIT 1""",
                               (space, key, archive, key))
    else:
        available = db.execute("SELECT 1 FROM vector_data WHERE thread=? AND space=? LIMIT 1",
                               (key, space))
    if not query.strip() or not available.fetchone():
        return None
    vector, = _embed(model, port, [_query_input(query, profile)])
    return vector


_UNSET = object()


def search(db, key, query, model, port, limit=5, *, profile="plain", revision="unversioned",
           threshold=0.50, query_vector=_UNSET):
    """Rank only this thread and representation, then verify the winning source excerpts."""
    space = fingerprint(model, port, profile=profile, revision=revision, threshold=threshold)
    if limit <= 0 or not query.strip():
        return []
    width = db.execute("""
        SELECT dimensions FROM vector_spaces WHERE space = ?
        AND EXISTS (SELECT 1 FROM vector_data WHERE thread = ? AND space = ?)
    """, (space, key, space)).fetchone()
    if not width:
        return []
    if query_vector is None:
        return []
    if query_vector is _UNSET:
        vector, = _embed(model, port, [_query_input(query, profile)])
    else:
        vector = query_vector
    _check_dimensions(width[0], len(vector))
    decoder = struct.Struct(f"<{len(vector)}f")
    rows = db.execute("""
        SELECT t.id, t.seq, t.user, t.assistant, v.vector, v.source_hash FROM vector_data v
        JOIN turns t ON t.thread = v.thread AND t.id = v.turn_id
        WHERE v.thread = ? AND v.space = ?
    """, (key, space))

    def ranks():
        for row in rows:
            if len(row["vector"]) != decoder.size:
                raise RuntimeError("Invalid stored vector length. Rebuild the embedding index.")
            score = _dot(vector, decoder.unpack(row["vector"]))
            if not math.isfinite(score):
                raise RuntimeError("Invalid stored vector. Rebuild the embedding index.")
            if score >= threshold and row["source_hash"] == _source_hash(row):
                yield score, row["seq"], row["id"], row["source_hash"]

    hits = []
    words = set(recall._words(query, expand=True))
    for score, _, turn_id, checksum in heapq.nlargest(limit, ranks()):
        row = db.execute("SELECT id, user, assistant FROM turns WHERE thread = ? AND id = ?",
                         (key, turn_id)).fetchone()
        if row is None or checksum != _source_hash(row):
            continue
        terms = words.intersection(recall._words(row["user"] + " " + row["assistant"], expand=True))
        card = recall.excerpt_card(row, terms, min(1.0, max(-1.0, score)))
        card.update(terms=[], semantic=True, similarity_raw=score)
        hits.append(card)
    return hits


def _stored_vector(blob, width):
    """Reject corrupt vectors without interrupting the ordinary recall path."""
    if not isinstance(blob, bytes) or len(blob) != width * 4:
        return None
    values = struct.unpack(f"<{width}f", blob)
    length = math.hypot(*values)
    if not math.isfinite(length) or not 0.999 <= length <= 1.001:
        return None
    return values, length


def _matches_source(row):
    return (isinstance(row["user"], str) and isinstance(row["assistant"], str)
            and row["source_hash"] == _source_hash(row))


def associations(db, key, anchor_ids, exclude_ids, *, model, port, profile="plain",
                 revision="unversioned", threshold=0.50, limit=3):
    """Suggest one-hop neighbors of packed turns, using only stored vectors.

    The caller must validate the packed anchor versions in its snapshot and
    exclude all already packed sources. The packer checks independent cues
    before it can put any suggestion into the request.
    One streaming scan costs O(turns * anchors * dimensions) with at most five
    anchors and three retained results. No model request is made.
    """
    space = fingerprint(model, port, profile=profile, revision=revision, threshold=threshold)
    if type(limit) is not int or limit <= 0:
        return []
    limit = min(limit, _ASSOCIATION_RESULTS)
    ids = tuple(dict.fromkeys(i for i in islice(anchor_ids, _ASSOCIATION_ANCHORS)
                              if type(i) is int and 0 < i < 2**63))
    if not ids:
        return []
    excluded = set(exclude_ids).union(ids)
    width_row = db.execute("SELECT dimensions FROM vector_spaces WHERE space=?", (space,)).fetchone()
    if not width_row or type(width_row[0]) is not int or not 1 <= width_row[0] <= _MAX_DIMENSIONS:
        return []
    width = width_row[0]
    sql = """
        SELECT t.id, t.seq, t.user, t.assistant, v.vector, v.source_hash
        FROM vector_data v JOIN turns t ON t.thread=v.thread AND t.id=v.turn_id
        WHERE v.thread=? AND v.space=?
          AND NOT EXISTS (SELECT 1 FROM supersessions s
                          WHERE s.thread=t.thread AND s.older_id=t.id)
    """
    anchors = {}
    for ident in ids:
        row = db.execute(sql + " AND t.id=?", (key, space, ident)).fetchone()
        if row is None or not _matches_source(row):
            continue
        stored = _stored_vector(row["vector"], width)
        if stored is not None:
            vector, length = stored
            anchors[ident] = (tuple(value / length for value in vector), row["source_hash"])
    if not anchors:
        return []

    def ranks():
        for row in db.execute(sql, (key, space)):
            if row["id"] in excluded:
                continue
            stored = _stored_vector(row["vector"], width)
            if stored is None:
                continue
            vector, length = stored
            # Prefer the lowest anchor ID on equal scores.
            score, negative_anchor = max((_dot(anchor, vector), -ident)
                                         for ident, (anchor, _) in anchors.items())
            if not math.isfinite(score):
                continue
            score = min(1.0, max(-1.0, score / length))
            if score >= threshold and _matches_source(row):
                yield score, row["seq"], row["id"], negative_anchor, row["source_hash"]

    cards = []
    for score, _, ident, negative_anchor, checksum in heapq.nlargest(limit, ranks()):
        # Recheck the source if the caller did not hold a read transaction.
        row = db.execute(sql + " AND t.id=?", (key, space, ident)).fetchone()
        anchor = db.execute(sql + " AND t.id=?", (key, space, -negative_anchor)).fetchone()
        if (row is None or row["source_hash"] != checksum or not _matches_source(row)
                or anchor is None or not _matches_source(anchor)
                or anchor["source_hash"] != anchors[-negative_anchor][1]):
            continue
        card = recall.excerpt_card(row, (), score)
        card.update(semantic=True, anchor_id=-negative_anchor, association_similarity=score)
        cards.append(card)
    return cards
