"""Explicit, source-backed knowledge within a single conversation.

Annotations are user-selected excerpts, not extracted facts. Replaced or changed
sources are excluded until explicitly annotated again.
"""
import hashlib
import re
from . import ledger
from .evidence import turn_hash as _hash

KINDS = ('decision', 'constraint', 'question', 'idea')
RELATIONS = ('supports', 'supersedes', 'resolves', 'related')
PIN_KIND = '_turn_pin_v1'
MAX_PINS = 5


def pins(db, key, *, include_inactive=False):
    rows = db.execute('''SELECT k.id, k.source_id, k.source_hash, t.seq, t.user, t.assistant, s.older_id
        FROM knowledge_items k JOIN turns t ON t.thread=k.thread AND t.id=k.source_id
        LEFT JOIN supersessions s ON s.thread=k.thread AND s.older_id=k.source_id
        WHERE k.thread=? AND k.kind=? ORDER BY t.seq''', (key, PIN_KIND))
    result = []
    for r in rows:
        active = r['older_id'] is None and r['source_hash'] == _hash(r['user'], r['assistant'])
        if active or include_inactive:
            result.append(dict(id=r['id'], source_id=r['source_id'], seq=r['seq'],
                               source_hash=r['source_hash'], active=active))
    return result


def pin(db, key, source_id, user_hash, assistant_hash):
    if type(source_id) is not int:
        raise ValueError('Choose a turn to pin.')
    row = db.execute('SELECT user, assistant FROM turns WHERE thread=? AND id=?', (key, source_id)).fetchone()
    if row is None:
        raise LookupError('Turn not found in this conversation.')
    if ledger.current(db, key, source_id) != source_id:
        raise ValueError('Pin the current replacement instead.')
    if (user_hash != hashlib.sha256(row['user'].encode()).hexdigest() or
            assistant_hash != hashlib.sha256(row['assistant'].encode()).hexdigest()):
        raise ValueError('Source text changed. Open the turn again.')
    current = pins(db, key)
    if any(p['source_id'] == source_id for p in current):
        return
    stored = db.execute('SELECT count(*) FROM knowledge_items WHERE thread=? AND kind=? AND source_id!=?',
                        (key, PIN_KIND, source_id)).fetchone()[0]
    if stored >= MAX_PINS:
        raise ValueError(f'You can pin up to {MAX_PINS} turns in a conversation.')
    db.execute('DELETE FROM knowledge_items WHERE thread=? AND source_id=? AND kind=?', (key, source_id, PIN_KIND))
    db.execute('INSERT INTO knowledge_items(thread,source_id,kind,text,source_hash) VALUES(?,?,?,?,?)',
               (key, source_id, PIN_KIND, '', _hash(row['user'], row['assistant'])))


def unpin(db, key, source_id):
    if type(source_id) is not int:
        raise ValueError('Choose a turn to unpin.')
    if not db.execute('DELETE FROM knowledge_items WHERE thread=? AND source_id=? AND kind=?',
                      (key, source_id, PIN_KIND)).rowcount:
        raise LookupError('Pin not found in this conversation.')


def install(db):
    ledger.install(db)
    db.execute('''CREATE TABLE IF NOT EXISTS knowledge_items (
        id INTEGER PRIMARY KEY, thread TEXT NOT NULL, source_id INTEGER NOT NULL,
        kind TEXT NOT NULL, text TEXT NOT NULL, source_hash TEXT NOT NULL,
        UNIQUE(thread, id),
        FOREIGN KEY(thread, source_id) REFERENCES turns(thread, id) ON DELETE CASCADE
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS knowledge_links (
        thread TEXT NOT NULL, from_id INTEGER NOT NULL, to_id INTEGER NOT NULL,
        kind TEXT NOT NULL, PRIMARY KEY(thread, from_id, to_id, kind),
        FOREIGN KEY(thread, from_id) REFERENCES knowledge_items(thread, id) ON DELETE CASCADE,
        FOREIGN KEY(thread, to_id) REFERENCES knowledge_items(thread, id) ON DELETE CASCADE
    )''')


def _unique_span(row, text):
    """Legacy notes identify an occurrence only if it is unique across both roles."""
    match = None
    for role in ('user', 'assistant'):
        start = row[role].find(text)
        if start >= 0:
            if match or row[role].find(text, start + 1) >= 0:
                return None
            match = role, start, start + len(text)
    return match


def _commitment(digest, role, start, end):
    # Version the existing TEXT field without rewriting any legacy records.
    prefix = f'v2:{role}:{start}:{end}:'
    return prefix + hashlib.sha256((prefix + digest).encode()).hexdigest()


def _span(row, digest):
    saved = row['source_hash']
    if not isinstance(saved, str) or not isinstance(row['text'], str) or not row['text'].strip():
        return None
    if saved == digest:
        return _unique_span(row, row['text'])
    parts = re.fullmatch(r'v2:(user|assistant):([0-9]{1,19}):([0-9]{1,19}):[0-9a-f]{64}', saved)
    if parts:
        role, start, end = parts[1], int(parts[2]), int(parts[3])
        if (saved == _commitment(digest, role, start, end) and 0 <= start < end <= len(row[role])
                and row[role][start:end] == row['text']):
            return role, start, end
    return None


def add(db, key, source_id, kind, text, *, role=None, start=None, end=None, source_hash=None):
    if kind not in KINDS:
        raise ValueError('Choose a supported knowledge kind.')
    if not isinstance(text, str) or not text.strip() or len(text) > 4000:
        raise ValueError('Select a nonempty source passage of at most 4000 characters.')
    if ledger.current(db, key, source_id) != source_id:
        raise ValueError('Annotate the current replacement instead.')
    row = db.execute('SELECT user, assistant FROM turns WHERE thread=? AND id=?', (key, source_id)).fetchone()
    if role is start is end is None:
        span = _unique_span(row, text)
        if not span:
            raise ValueError('Select an exact, unambiguous source passage.')
        role, start, end = span
    if (role not in ('user', 'assistant') or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(row[role]) or row[role][start:end] != text):
        raise ValueError('The passage must match the source exactly.')
    if source_hash is not None and source_hash != hashlib.sha256(row[role].encode()).hexdigest():
        raise ValueError('Source text changed. Select the passage again.')
    commitment = _commitment(_hash(row['user'], row['assistant']), role, start, end)
    cur = db.execute('INSERT INTO knowledge_items(thread, source_id, kind, text, source_hash) VALUES(?,?,?,?,?)',
                     (key, source_id, kind, text, commitment))
    return cur.lastrowid


def list_items(db, key):
    rows = db.execute('''SELECT k.id, k.source_id, k.kind, k.text, k.source_hash,
                          t.user, t.assistant, t.seq
                   FROM knowledge_items k JOIN turns t ON t.thread=k.thread AND t.id=k.source_id
                   LEFT JOIN supersessions s ON s.thread=k.thread AND s.older_id=k.source_id
                   WHERE k.thread=? AND s.older_id IS NULL ORDER BY t.seq DESC, k.id DESC''', (key,))
    result = []
    for row in rows:
        digest = _hash(row['user'], row['assistant'])
        span = _span(row, digest)
        if span:
            role, start, end = span
            result.append(dict(id=row['id'], source_id=row['source_id'], kind=row['kind'], text=row['text'],
                               seq=row['seq'], source_hash=digest, role=role, start=start, end=end))
    return result


def link(db, key, from_id, to_id, kind):
    if kind not in RELATIONS:
        raise ValueError('Choose a supported relationship.')
    if type(from_id) is not int or type(to_id) is not int or from_id == to_id:
        raise ValueError('Choose two different knowledge items.')
    active = {item['id'] for item in list_items(db, key)}
    if from_id not in active or to_id not in active:
        raise LookupError('Current knowledge item not found in this conversation.')
    db.execute('INSERT OR IGNORE INTO knowledge_links(thread, from_id, to_id, kind) VALUES(?,?,?,?)',
               (key, from_id, to_id, kind))


def list_links(db, key, *, valid_items=None):
    active = ({item['id'] for item in list_items(db, key)} if valid_items is None
              else valid_items)
    rows = db.execute('SELECT from_id, to_id, kind FROM knowledge_links WHERE thread=? ORDER BY from_id, to_id, kind', (key,))
    return [dict(row) for row in rows if row['from_id'] in active and row['to_id'] in active]


def remove(db, key, item_id):
    if type(item_id) is not int:
        raise ValueError('Choose a knowledge item.')
    if not db.execute('DELETE FROM knowledge_items WHERE thread=? AND id=?', (key, item_id)).rowcount:
        raise LookupError('Knowledge item not found in this conversation.')


def unlink(db, key, from_id, to_id, kind):
    db.execute('DELETE FROM knowledge_links WHERE thread=? AND from_id=? AND to_id=? AND kind=?',
               (key, from_id, to_id, kind))


def relevant_items(db, key, query, limit=3):
    """Return explicit source excerpts sharing two non-stopword query terms.

    A lexical overlap is a cue, not proof that an excerpt answers the query.
    Callers must preserve attribution and apply their normal token budget.
    """
    from . import recall
    if not isinstance(query, str) or type(limit) is not int or not 0 <= limit <= 20:
        raise ValueError('Use a query and a limit between 0 and 20.')
    query_terms = set(recall._words(query)) - recall._GENERIC
    codes = recall.identifiers(query_terms)
    ranked = []
    for item in list_items(db, key):
        overlap = query_terms & (set(recall._words(item['text'])) - recall._GENERIC)
        if len(overlap) >= 2 and (not codes or codes.intersection(overlap)):
            ranked.append((len(overlap), item))
    ranked.sort(key=lambda pair: (-pair[0], -pair[1]['seq'], -pair[1]['id']))
    return [item for _, item in ranked[:limit]]
