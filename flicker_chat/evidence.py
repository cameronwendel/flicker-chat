"""Persistent references to source spans actually supplied to an answer."""

import hashlib


def turn_hash(user, assistant):
    # Length framing prevents ambiguous concatenation across speaker boundaries.
    raw = user.encode('utf-8')
    return hashlib.sha256(len(raw).to_bytes(8, 'big') + raw + assistant.encode('utf-8')).hexdigest()


def install(db):
    db.execute('''CREATE TABLE IF NOT EXISTS answer_evidence(
        thread TEXT NOT NULL, answer_seq INTEGER NOT NULL, ordinal INTEGER NOT NULL,
        source_seq INTEGER NOT NULL, role TEXT NOT NULL, start INTEGER NOT NULL,
        end INTEGER NOT NULL, tier TEXT NOT NULL, reason TEXT NOT NULL,
        clipped INTEGER NOT NULL, started_ms INTEGER, mode TEXT, source_hash TEXT NOT NULL,
        PRIMARY KEY(thread, answer_seq, ordinal),
        FOREIGN KEY(thread, answer_seq) REFERENCES turns(thread, seq) ON DELETE CASCADE,
        FOREIGN KEY(thread, source_seq) REFERENCES turns(thread, seq) ON DELETE CASCADE
    )''')
    db.execute('''CREATE TABLE IF NOT EXISTS cross_answer_evidence(
        thread TEXT NOT NULL, answer_seq INTEGER NOT NULL, ordinal INTEGER NOT NULL,
        source_thread TEXT NOT NULL, source_seq INTEGER NOT NULL, source_id INTEGER NOT NULL,
        start INTEGER NOT NULL, end INTEGER NOT NULL, reason TEXT NOT NULL,
        started_ms INTEGER, mode TEXT, source_hash TEXT NOT NULL,
        PRIMARY KEY(thread, answer_seq, ordinal),
        FOREIGN KEY(thread, answer_seq) REFERENCES turns(thread, seq) ON DELETE CASCADE,
        FOREIGN KEY(source_thread, source_seq) REFERENCES turns(thread, seq) ON DELETE CASCADE,
        FOREIGN KEY(source_thread, source_id) REFERENCES turns(thread, id) ON DELETE CASCADE
    )''')
    db.execute('''CREATE TRIGGER IF NOT EXISTS cross_evidence_clear_trace
        AFTER DELETE ON cross_answer_evidence BEGIN
            UPDATE threads SET trace=NULL WHERE id=OLD.thread AND OLD.answer_seq=(
                SELECT max(seq) FROM turns WHERE thread=OLD.thread);
        END''')


def reference(row, role, start, end, tier, reason):
    """Bind a span to the source version used to assemble this request."""
    text = row[role]
    if not 0 <= start < end <= len(text):
        raise ValueError('Invalid evidence span.')
    result = dict(thread=row['thread'], seq=row['seq'], role=role, start=start, end=end,
                tier=tier, reason=reason, clipped=start != 0 or end != len(text),
                started_ms=row['started_ms'], mode=row['mode'],
                source_hash=hashlib.sha256(text.encode()).hexdigest())
    if tier == 'cross':
        result['turn_id'] = row['id']
    return result


def check_cross(db, ref):
    """Require an intact, current, complete user turn from a non-sample archive."""
    try:
        if (ref['tier'] != 'cross' or ref['role'] != 'user'
                or type(ref['seq']) is not int or type(ref['turn_id']) is not int
                or type(ref['start']) is not int or type(ref['end']) is not int
                or ref['start'] != 0 or ref['clipped'] is not False):
            raise ValueError('Invalid cross-conversation evidence.')
        row = db.execute('''SELECT t.* FROM turns t JOIN threads h ON h.id=t.thread
            WHERE t.thread=? AND t.seq=? AND t.id=? AND h.sample=0 AND t.mode!='sample'
            AND NOT EXISTS (SELECT 1 FROM supersessions s
                            WHERE s.thread=t.thread AND s.older_id=t.id)''',
                         (ref['thread'], ref['seq'], ref['turn_id'])).fetchone()
        if (row is None or ref['end'] != len(row['user'])
                or ref['end'] <= 0 or ref['source_hash'] != hashlib.sha256(row['user'].encode()).hexdigest()
                or ref['started_ms'] != row['started_ms'] or ref['mode'] != row['mode']):
            raise ValueError('Cross-conversation evidence changed or is unavailable.')
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('Invalid cross-conversation evidence.') from exc


def save(db, thread, answer_seq, entries):
    # A source edit during generation must leave the original receipt stale.
    for ordinal, entry in enumerate(entries):
        if entry.get('tier') == 'cross':
            if entry['thread'] == thread:
                raise ValueError('Cross-conversation evidence must come from another conversation.')
            check_cross(db, entry)
            db.execute('INSERT INTO cross_answer_evidence VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                       (thread, answer_seq, ordinal, entry['thread'], entry['seq'], entry['turn_id'],
                        entry['start'], entry['end'], entry['reason'], entry['started_ms'],
                        entry['mode'], entry['source_hash']))
            continue
        if entry['thread'] != thread or entry['role'] not in ('user', 'assistant'):
            raise ValueError('Evidence source is unavailable.')
        db.execute('INSERT INTO answer_evidence VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                   (thread, answer_seq, ordinal, entry['seq'], entry['role'], entry['start'], entry['end'],
                    entry['tier'], entry['reason'], entry['clipped'], entry['started_ms'],
                    entry['mode'], entry['source_hash']))


def attach(db, thread, rows):
    if not rows:
        return rows
    placeholders = ','.join('?' for _ in rows)
    refs = db.execute(f'''SELECT e.*, t.user AS current_user, t.assistant AS current_assistant
                        FROM answer_evidence e JOIN turns t
                        ON t.thread=e.thread AND t.seq=e.source_seq
                        WHERE e.thread=? AND e.answer_seq IN
                        ({placeholders}) ORDER BY e.answer_seq, e.ordinal''',
                      (thread, *(row['seq'] for row in rows)))
    by_seq = {row['seq']: row for row in rows}
    combined = []
    for ref in refs:
        item = dict(ref)
        item['seq'] = item.pop('source_seq')
        item['clipped'] = bool(item['clipped'])
        current = item['current_' + item['role']]
        item['stale'] = hashlib.sha256(current.encode()).hexdigest() != item['source_hash']
        if item['stale']:
            item['start'] = item['end'] = None
        item.pop('current_user')
        item.pop('current_assistant')
        for key in ('answer_seq', 'ordinal', 'source_hash'):
            item.pop(key)
        combined.append((ref['answer_seq'], ref['ordinal'], item))
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='cross_answer_evidence'").fetchone():
        for answer_seq, _, item in combined:
            by_seq[answer_seq].setdefault('evidence', []).append(item)
        return rows
    cross = db.execute(f'''SELECT e.*, t.user AS current_user, h.sample AS source_sample,
            t.mode AS current_mode,
            EXISTS(SELECT 1 FROM supersessions s WHERE s.thread=t.thread AND s.older_id=t.id) AS superseded
        FROM cross_answer_evidence e JOIN turns t
        ON t.thread=e.source_thread AND t.seq=e.source_seq AND t.id=e.source_id
        JOIN threads h ON h.id=t.thread
        WHERE e.thread=? AND e.answer_seq IN ({placeholders}) ORDER BY e.answer_seq,e.ordinal''',
                       (thread, *(row['seq'] for row in rows)))
    for ref in cross:
        item = dict(ref)
        item['thread'] = item.pop('source_thread')
        item['seq'] = item.pop('source_seq')
        item['turn_id'] = item.pop('source_id')
        item['role'] = 'user'
        item['tier'] = 'cross'
        current = item.pop('current_user')
        superseded = item.pop('superseded')
        sample = item.pop('source_sample')
        current_mode = item.pop('current_mode')
        item['stale'] = (bool(superseded) or bool(sample) or current_mode != item['mode']
                         or current_mode == 'sample'
                         or hashlib.sha256(current.encode()).hexdigest() != item['source_hash'])
        item['clipped'] = False
        if item['stale']:
            item['start'] = item['end'] = None
        for key in ('answer_seq', 'ordinal', 'source_hash'):
            item.pop(key)
        combined.append((ref['answer_seq'], ref['ordinal'], item))
    for answer_seq, _, item in sorted(combined, key=lambda x: (x[0], x[1])):
        by_seq[answer_seq].setdefault('evidence', []).append(item)
    return rows
