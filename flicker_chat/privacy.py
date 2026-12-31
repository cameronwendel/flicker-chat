"""Local, scoped, bounded exports. Callers should hold a read transaction."""
import json

from . import chat_imports, chat_projects, chat_trace, evidence, knowledge

# Raw database values are capped before they enter Python. JSON escaping and
# constructed metadata can expand them; the final encoded bundle is capped too.
MAX_RAW_BYTES = 4 * 1024 * 1024
MAX_ROWS = 20000
MAX_JSON_BYTES = 32 * 1024 * 1024
SCOPES = frozenset(('chats', 'imports', 'diagnostics', 'projects'))


def _exists(db, table):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (table,)).fetchone() is not None


def _count(db, table, where='', args=()):
    if not _exists(db, table):
        return 0
    return db.execute(f'SELECT count(*) FROM {table} {where}', args).fetchone()[0]


def inventory(db):
    """Counts of persisted local data; previews are stored request previews."""
    return dict(
        threads=_count(db, 'threads', "WHERE sample=0 OR EXISTS (SELECT 1 FROM turns WHERE thread=threads.id AND mode!='sample')"),
        turns=_count(db, 'turns', "WHERE mode!='sample'"),
        imports=_count(db, 'imported_chats'),
        projects=_count(db, 'chat_projects'),
        project_files=_count(db, 'project_files'),
        notes=_count(db, 'knowledge_items', "WHERE source_id IN (SELECT id FROM turns WHERE mode!='sample')"),
        diagnostics=_count(db, 'chat_attempts'),
        previews=_count(db, 'threads', 'WHERE trace IS NOT NULL'),
        corrections=_count(db, 'supersessions', "WHERE older_id IN (SELECT id FROM turns WHERE mode!='sample') AND newer_id IN (SELECT id FROM turns WHERE mode!='sample')"),
        followups=_count(db, 'followups', "WHERE source_id IN (SELECT id FROM turns WHERE mode!='sample') AND (resolved_by IS NULL OR resolved_by IN (SELECT id FROM turns WHERE mode!='sample'))"),
        retained_passages=_count(db, 'retained_passages', "WHERE source_id IN (SELECT id FROM turns WHERE mode!='sample') AND replacement_id IN (SELECT id FROM turns WHERE mode!='sample')"),
    )


class _Budget:
    def __init__(self):
        self.size = self.rows = 0

    def read(self, db, table, columns, where='', args=(), order=''):
        if not _exists(db, table):
            return []
        # Columns and table names are module-owned constants, never user input.
        lengths = '+'.join(f'coalesce(length(cast({c} AS blob)),0)' for c in columns)
        query = f'FROM {table} {where}'
        count, size = db.execute(f'SELECT count(*),coalesce(sum({lengths}),0) {query}', args).fetchone()
        self.size += size
        self.rows += count
        if self.size > MAX_RAW_BYTES or self.rows > MAX_ROWS:
            raise ValueError('Export is too large. Select fewer categories, export individual chats or use a verified archive backup.')
        cursor = db.execute(f'SELECT {",".join(columns)} {query} {order}', args)
        names = [col[0] for col in cursor.description]
        return [dict(zip(names, row)) for row in cursor]


def _chat(db, key, budget):
    threads = budget.read(db, 'threads', ('id', 'title', 'sample', 'created_ms'),
                          'WHERE id=?', (key,))
    if not threads:
        raise LookupError('Conversation not found')
    row = threads[0]
    turns = budget.read(db, 'turns', ('id', 'thread', 'seq', 'user', 'assistant', 'mode',
                                      'started_ms', 'completed_ms', 'provider', 'model'),
                        "WHERE thread=? AND mode!='sample'", (key,), 'ORDER BY seq')
    # Budget evidence before attach; its API adds validity/staleness checks.
    for table in ('answer_evidence', 'cross_answer_evidence'):
        columns = tuple(r[1] for r in db.execute(f'PRAGMA table_info({table})'))
        if columns:
            budget.read(db, table, columns, 'WHERE thread=?', (key,))
    if _exists(db, 'answer_evidence'):
        budget.read(db, 'turns', ('user', 'assistant'),
                    'WHERE thread=? AND seq IN (SELECT source_seq FROM answer_evidence WHERE thread=?)',
                    (key, key))
    if _exists(db, 'cross_answer_evidence'):
        budget.read(db, 'turns', ('user', 'assistant'),
                    'WHERE (thread,seq) IN (SELECT source_thread,source_seq FROM cross_answer_evidence WHERE thread=?)',
                    (key,))
    budget.read(db, 'project_answer_files', ('seq','ordinal','project','area','path','sha256','start','end'),
                'WHERE thread=?', (key,))
    for offset in range(0, len(turns), 250):
        evidence.attach(db, key, turns[offset:offset + 250])
        chat_projects.attach_sources(db, key, turns[offset:offset + 250])
    for turn in turns:
        turn['turn_sha256'] = evidence.turn_hash(turn['user'], turn['assistant'])
        turn['origin'] = {'user': 'user', 'assistant':
                          'ai_generated' if turn['mode'] == 'model' else
                          'offline' if turn['mode'] == 'offline' else 'unknown'}
    # Preserve historical relationships, including annotations whose source has
    # since been superseded; consumers can inspect their source hashes.
    fields = {
        'correction_records': ('supersessions', ('thread','older_id','newer_id')),
        'notes': ('knowledge_items', ('id','thread','source_id','kind','text','source_hash')),
        'note_links': ('knowledge_links', ('thread','from_id','to_id','kind')),
        'followups': ('followups', ('thread','source_id','kind','resolved_by')),
        'retained_passages': ('retained_passages', ('id','thread','source_id','replacement_id','selection')),
    }
    extra = {name: budget.read(db, table, columns, 'WHERE thread=?', (key,))
             for name, (table, columns) in fields.items()}
    ids = {turn['id'] for turn in turns}
    extra['correction_records'] = [r for r in extra['correction_records'] if r['older_id'] in ids and r['newer_id'] in ids]
    extra['notes'] = [r for r in extra['notes'] if r['source_id'] in ids]
    sources = {turn['id']: turn for turn in turns}
    replaced = {row['older_id'] for row in extra['correction_records']}
    for note in extra['notes']:
        source = sources[note['source_id']]
        span = knowledge._span({**source, **note}, source['turn_sha256'])
        note.update(role=span[0] if span else None, start=span[1] if span else None,
                    end=span[2] if span else None, span_verified=span is not None,
                    superseded=note['source_id'] in replaced)
    note_ids = {r['id'] for r in extra['notes']}
    extra['note_links'] = [r for r in extra['note_links'] if r['from_id'] in note_ids and r['to_id'] in note_ids]
    extra['followups'] = [r for r in extra['followups'] if r['source_id'] in ids and (r['resolved_by'] is None or r['resolved_by'] in ids)]
    extra['retained_passages'] = [r for r in extra['retained_passages'] if r['source_id'] in ids and r['replacement_id'] in ids]
    corrections = {r['older_id']: r['newer_id'] for r in extra['correction_records']}
    # The reference is metadata only; imported message text remains in its own scope.
    if chat_imports.available(db):
        budget.read(db, 'imported_chats', ('payload',),
                    'WHERE id IN (SELECT source FROM local_context WHERE thread=?)', (key,))
    attached = chat_imports.reference(db, key) if chat_imports.available(db) else None
    context = budget.read(db, 'local_context', ('thread','kind','source','position'), 'WHERE thread=?', (key,))
    return dict(format='flicker-chat-v1', id=key, title=row['title'], created_ms=row['created_ms'],
                origin='flicker_native', sample_thread=bool(row['sample']), turns=turns, corrections=corrections,
                project_id=chat_projects.membership(db, key),
                local_only=chat_imports.restricted(db, key), attached_source=attached,
                local_context=context[0] if context else None, **extra,
                omissions=['Other chats and imported text', 'Sample turns and related annotations',
                           'Diagnostics, request previews and settings'])


def _finish(result):
    if len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode('utf-8')) > MAX_JSON_BYTES:
        raise ValueError('Export is too large. Select fewer categories, export individual chats or use a verified archive backup.')
    return result


def export_chat(db, key):
    """Return the existing single-chat shape, extended with attribution and data."""
    return _finish(_chat(db, key, _Budget()))


def export_data(db, scopes):
    """Build a JSON-ready bundle for exactly the selected scopes, without writes."""
    if (type(scopes) is not list or not scopes or any(type(s) is not str or s not in SCOPES for s in scopes)
            or len(scopes) != len(set(scopes))):
        raise ValueError('Choose distinct export scopes from chats, imports and diagnostics.')
    budget = _Budget()
    result = dict(format='flicker-archive-v1', scopes=list(scopes),
                  omissions=['Sample turns and annotations tied to them', 'Raw request previews', 'Credentials and settings',
                             'Agent data', 'Derived search indexes and embeddings',
                             'Unselected scopes'])
    if 'chats' in scopes:
        keys = budget.read(db, 'threads', ('id',), "WHERE sample=0 OR EXISTS (SELECT 1 FROM turns WHERE thread=threads.id AND mode!='sample')", order='ORDER BY rowid')
        result['chats'] = [_chat(db, row['id'], budget) for row in keys]
    if 'projects' in scopes:
        projects = budget.read(db, 'chat_projects', ('id','name','memory','instructions','revision'))
        members = budget.read(db, 'project_chats', ('project','thread'))
        files = budget.read(db, 'project_files', ('project','area','path','text','sha256'))
        result['projects'] = [dict(project, chats=[m['thread'] for m in members if m['project'] == project['id']],
                                   files=[f for f in files if f['project'] == project['id']])
                              for project in projects]
    if 'imports' in scopes:
        columns = ('id','batch','imported_ms','account','provider','identity','digest',
                   'file_digest','position','parser','title','count','payload')
        rows = budget.read(db, 'imported_chats', columns, order='ORDER BY rowid')
        result['imports'] = []
        for row in rows:
            payload = chat_imports._decode(row)
            row.pop('payload')
            result['imports'].append(dict(origin='external_import', provenance=row, conversation=payload))
    if 'diagnostics' in scopes:
        columns = ('id','thread','turn_id','started_ms','completed_ms','status','provider','model',
                   'request_sha256','input_tokens','output_tokens','cached_input_tokens','finish_reason',
                   'cache_write_tokens','reported_cost_usd','assembly_sha256','input_size','input_unit',
                   'input_limit','output_reserve','source_count','imported_source')
        # No mutation/pruning during export; cap by the established receipt bound.
        rows = budget.read(db, 'chat_attempts', columns,
                           'WHERE id IN (SELECT id FROM chat_attempts ORDER BY started_ms DESC, rowid DESC LIMIT 500)',
                           order='ORDER BY started_ms DESC')
        for row in rows:
            row['status'] = chat_trace.public_status(row['status'])
        result['diagnostics'] = rows
        result['omissions'].append('Diagnostics beyond the 500 most recent receipts')
    return _finish(result)
