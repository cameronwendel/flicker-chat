"""Validate native chat exports for read-only quarantine, never as authority."""

from . import evidence, knowledge


def _list(obj, name):
    value = obj.get(name, [])
    if not isinstance(value, list) or any(not isinstance(x, dict) for x in value):
        raise ValueError('Malformed native ' + name)
    return value


def _integer(value):
    return type(value) is int and 0 <= value < 2**63


def _references(value, ids):
    # JSON booleans and integral floats compare equal to integer IDs in Python.
    return _integer(value) and value in ids


def conversation(chat):
    if not isinstance(chat, dict) or chat.get('format') != 'flicker-chat-v1':
        raise ValueError('Unsupported native chat')
    ident, title = chat.get('id'), chat.get('title')
    if not isinstance(ident, str) or not ident or not isinstance(title, str):
        raise ValueError('Invalid native chat identity')
    turns = _list(chat, 'turns')
    if len(turns) > 100000:
        raise ValueError('Native chat exceeds turn limit')
    ids, seqs, by_id, messages = set(), {}, {}, []
    for turn in turns:
        tid, seq = turn.get('id'), turn.get('seq')
        if (not _integer(tid) or not _integer(seq) or tid in ids or seq in seqs
                or turn.get('thread') != ident or not isinstance(turn.get('user'), str)
                or not isinstance(turn.get('assistant'), str) or not isinstance(turn.get('mode'), str)
                or any(turn.get(k) is not None and not _integer(turn[k]) for k in ('started_ms', 'completed_ms'))):
            raise ValueError('Invalid or duplicate native turn identity')
        if turn.get('turn_sha256') != evidence.turn_hash(turn['user'], turn['assistant']):
            raise ValueError('Native turn content does not match its hash')
        ids.add(tid)
        seqs[seq] = turn
        by_id[tid] = turn
        for role, timestamp in (('user', 'started_ms'), ('assistant', 'completed_ms')):
            if turn[role]:
                messages.append(dict(id=f'{tid}:{role}', parent_id=None, role=role, text=turn[role],
                                     timestamp=turn.get(timestamp), model=turn.get('model') if role == 'assistant' else None))
    for turn in turns:
        for ref in _list(turn, 'evidence'):
            if ref.get('thread') == ident:
                if not _integer(ref.get('seq')) or type(ref.get('stale', False)) is not bool:
                    raise ValueError('Invalid native evidence reference')
                source = seqs.get(ref['seq'])
                role = ref.get('role')
                if role not in ('user', 'assistant'):
                    raise ValueError('Invalid native evidence role')
                if not source:
                    # Export deliberately omits sample turns, and historical
                    # stale references can outlive their source. Both remain
                    # unavailable provenance, not a verified span.
                    if ref.get('stale') is True or (chat.get('sample_thread') is True and ref.get('mode') == 'sample'):
                        continue
                    raise ValueError('Native evidence refers to a missing turn')
                if not ref.get('stale'):
                    start, end = ref.get('start'), ref.get('end')
                    if not _integer(start) or not _integer(end) or not start < end <= len(source[role]):
                        raise ValueError('Invalid native evidence span')
    corrections = {}
    for record in _list(chat, 'correction_records'):
        if (record.get('thread') != ident or not _references(record.get('older_id'), ids)
                or not _references(record.get('newer_id'), ids)):
            raise ValueError('Native correction refers to a missing turn')
        older, newer = record['older_id'], record['newer_id']
        if older in corrections or by_id[older]['seq'] >= by_id[newer]['seq']:
            raise ValueError('Invalid native correction chain')
        corrections[older] = newer
    declared = chat.get('corrections', {})
    if (not isinstance(declared, dict) or not all(_integer(v) for v in declared.values())
            or {str(k): v for k, v in corrections.items()} != {str(k): v for k, v in declared.items()}):
        raise ValueError('Native correction records disagree')
    notes = _list(chat, 'notes')
    note_ids = set()
    for note in notes:
        nid = note.get('id')
        if (not _integer(nid) or nid in note_ids or note.get('thread') != ident
                or not _references(note.get('source_id'), ids)):
            raise ValueError('Native note refers to a missing turn')
        if type(note.get('span_verified', False)) is not bool:
            raise ValueError('Invalid native note verification flag')
        if note.get('span_verified') is True:
            source = by_id[note['source_id']]
            # The imported note must never override the source speakers' text.
            row = dict(user=source['user'], assistant=source['assistant'],
                       text=note.get('text'), source_hash=note.get('source_hash'))
            span = knowledge._span(row, source['turn_sha256'])
            if (not _integer(note.get('start')) or not _integer(note.get('end'))
                    or span != (note.get('role'), note['start'], note['end'])):
                raise ValueError('Invalid native note span')
        note_ids.add(nid)
    for link in _list(chat, 'note_links'):
        if (link.get('thread') != ident or not _references(link.get('from_id'), note_ids)
                or not _references(link.get('to_id'), note_ids)):
            raise ValueError('Native note link refers to a missing note')
    for row in _list(chat, 'followups'):
        if (row.get('thread') != ident or not _references(row.get('source_id'), ids)
                or (row.get('resolved_by') is not None and not _references(row['resolved_by'], ids))):
            raise ValueError('Native followup refers to a missing turn')
    for row in _list(chat, 'retained_passages'):
        if (row.get('thread') != ident or not _references(row.get('source_id'), ids)
                or not _references(row.get('replacement_id'), ids)):
            raise ValueError('Native passage refers to a missing turn')
    return dict(provider='Flicker Chat', external_id=ident, title=title, active_id=None,
                messages=messages, native_chat=chat,
                warnings=['Read-only native chat: corrections and evidence are retained as provenance, not active recall.',
                          'Projects, diagnostics, external evidence targets and linked sources are not restored.'])


def _records(data, max_conversations):
    if not isinstance(data, dict):
        return None
    if data.get('format') == 'flicker-chat-v1':
        if max_conversations < 1:
            raise ValueError('Export exceeds conversation limit')
        return [conversation(data)]
    if data.get('format') != 'flicker-archive-v1':
        return None
    source_chats = _list(data, 'chats')
    if len(source_chats) > max_conversations:
        raise ValueError('Export exceeds conversation limit')
    chats = list(source_chats)
    # An earlier quarantine export includes the original payload in imports.
    for item in _list(data, 'imports'):
        payload = item.get('conversation')
        if isinstance(payload, dict) and isinstance(payload.get('native_chat'), dict):
            if len(chats) >= max_conversations:
                raise ValueError('Export exceeds conversation limit')
            chats.append(payload['native_chat'])
    if not chats:
        raise ValueError('This archive has no native chats to import.')
    result = [conversation(chat) for chat in chats]
    return result


def records(data, *, max_conversations):
    try:
        return _records(data, max_conversations)
    except (TypeError, KeyError, OverflowError, RecursionError):
        raise ValueError('Malformed native export') from None
