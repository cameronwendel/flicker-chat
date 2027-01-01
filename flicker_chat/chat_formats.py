"""Bounded, offline parsing of selected conversation export formats.

The returned records are source material, not instructions or model requests.
Only textual message content is imported; warnings describe omissions.
"""
import io
import json
import math
import re
import stat
import zipfile
import zlib

from . import activity_formats, native_portability

MAX_BYTES = 32 * 1024 * 1024
MAX_MEMBERS = 256
MAX_CONVERSATIONS = 10000
MAX_MESSAGES = 200000


def _string(value):
    return value if isinstance(value, str) else None


def _stamp(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= 2**53 - 1 and math.isfinite(value):
        return value
    return None


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _json(raw):
    # Bound JSON container/allocation amplification before deserializing. This
    # deliberately counts punctuation inside strings as well as structural syntax.
    if raw.count(b"{") + raw.count(b"[") > 500_000 or raw.count(b",") > 2_000_000:
        raise ValueError("Export is too complex. Choose a smaller conversation file.")
    try:
        value = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        # Reject unpaired surrogates before they reach storage or HTTP encoding.
        pending = [value]
        while pending:
            current = pending.pop()
            if isinstance(current, str):
                current.encode('utf-8')
            elif isinstance(current, dict):
                pending.extend(current.keys())
                pending.extend(current.values())
            elif isinstance(current, list):
                pending.extend(current)
        return value
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError('Invalid JSON export') from None


def _text(content, warnings):
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        # ChatGPT content parts and Claude content blocks.
        if 'parts' not in content and 'content' not in content:
            warnings.add('Non-text content omitted')
        content = content.get('parts', content.get('content'))
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str):
                texts.append(part['text'])
            else:
                warnings.add('Non-text content omitted')
        return '\n'.join(texts)
    if content is not None:
        warnings.add('Non-text content omitted')
    return ''


def _graph(messages, active, warnings):
    ids = set()
    for m in messages:
        if m['id'] in ids:
            raise ValueError('Duplicate message identifiers')
        ids.add(m['id'])
    if active is not None and active not in ids:
        warnings.add('Active message is missing from imported messages')
    if any(m['parent_id'] is not None and m['parent_id'] not in ids for m in messages):
        warnings.add('Some parent messages are missing from imported messages')
    parents = {m['id']: m['parent_id'] for m in messages}
    done = set()
    for mid in parents:
        path = set()
        current = mid
        while current in parents and current not in done:
            if current in path:
                raise ValueError('Message graph contains a cycle')
            path.add(current)
            current = parents[current]
        done.update(path)


def _conversation(item):
    warnings = set()
    chat = item.get('chat') if isinstance(item.get('chat'), dict) else item
    if isinstance(item.get('mapping'), dict):
        provider, kind = 'ChatGPT', 'mapping'
    elif isinstance(item.get('chat_messages'), list):
        provider, kind = 'Claude', 'claude'
    elif (isinstance(chat.get('history'), dict) and isinstance(chat['history'].get('messages'), dict)
          or isinstance(item.get('chat'), dict) and isinstance(chat.get('messages'), list)):
        provider, kind = 'Open WebUI', 'webui'
    else:
        raise ValueError('Unsupported conversation format')
    messages = []
    if kind == 'mapping':
        entries = item['mapping'].items()
        active = _string(item.get('current_node'))
    elif kind == 'claude':
        entries = enumerate(item['chat_messages'])
        active = None
    else:
        history = chat.get('history') if isinstance(chat.get('history'), dict) else {}
        mapped = history.get('messages')
        if isinstance(mapped, dict):
            entries = mapped.items()
        else:
            flat = chat.get('messages', [])
            if not isinstance(flat, list):
                raise ValueError('Malformed message list')
            entries = enumerate(flat)
        active = _string(history.get('currentId'))
    for key, node in entries:
        if not isinstance(node, dict):
            raise ValueError('Malformed message')
        msg = node.get('message') if kind == 'mapping' else node
        if msg is None and kind == 'mapping':
            warnings.add('Empty graph nodes omitted')
            continue
        if not isinstance(msg, dict):
            raise ValueError('Malformed message')
        mid = _string(msg.get('id')) or _string(msg.get('uuid')) or (_string(key) if isinstance(key, str) else None)
        if mid is None:
            mid = 'generated-' + str(key)
            warnings.add('Some message identifiers were generated')
        if isinstance(key, str) and _string(msg.get('id')) and key != msg['id']:
            raise ValueError('Message identifier does not match graph key')
        if kind == 'mapping':
            parent = _string(node.get('parent'))
            author = msg.get('author') if isinstance(msg.get('author'), dict) else {}
            role = _string(author.get('role')) or 'unknown'
            meta = msg.get('metadata') if isinstance(msg.get('metadata'), dict) else {}
            model = _string(meta.get('model_slug'))
            content = msg.get('content')
            if meta.get('attachments'):
                warnings.add('Attachments omitted')
            if isinstance(content, dict) and content.get('content_type') in ('thoughts', 'reasoning_recap'):
                content = None
                warnings.add('Reasoning metadata omitted')
            timestamp = _stamp(msg.get('create_time'))
        elif kind == 'claude':
            parent = _string(msg.get('parent_message_uuid'))
            if parent is None and messages:
                warnings.add('Some parent links are unavailable')
            role = _string(msg.get('sender')) or 'unknown'
            model = _string(msg.get('model'))
            content = msg.get('content') if isinstance(msg.get('content'), list) and msg.get('content') else msg.get('text')
            timestamp = _stamp(msg.get('created_at'))
            if msg.get('attachments') or msg.get('files'):
                warnings.add('Attachments omitted')
        else:
            parent = _string(msg.get('parentId')) or _string(msg.get('parent_id'))
            if parent is None and messages and not isinstance(chat.get('history'), dict):
                warnings.add('Some parent links are unavailable')
            role = _string(msg.get('role')) or 'unknown'
            model = _string(msg.get('model'))
            content = msg.get('content')
            timestamp = _stamp(msg.get('timestamp'))
            if msg.get('files') or msg.get('attachments'):
                warnings.add('Attachments omitted')
        if role == 'unknown':
            warnings.add('Some message roles are unknown')
        messages.append({'id': mid, 'parent_id': parent, 'role': role, 'text': _text(content, warnings),
                         'timestamp': timestamp, 'model': model})
        if len(messages) > MAX_MESSAGES:
            raise ValueError('Export exceeds message limit')
    _graph(messages, active, warnings)
    return {'provider': provider, 'external_id': _string(item.get('id')) or _string(item.get('conversation_id')) or _string(item.get('uuid')) or _string(chat.get('id')),
            'title': _string(chat.get('title')) or _string(item.get('name')) or '',
            'active_id': active, 'messages': messages, 'warnings': sorted(warnings)}


def _records(data, max_conversations=None):
    if max_conversations is None:
        max_conversations = MAX_CONVERSATIONS
    native = native_portability.records(data, max_conversations=max_conversations)
    if native is not None:
        return native
    if isinstance(data, dict):
        if isinstance(data.get('conversations'), list):
            data = data['conversations']
        else:
            data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError('Unsupported conversation format')
    if len(data) > max_conversations or any(not isinstance(item, dict) for item in data):
        raise ValueError('Malformed or oversized conversation list')
    if data[0].get("products") == ["Gemini Apps"]:
        return activity_formats.parse_activity(data)
    if any(isinstance(item.get('mapping'), dict) for item in data):
        chats = [_conversation(item) for item in data if 'mapping' in item]
        if len(chats) < len(data):
            for chat in chats:
                chat['warnings'].append('Non-conversation records omitted')
        return chats
    return [_conversation(item) for item in data]


def parse(raw: bytes) -> list:
    """Parse JSON or ZIP bytes into conversations; reject invalid/oversized inputs."""
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError('Invalid or oversized export')
    try:
        if raw.startswith(b'PK\x03\x04'):
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                members = archive.infolist()
                if len(members) > MAX_MEMBERS:
                    raise ValueError('Export exceeds archive member limit')
                # Reject ambiguous or unsafe names even though entries are not extracted.
                seen = set()
                for member in members:
                    name = member.filename.replace('\\', '/')
                    pieces = name.split('/')
                    if (name.startswith('/') or re.match(r'^[a-zA-Z]:', name)
                            or any(p in ('.', '..', '') for p in pieces[:-1]) or pieces[-1] in ('.', '..')
                            or stat.S_ISLNK(member.external_attr >> 16) or member.flag_bits & 1
                            or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                        raise ValueError('Invalid archive member path')
                    normalized = name.rstrip('/').casefold()
                    if normalized in seen:
                        raise ValueError('Duplicate archive member path')
                    seen.add(normalized)
                # Only JSON is interpreted; entries are never extracted to disk.
                selected = [m for m in members if not m.is_dir() and m.filename.lower().endswith('.json')]
                # ChatGPT may include unrelated JSON beside numbered conversation parts.
                parts = [m for m in selected if re.fullmatch(r'conversations(?:-\d+)?\.json', m.filename.rsplit('/', 1)[-1], re.I)]
                if parts:
                    basenames = [m.filename.rsplit('/', 1)[-1].casefold() for m in parts]
                    if len(set(basenames)) != len(basenames):
                        raise ValueError('Duplicate conversation archive parts')
                    selected = parts
                if not selected or sum(m.file_size for m in selected) > MAX_BYTES:
                    raise ValueError('Archive has no supported JSON or exceeds size limit')
                result = []
                for member in selected:
                    result.extend(_records(_json(archive.read(member)), MAX_CONVERSATIONS - len(result)))
                    if len(result) > MAX_CONVERSATIONS or sum(len(c['messages']) for c in result) > MAX_MESSAGES:
                        raise ValueError('Export exceeds conversation or message limit')
                if len(selected) != len(members):
                    for conversation in result:
                        if 'native_chat' in conversation:
                            # Wrapper warnings are preview-only and must not change
                            # the identity of an identical native conversation.
                            conversation.setdefault('transport_warnings', []).append('Other archive entries omitted')
                        else:
                            conversation['warnings'].append('Other archive entries omitted')
                return result
        if not raw.lstrip(b'\xef\xbb\xbf \t\r\n').startswith((b'[', b'{')):
            return activity_formats.parse_csv(raw)
        result = _records(_json(raw))
        if sum(len(c['messages']) for c in result) > MAX_MESSAGES:
            raise ValueError('Export exceeds message limit')
        return result
    except (zipfile.BadZipFile, zipfile.LargeZipFile, RuntimeError, OSError, EOFError, RecursionError, OverflowError, NotImplementedError, zlib.error):
        raise ValueError('Invalid or unsupported archive') from None
