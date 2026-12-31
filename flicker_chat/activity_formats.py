"""Experimental parsers for explicitly labeled activity records.

Each record is isolated: activity exports do not establish chat boundaries or
complete transcripts. These parsers perform no network or filesystem access.
"""
import csv
import io

MAX_BYTES = 32 * 1024 * 1024
MAX_RECORDS = 10000
MAX_TEXT = 1024 * 1024


def _text(value, *, required=False):
    if value is None and not required:
        return None
    if not isinstance(value, str) or len(value) > MAX_TEXT or (required and not value.strip()):
        raise ValueError('Invalid activity field')
    try:
        value.encode('utf-8')
    except UnicodeError:
        raise ValueError('Invalid activity field') from None
    return value


def _record(provider, text, role, timestamp, external_id, warnings):
    return {'provider': provider, 'external_id': external_id, 'title': '', 'active_id': None,
            'messages': [{'id': 'activity-1', 'parent_id': None, 'role': role,
                          'text': text, 'timestamp': timestamp, 'model': None}],
            'warnings': warnings}


def parse_csv(raw: bytes) -> list:
    """Accept only a labeled Copilot CSV: provider, role, content[, timestamp].

    Provider must be 'Microsoft Copilot' on every row. This deliberately
    narrow experimental schema does not assert compatibility with all exports.
    """
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError('Invalid or oversized activity export')
    try:
        reader = csv.reader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
        header = next(reader)
        if len(header) != len(set(header)) or not {'provider', 'role', 'content'} <= set(header):
            raise ValueError('Unsupported Copilot activity CSV')
        # Unknown columns are not imported. No inferred conversation grouping.
        indexes = {name: header.index(name) for name in ('provider', 'role', 'content')}
        timestamp_index = header.index('timestamp') if 'timestamp' in header else None
        records = []
        for row in reader:
            if len(row) != len(header) or len(records) >= MAX_RECORDS:
                raise ValueError('Malformed or oversized activity export')
            if row[indexes['provider']] != 'Microsoft Copilot' or row[indexes['role']] not in ('user', 'assistant'):
                raise ValueError('Unsupported Copilot activity record')
            text = _text(row[indexes['content']], required=True)
            timestamp = _text(row[timestamp_index]) or None if timestamp_index is not None else None
            records.append(_record('Microsoft Copilot', text, row[indexes['role']], timestamp, None,
                                   ['Experimental activity record; session boundaries and transcript completeness are unknown',
                                    'Other CSV fields omitted']))
        if not records:
            raise ValueError('Empty activity export')
        return records
    except (UnicodeError, csv.Error, StopIteration):
        raise ValueError('Invalid Copilot activity CSV') from None


def parse_activity(value) -> list:
    """Accept Gemini Apps My Activity JSON entries with explicit prompt titles.

    This is a narrow English-language variant, not a general Takeout parser.
    """
    if not isinstance(value, list) or not value or len(value) > MAX_RECORDS:
        raise ValueError('Unsupported or oversized activity export')
    records = []
    total_bytes = 0
    for item in value:
        if not isinstance(item, dict) or item.get('products') != ['Gemini Apps']:
            raise ValueError('Unsupported Gemini activity record')
        title = _text(item.get('title'), required=True)
        if not title.startswith('Prompted ') or not title[len('Prompted '):].strip():
            raise ValueError('Unsupported Gemini activity record')
        prompt = _text(title[len('Prompted '):], required=True)
        timestamp = _text(item.get('time'))
        total_bytes += len(prompt.encode('utf-8')) + len((timestamp or '').encode('utf-8'))
        if total_bytes > MAX_BYTES:
            raise ValueError('Activity export exceeds text limit')
        records.append(_record('Gemini', prompt, 'user', timestamp, None,
                               ['Experimental activity record; session boundaries and transcript completeness are unknown',
                                'Other activity fields omitted']))
    return records
