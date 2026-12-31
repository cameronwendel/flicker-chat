"""Best-effort diagnostic scrubbing for known credentials and auth fields.

Use this on human-readable text. Input beyond the bound is omitted whole.
Unknown encodings, partial values and arbitrary rearrangements can survive.
Keep credentials out of diagnostic inputs and records wherever possible.
"""

import base64
import json
import re
from itertools import islice
from urllib.parse import quote, quote_plus


_MARK = "[REDACTED]"
_MAX_TEXT = 65_536
_MAX_SECRETS = 64
_MAX_SECRET = 4_096
_FIELD = re.compile(
    r"(?im)(\b(?:proxy-authorization|authorization|x-(?:goog-)?api-key|api[_-]key|access[_-]token)"
    r"[\"']?[ \t]*[:=][ \t]*)([^\r\n]*(?:\r?\n[ \t]+[^\r\n]*)*)"
)
_WRAPPABLE = re.compile(r"[A-Za-z0-9_./+~=-]{8,128}")
_GAP = r"(?:[ \t\r\n]{0,4}|[\"'][ \t]{0,4}\+[ \t]{0,4}[\"'])"


def _encodings(value):
    raw = value.encode("utf-8")
    variants = {value, quote(value, safe=""), quote_plus(value),
                json.dumps(value, ensure_ascii=True)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1]}
    for encoder in (base64.b64encode, base64.urlsafe_b64encode):
        token = encoder(raw).decode("ascii")
        variants.update((token, token.rstrip("=")))
    return variants


def _hide_spans(text, spans):
    if not spans:
        return text
    parts = []
    offset = 0
    start, end = spans[0]
    for left, right in spans[1:]:
        if left <= end:
            end = max(end, right)
        else:
            parts.extend((text[offset:start], _MARK))
            offset, start, end = end, left, right
    parts.extend((text[offset:start], _MARK, text[end:]))
    result = "".join(parts)
    return result if len(result) <= _MAX_TEXT else _MARK


def scrub(text: str, known_secrets=()) -> str:
    """Remove recognizable credentials before displaying diagnostic text."""
    if type(text) is not str:
        raise TypeError("Diagnostic redaction requires text.")
    if len(text) > _MAX_TEXT:
        return _MARK
    if isinstance(known_secrets, str):
        known_secrets = (known_secrets,)
    known = tuple(islice(known_secrets, _MAX_SECRETS + 1))
    if len(known) > _MAX_SECRETS or any(type(value) is not str or len(value) > _MAX_SECRET for value in known):
        return _MARK

    spans = {match.span(2) for match in _FIELD.finditer(text)}
    try:
        values = set(known) - {""}
        variants = {candidate for value in values for candidate in _encodings(value)}
    except UnicodeError:
        return _MARK
    patterns = {_GAP.join(re.escape(character) for character in value)
                for value in values if _WRAPPABLE.fullmatch(value)}
    patterns.update(re.escape(variant) for variant in variants)
    for pattern in patterns:
        spans.update(match.span() for match in re.finditer(pattern, text))
        if len(spans) > _MAX_TEXT:
            return _MARK
    return _hide_spans(text, sorted(spans))
