"""Bounded, content-free observations from BYOK chat responses.

Rate limits describe provider buckets, which may be shared by keys or models.
They are observations, not guarantees of future capacity.
"""
import datetime
import email.utils
import re
import time

_MAX_COUNT = 2**63 - 1
_MAX_SECONDS = 7 * 24 * 60 * 60


def _count(value):
    return value if type(value) is int and 0 <= value <= _MAX_COUNT else None


def _header(response, name):
    getter = getattr(response, 'getheader', None)
    if not callable(getter):
        return None
    value = getter(name)
    return value.strip() if isinstance(value, str) and len(value) <= 128 else None


def _integer(value):
    if not value or not re.fullmatch(r'[0-9]{1,19}', value):
        return None
    return _count(int(value))


def _seconds(value):
    if not value or not re.fullmatch(r'\d{1,7}(?:\.\d{1,6})?', value):
        return None
    seconds = float(value)
    return seconds if seconds <= _MAX_SECONDS else None


def _duration(value):
    # OpenAI reports compound durations such as 1m30s and 200ms.
    if not value or len(value) > 64:
        return None
    parts = list(re.finditer(r'(\d{1,7}(?:\.\d{1,6})?)(ms|s|m|h)', value))
    if not parts or ''.join(p.group(0) for p in parts) != value:
        return None
    seconds = sum(float(p.group(1)) * {'ms': .001, 's': 1, 'm': 60, 'h': 3600}[p.group(2)] for p in parts)
    return seconds if seconds <= _MAX_SECONDS else None


def _date_seconds(value, now, *, rfc3339=False):
    if not value:
        return None
    try:
        date = (datetime.datetime.fromisoformat(value.replace('Z', '+00:00')) if rfc3339
                else email.utils.parsedate_to_datetime(value))
        if date.tzinfo is None:
            return None
        seconds = max(0, date.timestamp() - now)
        return seconds if seconds <= _MAX_SECONDS else None
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def response_metadata(provider, response, now=None):
    """Read only known headers, without retaining raw values or identifiers."""
    now = time.time() if now is None else now
    status = response.status
    result = {'http_status': status} if type(status) is int and 100 <= status <= 599 else {}
    retry = _header(response, 'retry-after')
    retry = _seconds(retry) if retry and re.fullmatch(r'\d{1,7}(?:\.\d{1,6})?', retry) else _date_seconds(retry, now)
    if provider == 'openai':
        milliseconds = _integer(_header(response, 'retry-after-ms'))
        if milliseconds is not None and milliseconds <= _MAX_SECONDS * 1000:
            retry = milliseconds / 1000
    if retry is not None:
        result['retry_after_seconds'] = retry
    # Groq uses these same names and duration syntax, with requests per day
    # and tokens per minute; these observations do not describe other buckets.
    if provider in ('openai', 'openrouter', 'anthropic', 'groq'):
        prefix = 'anthropic-ratelimit-' if provider == 'anthropic' else 'x-ratelimit-'
        for unit in ('requests', 'tokens'):
            for kind in ('limit', 'remaining', 'reset'):
                name = (prefix + unit + '-' + kind if provider == 'anthropic'
                        else prefix + kind + '-' + unit)
                value = _header(response, name)
                if kind == 'reset':
                    value = _date_seconds(value, now, rfc3339=True) if provider == 'anthropic' else _duration(value)
                    key = 'reset_' + unit + '_seconds'
                else:
                    value = _integer(value)
                    key = ('request_limit' if unit == 'requests' else 'token_limit') if kind == 'limit' else 'remaining_' + unit
                if value is not None:
                    result[key] = value
        if provider == 'openrouter' and status == 429:
            for kind, key in (('limit', 'request_limit'), ('remaining', 'remaining_requests')):
                value = _integer(_header(response, prefix + kind))
                if value is not None and key not in result:
                    result[key] = value
            reset = _integer(_header(response, prefix + 'reset'))
            seconds = max(0, reset / 1000 - now) if reset is not None else None
            if seconds is not None and seconds <= _MAX_SECONDS and 'reset_requests_seconds' not in result:
                result['reset_requests_seconds'] = seconds
    return result


def total_tokens(provider, data):
    if not isinstance(data, dict):
        return None
    usage = data.get('usageMetadata' if provider == 'google' else 'usage')
    if not isinstance(usage, dict):
        return None
    if provider == 'anthropic':
        counts = [_count(usage.get('input_tokens')), _count(usage.get('output_tokens'))]
        counts += [_count(usage.get(key, 0)) for key in ('cache_read_input_tokens', 'cache_creation_input_tokens')]
        return _count(sum(counts)) if all(c is not None for c in counts) else None
    # Gemini can report thoughts and tool consumption separately. Do not
    # infer a Gemini total from prompt and visible candidates alone.
    if provider == 'google':
        return _count(usage.get('totalTokenCount'))
    if 'total_tokens' in usage:
        return _count(usage['total_tokens'])
    fields = ('input_tokens', 'output_tokens') if provider == 'xai' else ('prompt_tokens', 'completion_tokens')
    counts = [_count(usage.get(field)) for field in fields]
    return _count(sum(counts)) if all(c is not None for c in counts) else None
