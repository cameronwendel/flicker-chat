"""Opt-in, in-memory inspection of explicitly approved synthetic fixtures.

Wrap an injected fixture responder with SyntheticTrajectory. Only exact
canonical JSON values pre-approved by the fixture author can be captured.
Unknown payloads and exception messages are never retained. This is not a
redactor for private traffic. Never use it with real credentials or user data.
"""

import hashlib
import json
import re


_CREDENTIAL = re.compile(
    r"(?i)(?:\bsk-[a-z0-9_-]{8,}|\bgh[pousr]_[a-z0-9_]{12,}|"
    r"\bbearer\s+[a-z0-9._~+/-]{8,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
_SENSITIVE_KEYS = frozenset({"api_key", "apikey", "authorization", "password",
                             "access_token", "refresh_token", "secret", "credential"})


def _safe(value, depth=0):
    """Reject common credential forms in fixture approvals as a second check."""
    if depth > 32:
        return False
    if type(value) is str:
        return not _CREDENTIAL.search(value)
    if type(value) is list:
        return all(_safe(item, depth + 1) for item in value)
    if type(value) is dict:
        return all(type(k) is str and k.lower().replace("-", "_") not in _SENSITIVE_KEYS
                   and _safe(k, depth + 1) and _safe(v, depth + 1) for k, v in value.items())
    return value is None or type(value) in (bool, int, float)


def _wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


class SyntheticTrajectory:
    """Callable responder wrapper with bounded capture and explicit fixture allowlists.

    Approvals must be synthetic JSON values supplied by the fixture author.
    They are copied on construction. export() returns a detached JSON value.
    No filesystem writes, network access, or transport interception occur.
    """

    def __init__(self, respond, *, approved_requests=(), approved_responses=(),
                 max_rounds=32, max_bytes=262144):
        if (type(max_rounds) is not int or not 1 <= max_rounds <= 32
                or type(max_bytes) is not int or not 1 <= max_bytes <= 1048576):
            raise ValueError("Invalid synthetic capture limits.")
        self._respond = respond
        self._max_rounds = max_rounds
        self._max_bytes = max_bytes
        self._requests = self._approved(approved_requests)
        self._responses = self._approved(approved_responses)
        self._records = []
        self._used = 0
        self._rounds = 0
        self._omitted = 0

    @classmethod
    def rehearsal(cls, respond):
        """Pin the three reviewed synthetic-repair-v1 wire pairs.

        Changes to the fixture, prompt or schema omit affected values until
        the new synthetic wire data is reviewed and the pins are updated.
        """
        capture = cls(respond, max_rounds=3, max_bytes=16384)
        capture._requests = frozenset(map(bytes.fromhex, (
            "e98fb76be78f89f0a7e4fc87f49bc6171ff9fa9c252d56093797e44568066f68",
            "94f59b3540527c7f62f7bdcd2c4919a7787cfb6496e1872279a2b0fd3c21a4f7",
            "63944d96668fd8ee102a8431759e63b7dbf15aa32dd313c247f872716b1b78a5")))
        capture._responses = frozenset(map(bytes.fromhex, (
            "9043d40c04238ae0033f1bf6aeab9bd7a34098b5677e3673c8c69a5aca69d5fa",
            "b83c5ee583132852cbe1af5a5cf6899698b49d78711f54018abab1bb0cb288f3",
            "9b85ff7922f190a9aa169567f94790adb2823c2a3d15957fd700afea8e59b03c")))
        return capture

    def _approved(self, fixtures):
        approved = set()
        total = 0
        for value in fixtures:
            if not _safe(value):
                raise ValueError("Credential-like data cannot be approved for capture.")
            raw = _wire(value)
            if len(raw) > self._max_bytes:
                raise ValueError("Approved fixture exceeds the capture limit.")
            digest = hashlib.sha256(raw).digest()
            if digest not in approved:
                total += len(raw)
                if total > self._max_bytes:
                    raise ValueError("Approved fixtures exceed the capture limit.")
                approved.add(digest)
        return frozenset(approved)

    def _capture(self, value, approved):
        try:
            raw = _wire(value)
        except (TypeError, ValueError, UnicodeError, RecursionError):
            return {"omitted": "invalid_json"}
        if hashlib.sha256(raw).digest() not in approved:
            return {"omitted": "unapproved"}
        if self._used + len(raw) > self._max_bytes:
            return {"omitted": "capture_limit"}
        self._used += len(raw)
        return {"sha256": hashlib.sha256(raw).hexdigest(), "value": json.loads(raw)}

    def __call__(self, body):
        index = self._rounds
        self._rounds += 1
        record = None
        if index < self._max_rounds:
            record = {"round": index, "request": self._capture(body, self._requests)}
            self._records.append(record)
        else:
            self._omitted += 1
        try:
            response = self._respond(body)
        except Exception:
            if record is not None:
                record["outcome"] = "failed"
            raise
        if record is not None:
            record["outcome"] = "returned"
            record["response"] = self._capture(response, self._responses)
        return response

    def export(self):
        """Return a detached inspection record. Omitted fields cannot be replayed."""
        return json.loads(_wire(dict(version=1, synthetic_only=True, rounds=self._rounds,
                                     omitted_rounds=self._omitted, records=self._records)))
