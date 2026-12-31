"""In-memory handles for credentials approved for an exact outbound header.

Trusted callers keep one store per issued authority and construct the approval
from target(). Finish egress admission before resolving at dispatch and hand the
returned fields directly to the transport. Keep returned header values out of
prompts, argv, diagnostics and storage.
"""

import re
import threading
import uuid
from typing import Protocol

from .policy import ActionRequest, PolicyBroker


_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_HANDLE = re.compile(r"\$\{secret:([a-z][a-z0-9_-]{0,63})\}")
_AUTHORITY = re.compile(r"[0-9a-f]{64}")
_CREDENTIAL = re.compile(r"[!-~]{1,4096}")
_LOOPBACK = re.compile(r"loopback:([1-9][0-9]{0,4})")
_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_HEADERS = {"authorization": "Authorization", "x-api-key": "x-api-key",
            "x-goog-api-key": "x-goog-api-key"}


class SecretError(ValueError):
    """A handle, destination or secret authorization was refused."""


class SecretAdapter(Protocol):
    """Internal credential storage interface for later trusted adapters."""

    def get(self, name: str) -> str | None: ...
    def put(self, name: str, value: str) -> None: ...
    def delete(self, name: str) -> bool: ...
    def list(self) -> tuple[str, ...]: ...


def _matches(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _check_name(name):
    if not _matches(_NAME, name):
        raise SecretError("Secret name is invalid.")


def _handle_name(handle):
    match = _HANDLE.fullmatch(handle) if type(handle) is str else None
    if match is None:
        raise SecretError("Expected a complete secret handle.")
    return match[1]


def _check_destination(destination):
    if type(destination) is not str or len(destination) > 253:
        raise SecretError("Secret destination is invalid.")
    loopback = _LOOPBACK.fullmatch(destination)
    if loopback is not None and int(loopback[1]) <= 65_535:
        return
    labels = destination.split(".")
    if (len(labels) >= 2 and labels[-1] and labels[-1][0].isalpha()
            and all(_DNS_LABEL.fullmatch(label) for label in labels)):
        return
    raise SecretError("Use a canonical hosted name or loopback port for a secret destination.")


def _check_header(header):
    if type(header) is not str or header not in _HEADERS:
        raise SecretError("Secret use requires a supported authorization header.")


class MemorySecrets:
    """Temporary credential storage scoped to one policy authority."""

    __slots__ = ("_authority_id", "_entries", "_lock")

    def __init__(self, authority_id: str):
        if not _matches(_AUTHORITY, authority_id):
            raise SecretError("Secret storage requires an issued authority identifier.")
        self._authority_id = authority_id
        self._entries = {}
        self._lock = threading.Lock()

    def __reduce_ex__(self, _protocol):
        raise TypeError("Credential storage cannot be serialized.")

    def put(self, name: str, value: str) -> None:
        _check_name(name)
        if not _matches(_CREDENTIAL, value):
            raise SecretError("Secret value is not a supported header credential.")
        with self._lock:
            self._entries[name] = (uuid.uuid4().hex, value)

    def delete(self, name: str) -> bool:
        _check_name(name)
        with self._lock:
            return self._entries.pop(name, None) is not None

    def list(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._entries))

    def _target(self, name, destination, header):
        entry = self._entries.get(name)
        if entry is None:
            raise SecretError("Secret handle is unavailable.")
        return f"{destination}/{header}/${{secret:{name}}}/{entry[0]}"

    def target(self, handle: str, destination: str, header: str) -> str:
        """Build an approval target from the credential's current revision."""
        name = _handle_name(handle)
        _check_destination(destination)
        _check_header(header)
        with self._lock:
            return self._target(name, destination, header)

    def resolve(self, handle: str, destination: str, header: str, *, broker: PolicyBroker,
                request: ActionRequest, grant_id: str) -> dict[str, str]:
        """Consume the exact live secret-use grant and return only the outbound header."""
        name = _handle_name(handle)
        _check_destination(destination)
        _check_header(header)
        if (type(broker) is not PolicyBroker or type(request) is not ActionRequest
                or request.capability != "secret.use" or request.authority_id != self._authority_id):
            raise SecretError("Secret use was not authorized for this request.")
        with self._lock:
            if request.target != self._target(name, destination, header):
                raise SecretError("Secret use was not authorized for this request.")
            if broker.authorize(request, grant_id=grant_id).effect != "allow":
                raise SecretError("Secret use was not authorized for this request.")
            value = self._entries[name][1]
            if header == "authorization":
                value = "Bearer " + value
            return {_HEADERS[header]: value}
