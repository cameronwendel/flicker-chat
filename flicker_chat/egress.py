"""Validate outbound destinations without resolving names or opening sockets.

For broker-backed effects the adapter supplies a digest of the bytes it will send, applies any
separate disclosure, secret and spend policy, and authorizes immediately before
connecting. It uses the canonical destination and refuses redirects on response.
An admission is a description for that one dispatch.

Ordinary chat uses the endpoint check for offline enforcement. The opt-in
agent server also binds purpose, method, route, body and revisions at dispatch.
Its owner broker requires independent grants and records admission before I/O.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from itertools import islice

from .policy import ActionRequest, PolicyBroker, Scope

_PURPOSE_SCOPES = {
    "chat": frozenset({"session", "conversation", "worker"}),
    "discovery": frozenset({"session"}),
    "embeddings": frozenset({"session", "conversation"}),
    "calibration": frozenset({"session", "conversation"}),
    "vector_worker": frozenset({"worker"}),
}
_LOOPBACK = re.compile(r"loopback:([1-9][0-9]{0,4})", re.ASCII | re.IGNORECASE)
_LOCAL_HTTP = re.compile(r"http://(?:localhost|127\.0\.0\.1):([1-9][0-9]{0,4})/?",
                         re.ASCII | re.IGNORECASE)
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HTTPS_ORIGIN = re.compile(rf"(?:https://)?({_LABEL}(?:\.{_LABEL})+)(?::443)?/?",
                           re.ASCII | re.IGNORECASE)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_EMPTY_BODY = hashlib.sha256(b"").hexdigest()


class EgressDenied(RuntimeError):
    """The requested outbound effect cannot proceed."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


class OfflineRefused(EgressDenied):
    """Offline-only mode blocks this destination."""


class RedirectRefused(EgressDenied):
    """A transport returned a redirect, which cannot be followed."""


@dataclass(frozen=True, slots=True)
class Destination:
    scheme: str
    host: str
    port: int

    @property
    def loopback(self):
        return self.scheme == "http" and self.host == "127.0.0.1"

    @property
    def target(self):
        if self.loopback:
            return f"loopback:{self.port}"
        return self.host


@dataclass(frozen=True, slots=True)
class EgressRequest:
    destination: str = field(repr=False)
    purpose: str
    payload_size: int | str
    authority_id: str = field(repr=False)
    scope: Scope
    revision: str = field(repr=False)
    payload_sha256: str | None = field(default=None, repr=False)
    method: str | None = None
    route: str | None = field(default=None, repr=False)
    credential_revision: str | None = field(default=None, repr=False)

    @classmethod
    def from_payload(cls, *, destination, purpose, authority_id, scope, revision,
                     method, route, credential_revision, payload):
        """Construct a dispatch identity from the exact bytes about to be sent."""
        if type(payload) is not bytes:
            raise EgressDenied("invalid_payload", "The outbound body must be bytes.")
        return cls(destination, purpose, len(payload), authority_id, scope, revision,
                   hashlib.sha256(payload).hexdigest(), method, route, credential_revision)


@dataclass(frozen=True, slots=True)
class EgressAdmission:
    destination: Destination
    purpose: str
    payload_size: int | str

    def manifest(self):
        """Describe the admission without raw URLs, digests or credential material."""
        return dict(destination=self.destination.target, purpose=self.purpose, payload_bytes=self.payload_size)


def _destination(value):
    if type(value) is str and len(value) <= 512:
        if local := (_LOOPBACK.fullmatch(value) or _LOCAL_HTTP.fullmatch(value)):
            port = int(local[1])
            if port <= 65535:
                # Match the current IPv4-only transports and credential target format.
                # The localhost spelling is mapped directly to this IP without DNS.
                return Destination("http", "127.0.0.1", port)
        if origin := _HTTPS_ORIGIN.fullmatch(value):
            host = origin[1].lower()
            if len(host) <= 253 and host.rsplit(".", 1)[1][0].isalpha():
                return Destination("https", host, 443)
    raise EgressDenied("invalid_destination", "Choose a supported loopback endpoint or HTTPS origin.")


def reject_redirect(status):
    """Refuse every HTTP 3xx response without inspecting its Location header."""
    if type(status) is not int or not 100 <= status <= 599:
        raise EgressDenied("invalid_response_status", "The transport returned an invalid HTTP status.")
    if 300 <= status < 400:
        raise RedirectRefused("redirect_refused", f"The outbound request returned a redirect (HTTP {status}).")


class EgressPolicy:
    """Validate trusted configuration and bind a request to an exact broker grant."""

    def __init__(self, *, offline_only=False, allowed_https=()):
        if type(offline_only) is not bool or isinstance(allowed_https, (str, bytes)):
            raise ValueError("Invalid egress policy configuration.")
        hosts = tuple(islice(allowed_https, 65))
        if len(hosts) > 64:
            raise ValueError("The HTTPS allowlist exceeds its size limit.")
        allowed = [_destination(host) for host in hosts]
        if any(host.loopback for host in allowed):
            raise ValueError("The HTTPS allowlist accepts HTTPS origins only.")
        self._offline_only = offline_only
        self._allowed_https = frozenset(host.host for host in allowed)

    def _allowed_destination(self, target):
        destination = _destination(target)
        if not destination.loopback:
            if self._offline_only:
                raise OfflineRefused("offline_only", "Offline-only mode blocks this outbound request.")
            if destination.host not in self._allowed_https:
                raise EgressDenied("host_denied", "The HTTPS origin is outside the configured allowlist.")
        return destination

    def check_openai_catalog(self, target, method, route):
        """Authorize only the ChatGPT account catalog, outside general discovery."""
        destination = self._allowed_destination(target)
        if (target, method, route) != ("api.openai.com", "GET", "/v1/models"):
            raise EgressDenied("purpose_denied", "Invalid ChatGPT model catalog request.")
        return destination

    def check_endpoint(self, target, purpose):
        """Apply endpoint constraints before the caller's dispatch checks."""
        destination = self._allowed_destination(target)
        if type(purpose) is not str or purpose not in _PURPOSE_SCOPES:
            raise EgressDenied("invalid_purpose", "The outbound request has an unknown purpose.")
        if not destination.loopback and purpose != "chat":
            raise EgressDenied("purpose_denied", "This purpose requires a loopback destination.")
        return destination

    def _validate(self, request):
        if type(request) is not EgressRequest:
            raise EgressDenied("invalid_request", "The outbound request is invalid.")
        purpose, size, digest = request.purpose, request.payload_size, request.payload_sha256
        destination = self.check_endpoint(request.destination, purpose)
        if type(request.scope) is not Scope or request.scope.kind not in _PURPOSE_SCOPES[purpose]:
            raise EgressDenied("scope_denied", "This scope cannot authorize the outbound purpose.")
        if not ((type(size) is int and 0 <= size < 2**63) or (type(size) is str and size == "unknown")):
            raise EgressDenied("invalid_payload_size", "The outbound payload size is invalid.")
        if size == 0 and digest is None:
            digest = _EMPTY_BODY
        if type(digest) is not str or not _SHA256.fullmatch(digest) or (size == 0 and digest != _EMPTY_BODY):
            raise EgressDenied("invalid_payload_digest", "Provide the digest of the exact outbound payload.")
        # Legacy callers can still inspect the older action contract. The
        # dispatch boundary requires all three transport fields explicitly.
        if any(x is not None for x in (request.method, request.route, request.credential_revision)):
            if (type(request.method) is not str or request.method not in {"GET", "POST"}
                    or type(request.route) is not str or not 1 <= len(request.route) <= 2048
                    or not re.fullmatch(r"/[A-Za-z0-9_./:%-]*", request.route, re.ASCII)
                    or request.route.startswith("//") or "%" in request.route
                    or any(part in {".", ".."} for part in request.route.split("/"))
                    or type(request.credential_revision) is not str
                    or not 1 <= len(request.credential_revision) <= 256):
                raise EgressDenied("invalid_transport", "The outbound transport identity is invalid.")
        binding = json.dumps([destination.target, purpose, size, digest, request.method,
                              request.route, request.credential_revision], separators=(",", ":")).encode()
        description = "an unknown number of bytes" if size == "unknown" else f"{size} bytes"
        try:
            action = ActionRequest(
                authority_id=request.authority_id, scope=request.scope, capability="net_egress",
                target=destination.target, action_digest=hashlib.sha256(binding).hexdigest(),
                preview=(f"Send {description} to {destination.target} for {purpose}."
                         + (f" {request.method} {request.route}" if request.method else "")),
                revision=request.revision,
            )
        except ValueError:
            raise EgressDenied("invalid_context", "The outbound authorization context is invalid.") from None
        return destination, action

    def actions(self, request, *, privileged_authority_id=None, privileged_scope=None):
        """Build independent approvals for the complete dispatch effect."""
        destination, base = self._validate(request)
        if (request.method is None or request.route is None or request.credential_revision is None
                or type(request.payload_size) is not int):
            raise EgressDenied("invalid_transport", "A complete transport identity is required.")
        from dataclasses import replace
        actions = {"net_egress": base}
        if request.payload_size:
            actions["data.disclose"] = replace(base, capability="data.disclose",
                                                preview="Disclose the outbound request body.")
        privileged_authority_id = privileged_authority_id or request.authority_id
        privileged_scope = privileged_scope or request.scope
        if request.credential_revision != "none":
            actions["secret.use"] = replace(base, capability="secret.use",
                                            authority_id=privileged_authority_id, scope=privileged_scope,
                                            preview="Use the selected credential for this request.")
        if not destination.loopback:
            actions["spend"] = replace(base, capability="spend", authority_id=privileged_authority_id,
                                       scope=privileged_scope, preview="Authorize hosted model spend.")
        return actions

    def action(self, request):
        """Construct the canonical action for an owner to preview and confirm."""
        return self._validate(request)[1]

    def authorize(self, broker, request, *, grant_id=None):
        """Recheck policy and consume the exact single-use authorization before transport."""
        destination, action = self._validate(request)
        if type(broker) is not PolicyBroker:
            raise EgressDenied("invalid_broker", "The outbound request requires a policy broker.")
        decision = broker.authorize(action, grant_id=grant_id)
        if decision.effect != "allow":
            raise EgressDenied(decision.reason, "The outbound request lacks a matching approval.")
        return EgressAdmission(destination, request.purpose, request.payload_size)
