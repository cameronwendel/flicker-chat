"""In-memory authorization state for trusted application callers.

The application must authenticate an owner before issuing sessions or accepting
confirmations. Adapters construct requests from canonical effect parameters,
current scope and revisions, and verified runtime facts. A grant admits one use.
Adapters still enforce containment and durable audit admission. Automatic bound
reads and reusable session write grants depend on workspace enforcement.

Integration interface (server wiring; lead-owned routes must follow it):

- Construct one broker per process with ``require_trusted_bootstrap=True``.
  Browser settings tokens and every other client-supplied string are NOT
  authorization identities: they may select a settings connection, but they
  must never be passed as ``owner``, ``authority_id`` or a bootstrap proof.
- Mint owners only from trusted server code, after local owner
  authentication, via ``broker.bootstrap_owner(broker.owner_bootstrap)``.
  ``owner_bootstrap`` is an opaque in-process capability object (not a
  string); hold it only in server wiring and never derive it from request
  data. With the flag set, the legacy ``issue_session()`` path is refused.
- Issue scoped authorities with ``issue_scope(owner_token, Scope(...))``
  using the server-held owner token returned by bootstrap; keep tokens
  server-side and place only server-issued authority IDs into internal
  ``ActionRequest`` objects built by adapters from verified scope facts.
- ``prepare`` -> owner-only ``confirm`` -> single-use ``authorize`` is the
  only admission path. Tokens, previews and grants are in-memory only:
  expiry, revocation, capacity eviction and process restart invalidate them.
"""

import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Literal

from .capabilities import REGISTRY, ScopeKind


_DIGEST = re.compile(r"[0-9a-f]{64}")
_SESSION_TTL = 1_800
_APPROVAL_TTL = 120


def _require_text(value, limit, label):
    if type(value) is str and 0 < len(value) <= limit:
        try:
            if len(value.encode("utf-8")) <= limit:
                return
        except UnicodeError:
            pass
    raise ValueError(f"Invalid {label}.")


@dataclass(frozen=True, slots=True)
class Scope:
    kind: ScopeKind
    thread_id: str | None = None
    project_id: str | None = None
    worker_id: str | None = None

    def __post_init__(self):
        if type(self.kind) is not str:
            raise ValueError("Invalid policy scope.")
        match self.kind, self.thread_id, self.project_id, self.worker_id:
            case "session", None, None, None:
                return
            case "conversation", str(thread), None, None:
                _require_text(thread, 128, "thread ID")
            case "worker", str(thread), None, str(worker):
                _require_text(thread, 128, "thread ID")
                _require_text(worker, 128, "worker ID")
            case "project", str(thread), str(project), None:
                _require_text(thread, 128, "thread ID")
                _require_text(project, 128, "project ID")
            case _:
                raise ValueError("Invalid policy scope.")


_SESSION_SCOPE = Scope("session")


@dataclass(frozen=True, slots=True)
class ActionRequest:
    authority_id: str = field(repr=False)
    scope: Scope
    capability: str
    target: str = field(repr=False)
    action_digest: str = field(repr=False)
    preview: str = field(repr=False)
    revision: str = field(repr=False)
    isolation_verified: bool = False

    def __post_init__(self):
        if type(self.scope) is not Scope or type(self.isolation_verified) is not bool:
            raise ValueError("Invalid action scope or isolation status.")
        _require_text(self.authority_id, 128, "authority ID")
        _require_text(self.capability, 128, "capability name")
        _require_text(self.target, 2_048, "action target")
        _require_text(self.preview, 8_192, "action preview")
        _require_text(self.revision, 256, "action revision")
        if type(self.action_digest) is not str or not _DIGEST.fullmatch(self.action_digest):
            raise ValueError("Invalid action digest.")


@dataclass(frozen=True, slots=True)
class Decision:
    effect: Literal["allow", "ask", "deny"]
    reason: str
    preview_id: str | None = field(default=None, repr=False)
    grant_id: str | None = field(default=None, repr=False)
    expires_at: float | None = None


@dataclass(frozen=True, slots=True)
class Grant:
    grant_id: str = field(repr=False)
    expires_at: float


class PolicyDenied(ValueError):
    """A session could not issue an authority or confirm a preview."""


def secret_scope_admission(broker, request, *, execution_scope):
    """Reject worker execution before secret resolution, even with a spoofed request.

    execution_scope must come from the trusted executor, never request data.
    The broker independently checks the request's issued authority.
    """
    if (type(broker) is not PolicyBroker or type(request) is not ActionRequest
            or request.capability != "secret.use" or type(execution_scope) is not Scope
            or execution_scope.kind == "worker" or request.scope != execution_scope):
        raise PolicyDenied("secret_scope_denied")
    decision = broker.recheck_dispatch((request,))
    if decision.effect != "allow":
        raise PolicyDenied(decision.reason)


class OwnerBootstrap:
    """Opaque, server-held proof of trusted local owner authentication.

    Identity is the proof: only the exact instance a broker created (exposed
    as ``PolicyBroker.owner_bootstrap`` for trusted server wiring) can mint
    owners via ``bootstrap_owner``. It is deliberately not a string token, so
    no client-supplied value — browser settings token, forged owner ID or
    copied hex string — can ever satisfy the check. In-process code that can
    read the broker property is already inside the trusted server boundary.
    """

    __slots__ = ()

    def __repr__(self):
        return "<OwnerBootstrap>"


@dataclass(frozen=True, slots=True)
class _ScopedAuthority:
    owner: str
    scope: Scope


@dataclass(frozen=True, slots=True)
class _Approval:
    owner: str
    request: ActionRequest
    expires_at: float
    confirmed: bool = False


class PolicyBroker:
    """Issue session-bound authorities and admit exact, single-use approvals.

    Only the owner session can confirm. A scoped authority can present a grant
    for use. Expiry values use this broker's monotonic clock. All state expires
    on restart, and capacity eviction removes the corresponding authorizations.
    """

    def __init__(self, *, clock=time.monotonic, capacity: int = 128,
                 require_trusted_bootstrap: bool = False):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Policy capacity must be a positive integer.")
        if type(require_trusted_bootstrap) is not bool:
            raise ValueError("Policy bootstrap requirement must be a boolean.")
        self._clock = clock
        self._capacity = capacity
        self._require_trusted_bootstrap = require_trusted_bootstrap
        self._bootstrap = OwnerBootstrap()
        self._lock = threading.Lock()
        self._sessions: dict[str, float] = {}
        self._authorities: dict[str, _ScopedAuthority] = {}
        self._approvals: dict[str, _Approval] = {}

    def _store(self, entries, key, value):
        if len(entries) >= self._capacity:
            entries.pop(next(iter(entries)))
        entries[key] = value

    def _prune(self, now):
        # The bounded stores are owned by the broker lock for each transition.
        self._sessions = {key: expiry for key, expiry in self._sessions.items() if expiry > now}
        self._authorities = {key: value for key, value in self._authorities.items()
                             if value.owner in self._sessions}
        self._approvals = {key: value for key, value in self._approvals.items()
                           if value.expires_at > now and value.owner in self._sessions
                           and (value.request.authority_id == value.owner
                                or value.request.authority_id in self._authorities)}

    @property
    def owner_bootstrap(self) -> OwnerBootstrap:
        """The server-held bootstrap capability for trusted wiring only.

        Never expose this object across a request boundary or derive it from
        client data; possession by trusted server code is the authentication
        boundary established by the local owner check that precedes it.
        """
        return self._bootstrap

    def _mint_session_locked(self) -> str:
        now = self._clock()
        self._prune(now)
        owner = secrets.token_hex(32)
        self._store(self._sessions, owner, now + _SESSION_TTL)
        self._prune(now)
        return owner

    def bootstrap_owner(self, capability) -> str:
        """Mint an owner only for this broker's server-held capability.

        Call only after the application has authenticated the local owner.
        Every other value — strings (including browser settings tokens),
        other brokers' capabilities, or freshly constructed objects — is
        refused with ``bootstrap_untrusted``.
        """
        if capability is not self._bootstrap:
            raise PolicyDenied("bootstrap_untrusted")
        with self._lock:
            return self._mint_session_locked()

    def issue_session(self) -> str:
        """Create a broker identity after the application authenticates an owner.

        Legacy trusted in-process path. Brokers constructed with
        ``require_trusted_bootstrap=True`` refuse it (``bootstrap_required``);
        server wiring must use ``bootstrap_owner`` instead.
        """
        if self._require_trusted_bootstrap:
            raise PolicyDenied("bootstrap_required")
        with self._lock:
            return self._mint_session_locked()

    def issue_scope(self, owner: str, scope: Scope) -> str:
        """Issue an authority for one validated thread, worker or project binding."""
        with self._lock:
            now = self._clock()
            self._prune(now)
            if type(owner) is not str or owner not in self._sessions:
                raise PolicyDenied("session_unissued")
            if type(scope) is not Scope or scope.kind == "session":
                raise PolicyDenied("invalid_scope")
            authority = secrets.token_hex(32)
            self._store(self._authorities, authority, _ScopedAuthority(owner, scope))
            self._prune(now)
            return authority

    def _check_request(self, request):
        if type(request) is not ActionRequest:
            return None, "invalid_request"
        rule = REGISTRY.get(request.capability)
        if rule is None:
            return None, "unknown_capability"
        authority = self._authorities.get(request.authority_id)
        if request.authority_id in self._sessions:
            authority = _ScopedAuthority(request.authority_id, _SESSION_SCOPE)
        if authority is None:
            return None, "authority_unissued"
        if request.scope != authority.scope or request.scope.kind not in rule.scopes:
            return None, "scope_denied"
        if rule.requires_isolation and not request.isolation_verified:
            return None, "isolation_unverified"
        return authority.owner, None

    def prepare(self, request: ActionRequest) -> Decision:
        """Register the supplied preview for review by the issuing owner."""
        with self._lock:
            now = self._clock()
            self._prune(now)
            owner, reason = self._check_request(request)
            if reason:
                return Decision("deny", reason)
            preview_id = secrets.token_hex(32)
            expiry = min(self._sessions[owner], now + _APPROVAL_TTL)
            self._store(self._approvals, preview_id, _Approval(owner, request, expiry))
            return Decision("ask", "confirmation_required", preview_id=preview_id, expires_at=expiry)

    def confirm(self, owner: str, preview_id: str, request: ActionRequest) -> Grant:
        """Accept a user confirmation and issue a distinct, one-use grant."""
        with self._lock:
            self._prune(self._clock())
            if type(owner) is not str or owner not in self._sessions:
                raise PolicyDenied("session_unissued")
            preview = self._approvals.get(preview_id) if type(preview_id) is str else None
            if preview is None or preview.owner != owner or preview.confirmed:
                raise PolicyDenied("preview_unavailable")
            del self._approvals[preview_id]
            request_owner, reason = self._check_request(request)
            if reason or request_owner != owner or request != preview.request:
                raise PolicyDenied("preview_changed")
            grant_id = secrets.token_hex(32)
            self._store(self._approvals, grant_id, _Approval(owner, request, preview.expires_at, True))
            return Grant(grant_id, preview.expires_at)

    def authorize(self, request: ActionRequest, *, grant_id: str | None = None) -> Decision:
        """Recheck live authority and consume a matching grant atomically."""
        with self._lock:
            self._prune(self._clock())
            grant = self._approvals.get(grant_id) if type(grant_id) is str else None
            own_grant = (grant is not None and grant.confirmed and type(request) is ActionRequest
                         and grant.request.authority_id == request.authority_id)
            if own_grant:
                # An attempt under the issued authority uses up the grant even
                # when current facts have changed since the review.
                del self._approvals[grant_id]
            owner, reason = self._check_request(request)
            if reason:
                return Decision("deny", reason)
            if grant_id is None:
                return Decision("ask", "confirmation_required")
            if grant is None or grant.owner != owner or not grant.confirmed:
                return Decision("deny", "grant_unavailable")
            if not own_grant:
                return Decision("deny", "grant_scope_changed")
            if grant.request != request:
                return Decision("deny", "grant_changed")
            return Decision("allow", "confirmed", grant_id=grant_id, expires_at=grant.expires_at)

    def recheck_dispatch(self, requests) -> Decision:
        """Check live, related authorities immediately before a previously admitted effect.

        This is a liveness check only. It cannot issue or consume a grant and
        must never replace authorize() at an effect boundary.
        """
        with self._lock:
            self._prune(self._clock())
            owner = None
            thread = None
            for request in requests:
                current_owner, reason = self._check_request(request)
                if reason:
                    return Decision("deny", reason)
                if owner is not None and current_owner != owner:
                    return Decision("deny", "grant_scope_changed")
                if request.scope.thread_id is not None:
                    if thread is not None and request.scope.thread_id != thread:
                        return Decision("deny", "grant_scope_changed")
                    thread = request.scope.thread_id
                owner = current_owner
            if owner is None:
                return Decision("deny", "invalid_request")
            return Decision("allow", "confirmed")

    def revoke_approval(self, owner: str, approval_id: str) -> bool:
        """Revoke a pending preview or unused grant belonging to the owner."""
        with self._lock:
            self._prune(self._clock())
            approval = self._approvals.get(approval_id) if type(approval_id) is str else None
            if type(owner) is not str or approval is None or approval.owner != owner:
                return False
            del self._approvals[approval_id]
            return True

    def revoke_scope(self, owner: str, authority_id: str) -> bool:
        with self._lock:
            now = self._clock()
            self._prune(now)
            authority = self._authorities.get(authority_id) if type(authority_id) is str else None
            if type(owner) is not str or authority is None or authority.owner != owner:
                return False
            del self._authorities[authority_id]
            self._prune(now)
            return True

    def revoke_session(self, owner: str) -> bool:
        with self._lock:
            now = self._clock()
            self._prune(now)
            if type(owner) is not str or owner not in self._sessions:
                return False
            del self._sessions[owner]
            self._prune(now)
            return True
