"""Trusted local terminal confirmations for the opt-in, audit-bound server."""
import os
import secrets
import select
import threading
import time
from dataclasses import replace

from . import audit, egress, policy, redact


def terminal_confirm(action, request, *, preview=None):
    """Never accept a request field, a pipe or a stale yes as owner presence."""
    challenge = secrets.token_hex(3)
    message = (f"\nFlicker • {request.purpose} • {request.method} {request.destination}{request.route}\n"
               f"Scope {request.scope.kind} • {request.scope.thread_id or 'session'} • "
               f"{request.payload_size} bytes • SHA256 {request.payload_sha256}\n"
               f"{action.preview} Type {challenge} to approve once, or Enter to deny. ")
    try:
        with open("/dev/tty", "r+b", buffering=0) as tty:
            if not os.isatty(tty.fileno()):
                return False
            if preview is not None:
                tty.write(b"Type view to show the private request in this terminal, or Enter to deny. ")
                ready, _, _ = select.select([tty], [], [], 30)
                if not ready or tty.read(128).strip() != b"view":
                    return False
                tty.write(b"Untrusted request data (escaped)\n" + preview + b"\nEnd of request\n")
            tty.write(message.encode())
            ready, _, _ = select.select([tty], [], [], 30)
            return bool(ready) and tty.read(128).strip() == challenge.encode()
    except OSError:
        return False


class Owner:
    """One independent authority per reviewed dispatch, revoked on every exit."""

    def __init__(self, transport, audit_pair, *, verify, confirm=terminal_confirm):
        self.transport = transport
        self.audit, self.association = audit_pair
        self.broker = policy.PolicyBroker(require_trusted_bootstrap=True)
        self.confirm = confirm
        self.verify = verify
        self._terminal = threading.Lock()

    def for_call(self, path, thread, revision):
        # Only server-assigned handler paths select a purpose. Verify thread IDs
        # before displaying them to the owner or recording them in the audit.
        def dispatch(target, purpose, method, route, body, api_key, vector_thread, send):
            if path == "worker":
                if not vector_thread or purpose != "embeddings":
                    raise egress.EgressDenied("scope_denied", "Missing vector job scope.")
                scope = policy.Scope("worker", thread_id=vector_thread, worker_id="vector")
                purpose = "vector_worker"
            elif path == "/api/calibrate-embedding":
                scope = policy.Scope("session")
                purpose = "calibration"
            elif thread and purpose in ("embeddings", "chat"):
                scope = policy.Scope("conversation", thread_id=thread)
            else:
                scope = policy.Scope("session")
            if scope.thread_id and (len(scope.thread_id) != 32 or
                                    set(scope.thread_id) - set("0123456789abcdef")):
                raise egress.EgressDenied("scope_denied", "Invalid thread identity.")
            return self._dispatch(target, purpose, scope, revision, method, route, body, api_key, send)
        return dispatch

    def _dispatch(self, target, purpose, scope, revision, method, route, body, api_key, send):
        from . import effect_admission

        destination = self.transport.check_endpoint(target, purpose)
        if not destination.loopback:
            raise egress.EgressDenied("host_denied", "Agent mode requires a trusted local model.")
        initial = revision()
        # A random per-use revision avoids persisting a hash of a credential.
        credential = secrets.token_hex(16) if api_key else "none"
        # Ask on the controlling terminal before minting any authority. Build the
        # same effect with a placeholder ID for the unprivileged preview.
        request = egress.EgressRequest.from_payload(
            destination=destination.target, purpose=purpose, scope=scope, payload=body,
            authority_id="preview", revision=initial, method=method, route=route,
            credential_revision=credential)
        actions = self.transport.actions(request)
        def live_request():
            self.verify()
            return replace(request, revision=revision())

        with self._terminal:
            self.verify()
            self.audit.assert_association(self.association)
            for action in actions.values():
                inspect = action.capability == "data.disclose"
                if inspect and (len(body) > 65536 or redact.scrub(body.decode(), (api_key,)) != body.decode()):
                    allowed = False
                elif inspect and self.confirm is terminal_confirm:
                    allowed = self.confirm(action, request, preview=ascii(body.decode()).encode("ascii"))
                else:
                    allowed = self.confirm(action, request)
                if not allowed:
                    event = audit.AuditEvent(time.time_ns() // 1000000, secrets.token_hex(16),
                                             action.capability, "admission", "deny", "scope_denied",
                                             thread_id=scope.thread_id, arg_hash=action.action_digest)
                    self.audit.record(event, expected_association=self.association)
                    raise egress.EgressDenied("scope_denied", "Request declined or unavailable for safe review.")
            owner = self.broker.bootstrap_owner(self.broker.owner_bootstrap)
        try:
            authority = owner if scope.kind == "session" else self.broker.issue_scope(owner, scope)
            request = replace(request, authority_id=authority)
            grants = {}
            for name, action in self.transport.actions(request).items():
                if name == "secret.use":
                    policy.secret_scope_admission(self.broker, action, execution_scope=scope)
                preview = self.broker.prepare(action)
                if preview.effect != "ask":
                    raise egress.EgressDenied(preview.reason, "Permission unavailable.")
                grants[name] = self.broker.confirm(owner, preview.preview_id, action).grant_id
            return effect_admission.dispatch(
                self.broker, self.transport, request, grant_id=grants.pop("net_egress"),
                additional_grants=grants, audit=self.audit, association=self.association,
                current_request=live_request, effect=send)
        finally:
            self.broker.revoke_session(owner)
