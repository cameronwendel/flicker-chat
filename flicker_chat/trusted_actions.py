"""One-use terminal approval and durable audit for trusted local effects."""
import hashlib
import json
import os
import secrets
import select
import time

from . import audit, policy


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def confirm(capability, detail):
    """Never take a yes from the project, a model, an environment variable or stdin."""
    challenge = secrets.token_hex(4)
    warning = ("Local trusted code can access your account's files and network. "
               "Sampled memory monitoring is not a sandbox.\n" if capability == "trusted.exec"
               else "This action modifies your actual checkout.\n")
    message = (warning + "Review this local action (untrusted text escaped)\n"
               + ascii(json.dumps(detail, ensure_ascii=True)) + "\n"
               + f"Type {challenge} to allow {capability} once. Enter denies. ")
    try:
        with open("/dev/tty", "r+b", buffering=0) as terminal:
            if not os.isatty(terminal.fileno()):
                return False
            raw = message.encode()
            if terminal.write(raw) != len(raw):
                return False
            ready, _, _ = select.select([terminal], [], [], 60)
            return bool(ready) and terminal.read(128).strip() == challenge.encode()
    except OSError:
        return False


class Actions:
    def __init__(self, pair, project_id, check):
        self.log, self.association = pair
        self.project = project_id
        self.check = check
        self.pending = None
        self.broker = policy.PolicyBroker(require_trusted_bootstrap=True)

    def _record(self, identity, stage, disposition, reason):
        action_id, capability, fingerprint = identity
        event = audit.AuditEvent(time.time_ns() // 1000000, action_id, capability,
                                 stage, disposition, reason, project_id=self.project,
                                 arg_hash=fingerprint)
        self.log.record(event, expected_association=self.association)

    def approve(self, capability, detail):
        if self.pending or capability not in {"trusted.exec", "fs.write"}:
            raise RuntimeError("Unexpected action.")
        self.check()
        identity = (secrets.token_hex(16), capability, digest(detail))
        principal = self.broker.bootstrap_owner(self.broker.owner_bootstrap)
        try:
            scope = policy.Scope("project", thread_id=identity[0], project_id=self.project)
            issued = self.broker.issue_scope(principal, scope)
            action = policy.ActionRequest(issued, scope, capability, self.project, identity[2],
                                          "One reviewed local action", identity[2])
            preview = self.broker.prepare(action)
            if preview.effect != "ask" or not confirm(capability, detail):
                self._record(identity, "admission", "deny", "scope_denied")
                return False
            self.check()
            if digest(detail) != identity[2]:
                raise RuntimeError("Approval changed.")
            grant = self.broker.confirm(principal, preview.preview_id, action)
            if self.broker.authorize(action, grant_id=grant.grant_id).effect != "allow":
                raise RuntimeError("Expired approval.")
            self._record(identity, "admission", "allow", "confirmed")
            self.pending = identity
            self.check()
            return True
        finally:
            self.broker.revoke_session(principal)

    def finish(self, status):
        if self.pending:
            if status not in ("failed", "succeeded", "uncertain"):
                raise ValueError("Invalid outcome.")
            identity, self.pending = self.pending, None
            self._record(identity, "outcome", status, status)
