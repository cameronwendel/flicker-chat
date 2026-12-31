"""Trusted, synchronous admission boundary for one exact outbound effect.

The caller constructs the request from the bytes it will actually send and
supplies a fresh request factory that reads current trusted revisions. No
automatic retry is safe after an ambiguous transport failure.
"""

import hashlib
import time
import uuid

from .audit import ArchiveAssociation, AuditError, AuditEvent, AuditLog
from .egress import EgressDenied, EgressPolicy
from .policy import PolicyBroker, PolicyDenied, secret_scope_admission


class UncertainEffect(RuntimeError):
    """An effect ran but its outcome could not be durably recorded."""


def dispatch(broker, policy, request, *, grant_id, audit, association, effect,
             current_request, additional_grants=None, privileged_authority_id=None,
             privileged_scope=None):
    """Consume independent grants, audit admission, then invoke effect once.

    Privileged authority is supplied by the trusted host for credential and
    spend operations on behalf of a worker. It is never given to the worker.
    The effect must send precisely the bytes and route represented by request.
    """
    if (type(broker) is not PolicyBroker or type(policy) is not EgressPolicy
            or type(audit) is not AuditLog or type(association) is not ArchiveAssociation
            or not callable(effect) or not callable(current_request)):
        raise EgressDenied("invalid_context", "A verified dispatch context is required.")
    extra = {} if additional_grants is None else dict(additional_grants)
    actions = {}
    action_ids = {}

    def record(capability, stage, disposition, reason):
        action = actions.get(capability)
        target_hash = (hashlib.sha256(action.target.encode()).hexdigest() if action else None)
        action_id = action_ids.setdefault(capability, uuid.uuid4().hex)
        event = AuditEvent(int(time.time() * 1000), action_id, capability, stage,
                           disposition, reason, target_hash=target_hash,
                           arg_hash=action.action_digest if action else None)
        audit.record(event, expected_association=association)

    try:
        actions = policy.actions(request, privileged_authority_id=privileged_authority_id,
                                 privileged_scope=privileged_scope)
        if set(extra) != set(actions) - {"net_egress"}:
            raise EgressDenied("grant_unavailable", "Independent effect approvals are required.")
        if "secret.use" in actions:
            try:
                secret_scope_admission(broker, actions["secret.use"],
                                       execution_scope=privileged_scope or request.scope)
            except PolicyDenied as exc:
                raise EgressDenied(str(exc), "Credential use is blocked for this execution scope.") from None
        for capability, action in actions.items():
            decision = broker.authorize(action, grant_id=(grant_id if capability == "net_egress"
                                                         else extra[capability]))
            if decision.effect != "allow":
                raise EgressDenied(decision.reason, "An outbound effect lacks a matching approval.")
        if current_request() != request:
            raise EgressDenied("dispatch_changed", "Outbound settings changed before dispatch.")
    except EgressDenied as exc:
        # The reason is a fixed policy code, never the exception message.
        record("net_egress", "admission", "deny", exc.reason)
        raise

    admitted = []
    try:
        for capability in actions:
            record(capability, "admission", "allow", "confirmed")
            admitted.append(capability)
    except AuditError:
        # No effect has started. Preserve the original failure if the audit
        # store cannot record a terminal state either.
        for capability in admitted:
            try:
                record(capability, "outcome", "failed", "failed")
            except AuditError:
                break
        raise
    # Audit I/O may have taken time. Check live configuration and revocation
    # again after it, before handing control to the transport.
    try:
        if current_request() != request:
            raise EgressDenied("dispatch_changed", "Outbound settings changed before dispatch.")
        live = broker.recheck_dispatch(actions.values())
        if live.effect != "allow":
            raise EgressDenied(live.reason, "Outbound authority was revoked before dispatch.")
    except BaseException:
        for capability in admitted:
            record(capability, "outcome", "failed", "failed")
        raise
    try:
        result = effect()
    except BaseException:
        # The transport may have sent bytes before failing. Preserve ambiguity.
        try:
            for capability in actions:
                record(capability, "outcome", "uncertain", "uncertain")
        except AuditError as exc:
            raise UncertainEffect("The outbound effect and audit outcome require reconciliation.") from exc
        raise
    try:
        for capability in actions:
            record(capability, "outcome", "succeeded", "succeeded")
    except AuditError as exc:
        raise UncertainEffect("The outbound effect completed but its outcome requires reconciliation.") from exc
    return result
