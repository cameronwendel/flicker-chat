import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from flicker_chat.audit import ArchiveAssociation, AuditError, AuditLog
from flicker_chat.effect_admission import UncertainEffect, dispatch
from flicker_chat.egress import EgressDenied, EgressPolicy, EgressRequest
from flicker_chat.policy import PolicyBroker, PolicyDenied, Scope, secret_scope_admission


class EffectAdmissionTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(temp) / "audit.sqlite3"
        path.touch(mode=0o600)
        self.audit = AuditLog(path)
        self.audit.bootstrap()
        self.association = ArchiveAssociation("a" * 32, 1, 1, "b" * 64)
        self.audit.bind_archive(self.association)
        self.broker = PolicyBroker(require_trusted_bootstrap=True)
        self.owner = self.broker.bootstrap_owner(self.broker.owner_bootstrap)
        self.policy = EgressPolicy(allowed_https=["provider.example"])
        self.request = EgressRequest.from_payload(
            destination="provider.example", purpose="chat", authority_id=self.owner,
            scope=Scope("session"), revision="settings-1", method="POST",
            route="/v1/models/test:generate", credential_revision="credential-1",
            payload=b"synthetic body")

    def grants(self, request=None, **kwargs):
        actions = self.policy.actions(request or self.request, **kwargs)
        grants = {}
        for cap, action in actions.items():
            preview = self.broker.prepare(action)
            grants[cap] = self.broker.confirm(self.owner, preview.preview_id, action).grant_id
        return grants

    def run_effect(self, grants, request=None, **kwargs):
        request = request or self.request
        return dispatch(self.broker, self.policy, request, grant_id=grants["net_egress"],
                        additional_grants={k: v for k, v in grants.items() if k != "net_egress"},
                        audit=self.audit, association=self.association,
                        current_request=kwargs.pop("current_request", lambda: request),
                        effect=kwargs.pop("effect", lambda: "sent"), **kwargs)

    def capture(self):
        events = []
        original = AuditLog.record

        def record(log, event, **kwargs):
            events.append(event)
            return original(log, event, **kwargs)

        self.enterContext(patch.object(AuditLog, "record", record))
        return events

    def test_success_independent_grants_and_unique_paired_events(self):
        events = self.capture()
        grants = self.grants()
        self.assertEqual(set(grants), {"net_egress", "data.disclose", "secret.use", "spend"})
        self.assertEqual(self.run_effect(grants), "sent")
        self.assertEqual(len(events), 8)
        ids = {cap: {e.action_id for e in events if e.capability == cap} for cap in grants}
        self.assertTrue(all(len(values) == 1 for values in ids.values()))
        self.assertEqual(len(set.union(*ids.values())), 4)
        for cap in grants:
            self.assertEqual([e.stage for e in events if e.capability == cap], ["admission", "outcome"])
        with self.assertRaises(EgressDenied):
            self.run_effect(grants)

    def test_transport_identity_changes_never_execute(self):
        for change in ({"method": "GET"}, {"route": "/v1/other"},
                       {"credential_revision": "credential-2"}, {"revision": "settings-2"},
                       {"payload_sha256": "c" * 64}):
            with self.subTest(change=change):
                grants = self.grants()
                effect = unittest.mock.Mock()
                with self.assertRaises(EgressDenied):
                    self.run_effect(grants, replace(self.request, **change), effect=effect)
                effect.assert_not_called()

    def test_missing_grant_and_audit_failure_never_execute(self):
        effect = unittest.mock.Mock()
        grants = self.grants()
        del grants["spend"]
        with self.assertRaises(EgressDenied):
            self.run_effect(grants, effect=effect)
        with patch.object(AuditLog, "record", side_effect=AuditError("fixture")):
            with self.assertRaises(AuditError):
                self.run_effect(self.grants(), effect=effect)
        effect.assert_not_called()

    def test_revocation_during_audit_and_changed_request_are_terminal(self):
        events = self.capture()
        grants = self.grants()
        calls = iter((self.request, replace(self.request, revision="changed")))
        effect = unittest.mock.Mock()
        with self.assertRaisesRegex(EgressDenied, "changed"):
            self.run_effect(grants, current_request=lambda: next(calls), effect=effect)
        effect.assert_not_called()
        self.assertEqual([e.disposition for e in events], ["allow"] * 4 + ["failed"] * 4)

        grants = self.grants()
        calls = iter((self.request, self.request))

        def revoke_on_recheck():
            request = next(calls)
            if not hasattr(revoke_on_recheck, "seen"):
                revoke_on_recheck.seen = True
            else:
                self.broker.revoke_session(self.owner)
            return request

        with self.assertRaises(EgressDenied):
            self.run_effect(grants, current_request=revoke_on_recheck, effect=effect)
        effect.assert_not_called()

    def test_transport_failure_and_outcome_failure_are_ambiguous(self):
        events = self.capture()
        def fail():
            raise TimeoutError("fixture")
        with self.assertRaises(TimeoutError):
            self.run_effect(self.grants(), effect=fail)
        self.assertEqual([e.disposition for e in events], ["allow"] * 4 + ["uncertain"] * 4)

        def fail_outcome(log, event, **kwargs):
            if event.stage == "outcome":
                raise AuditError("fixture")

        with patch.object(AuditLog, "record", fail_outcome):
            with self.assertRaises(UncertainEffect):
                self.run_effect(self.grants())

    def test_worker_secret_denial_and_spoofed_execution_scope(self):
        scope = Scope("worker", "thread", worker_id="worker")
        authority = self.broker.issue_scope(self.owner, scope)
        request = replace(self.request, authority_id=authority, scope=scope)
        action = self.policy.action(request)
        secret = replace(action, capability="secret.use")
        self.assertEqual(self.broker.prepare(secret).reason, "scope_denied")
        with self.assertRaises(PolicyDenied):
            secret_scope_admission(self.broker, secret, execution_scope=scope)
        privileged = self.policy.actions(request, privileged_authority_id=self.owner,
                                         privileged_scope=Scope("session"))["secret.use"]
        with self.assertRaises(PolicyDenied):
            secret_scope_admission(self.broker, privileged, execution_scope=scope)
        grants = self.grants(request, privileged_authority_id=self.owner, privileged_scope=Scope("session"))
        self.assertEqual(self.run_effect(grants, request, privileged_authority_id=self.owner,
                                         privileged_scope=Scope("session")), "sent")

    def test_cross_owner_privileged_grants_cannot_combine(self):
        other = self.broker.bootstrap_owner(self.broker.owner_bootstrap)
        kwargs = {"privileged_authority_id": other, "privileged_scope": Scope("session")}
        actions = self.policy.actions(self.request, **kwargs)
        grants = {}
        for cap, action in actions.items():
            owner = other if cap in {"secret.use", "spend"} else self.owner
            preview = self.broker.prepare(action)
            grants[cap] = self.broker.confirm(owner, preview.preview_id, action).grant_id
        effect = unittest.mock.Mock()
        with self.assertRaises(EgressDenied):
            self.run_effect(grants, effect=effect, **kwargs)
        effect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
