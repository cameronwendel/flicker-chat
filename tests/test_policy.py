import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

from flicker_chat.capabilities import REGISTRY
from flicker_chat.policy import ActionRequest, PolicyBroker, PolicyDenied, Scope


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def action(authority, scope, capability="net_egress"):
    return ActionRequest(authority, scope, capability, "fixture-destination", "0" * 64,
                         "Approve the synthetic action.", "revision-1")


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.clock.now = 0.0
        self.broker = PolicyBroker(clock=self.clock)
        self.owner = self.broker.issue_session()
        self.session = Scope("session")
        self.conversation = Scope("conversation", "fixture-thread")
        self.worker = Scope("worker", "fixture-thread", worker_id="fixture-worker")
        self.project = Scope("project", "fixture-thread", "fixture-project")

    def request(self, capability="net_egress", scope=None):
        scope = self.session if scope is None else scope
        authority = self.owner if scope.kind == "session" else self.broker.issue_scope(self.owner, scope)
        return action(authority, scope, capability)

    def approve(self, request):
        preview = self.broker.prepare(request)
        self.assertEqual(preview.effect, "ask")
        grant = self.broker.confirm(self.owner, preview.preview_id, request)
        self.assertNotEqual(grant.grant_id, preview.preview_id)
        self.assertEqual(grant.expires_at, preview.expires_at)
        return grant

    def test_registry_is_closed_and_every_capability_passes_the_broker(self):
        expected = {"fs.read", "fs.write", "trusted.exec", "exec", "net_egress", "data.disclose", "secret.use",
                    "spend", "memory.promote", "mcp.call"}
        self.assertEqual(REGISTRY.keys(), expected)
        with self.assertRaises(TypeError):
            REGISTRY["new.effect"] = REGISTRY["fs.read"]
        self.assertEqual(self.broker.authorize(self.request("new.effect")).reason, "unknown_capability")

        for capability in expected:
            with self.subTest(capability=capability):
                request = self.request(capability, self.project)
                if capability == "exec":
                    self.assertEqual(self.broker.prepare(request).reason, "isolation_unverified")
                    request = replace(request, isolation_verified=True)
                self.assertEqual(self.broker.authorize(request).effect, "ask")
                grant = self.approve(request)
                admitted = self.broker.authorize(request, grant_id=grant.grant_id)
                self.assertEqual((admitted.effect, admitted.grant_id), ("allow", grant.grant_id))

    def test_scopes_are_distinct_even_without_project_binding(self):
        for scope in (self.session, self.conversation, self.worker):
            with self.subTest(scope=scope):
                request = self.request(scope=scope)
                grant = self.approve(request)
                self.assertEqual(self.broker.authorize(replace(request, capability="fs.read")).reason,
                                 "scope_denied")
                for other in (self.session, self.conversation, self.worker, self.project):
                    if other != scope:
                        self.assertEqual(self.broker.authorize(replace(request, scope=other)).reason,
                                         "scope_denied")
                self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).effect, "allow")

        for args in (("conversation", None, None, None), ("session", "thread", None, None),
                     ("worker", None, None, "id"), ("worker", "thread", "project", "id"),
                     ("project", "thread", None, None), ("project", "", "project", None)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Scope(*args)

    def test_scope_and_owner_cannot_use_another_grant(self):
        request = self.request("fs.write", self.project)
        grant = self.approve(request)
        other_project = self.request("fs.write", replace(self.project, project_id="other-project"))
        for changed in (other_project, self.request("fs.write", self.project),
                        action(self.broker.issue_scope(self.broker.issue_session(), self.project),
                               self.project, "fs.write")):
            with self.subTest(changed=changed):
                self.assertEqual(self.broker.authorize(changed, grant_id=grant.grant_id).effect, "deny")
        self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).effect, "allow")

    def test_disclosure_secret_and_spend_each_require_their_own_confirmation(self):
        request = self.request(scope=self.conversation)
        for other in ("data.disclose", "secret.use", "spend"):
            with self.subTest(other=other):
                additional = replace(request, capability=other)
                egress_grant = self.approve(request)
                self.assertEqual(self.broker.authorize(additional, grant_id=egress_grant.grant_id).effect, "deny")
                self.assertEqual(self.broker.authorize(additional).effect, "ask")
                separately_confirmed = self.approve(additional)
                self.assertEqual(self.broker.authorize(additional, grant_id=separately_confirmed.grant_id).effect,
                                 "allow")

    def test_session_must_be_issued_and_worker_cannot_confirm_for_owner(self):
        worker = self.request(scope=self.worker)
        preview = self.broker.prepare(worker)
        other_session = self.broker.issue_session()
        for credential in ("a" * 32, "b" * 64, worker.authority_id, other_session):
            with self.subTest(credential=credential), self.assertRaises(PolicyDenied):
                self.broker.confirm(credential, preview.preview_id, worker)
        self.assertEqual(self.broker.prepare(replace(worker, authority_id="a" * 32)).reason,
                         "authority_unissued")
        with self.assertRaisesRegex(PolicyDenied, "session_unissued"):
            self.broker.issue_scope(worker.authority_id, self.conversation)
        grant = self.broker.confirm(self.owner, preview.preview_id, worker)
        self.assertEqual(self.broker.authorize(worker, grant_id=grant.grant_id).effect, "allow")

    def test_preview_checks_current_request_and_cannot_be_used_as_a_grant(self):
        request = self.request()
        for changed in (replace(request, action_digest="1" * 64), replace(request, target="different"),
                        replace(request, preview="Different visible preview."), replace(request, revision="2"),
                        replace(request, capability="data.disclose"),
                        self.request(scope=self.conversation)):
            with self.subTest(changed=changed):
                preview = self.broker.prepare(request)
                self.assertEqual(self.broker.authorize(request, grant_id=preview.preview_id).effect, "deny")
                with self.assertRaisesRegex(PolicyDenied, "preview_changed"):
                    self.broker.confirm(self.owner, preview.preview_id, changed)
                with self.assertRaisesRegex(PolicyDenied, "preview_unavailable"):
                    self.broker.confirm(self.owner, preview.preview_id, request)

    def test_use_rechecks_request_revision_and_rejects_confirm_replay(self):
        request = self.request()
        preview = self.broker.prepare(request)
        grant = self.broker.confirm(self.owner, preview.preview_id, request)
        with self.assertRaisesRegex(PolicyDenied, "preview_unavailable"):
            self.broker.confirm(self.owner, preview.preview_id, request)
        self.assertEqual(self.broker.authorize(replace(request, revision="new"), grant_id=grant.grant_id).reason,
                         "grant_changed")
        self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).reason, "grant_unavailable")

    def test_same_authority_failed_recheck_invalidates_grant(self):
        request = replace(self.request("exec", self.project), isolation_verified=True)
        for changed, reason in (
            (replace(request, isolation_verified=False), "isolation_unverified"),
            (replace(request, scope=replace(self.project, project_id="different")), "scope_denied"),
            (replace(request, capability="unknown.action"), "unknown_capability"),
        ):
            with self.subTest(reason=reason):
                grant = self.approve(request)
                self.assertEqual(self.broker.authorize(changed, grant_id=grant.grant_id).reason, reason)
                self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).reason, "grant_unavailable")

    def test_concurrent_grant_use_allows_exactly_one_caller(self):
        request = self.request()
        grant = self.approve(request)
        start = Barrier(2, timeout=5)

        def admit():
            start.wait()
            return self.broker.authorize(request, grant_id=grant.grant_id).effect

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(admit) for _ in range(2)]
            self.assertCountEqual([future.result(timeout=5) for future in futures], ["allow", "deny"])

    def test_revocation_before_confirm_and_use_and_owner_isolation(self):
        request = self.request(scope=self.conversation)
        other = self.broker.issue_session()
        preview = self.broker.prepare(request)
        self.assertFalse(self.broker.revoke_approval(other, preview.preview_id))
        self.assertTrue(self.broker.revoke_approval(self.owner, preview.preview_id))
        with self.assertRaisesRegex(PolicyDenied, "preview_unavailable"):
            self.broker.confirm(self.owner, preview.preview_id, request)

        grant = self.approve(request)
        self.assertTrue(self.broker.revoke_approval(self.owner, grant.grant_id))
        self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).reason, "grant_unavailable")
        grant = self.approve(request)
        self.assertFalse(self.broker.revoke_scope(other, request.authority_id))
        self.assertTrue(self.broker.revoke_scope(self.owner, request.authority_id))
        self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).reason, "authority_unissued")

    def test_expiry_restart_and_session_revocation_invalidate_authorization(self):
        request = self.request(scope=self.worker)
        pending = self.broker.prepare(request)
        grant = self.approve(request)
        cleared = PolicyBroker(clock=self.clock)
        self.assertEqual(cleared.authorize(request, grant_id=grant.grant_id).reason, "authority_unissued")
        with self.assertRaisesRegex(PolicyDenied, "session_unissued"):
            cleared.confirm(self.owner, pending.preview_id, request)
        self.clock.now = pending.expires_at
        with self.assertRaisesRegex(PolicyDenied, "preview_unavailable"):
            self.broker.confirm(self.owner, pending.preview_id, request)
        self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).reason, "grant_unavailable")

        self.clock.now = 1_790
        bounded = self.approve(request)
        self.assertEqual(bounded.expires_at, 1_800)
        self.clock.now = bounded.expires_at
        self.assertEqual(self.broker.authorize(request, grant_id=bounded.grant_id).reason, "authority_unissued")

        self.owner = self.broker.issue_session()
        fresh = self.request()
        grant = self.approve(fresh)
        self.assertTrue(self.broker.revoke_session(self.owner))
        self.assertEqual(self.broker.authorize(fresh, grant_id=grant.grant_id).reason, "authority_unissued")

    def test_capacity_eviction_invalidates_owned_previews_and_grants(self):
        self.broker = PolicyBroker(clock=self.clock, capacity=1)
        self.owner = self.broker.issue_session()
        action_one = self.request(scope=self.worker)
        grant = self.approve(action_one)
        new_scope = self.request(scope=self.conversation)
        self.assertEqual(self.broker.authorize(action_one, grant_id=grant.grant_id).reason, "authority_unissued")
        preview = self.broker.prepare(new_scope)
        self.broker.prepare(new_scope)
        with self.assertRaisesRegex(PolicyDenied, "preview_unavailable"):
            self.broker.confirm(self.owner, preview.preview_id, new_scope)
        grant = self.approve(new_scope)
        self.broker.issue_session()
        self.assertEqual(self.broker.authorize(new_scope, grant_id=grant.grant_id).reason, "authority_unissued")

    def test_request_bounds_and_diagnostic_repr(self):
        request = self.request()
        fixture = "synthetic-private-data"
        request = replace(request, preview=fixture, target=fixture)
        self.assertNotIn(fixture, repr(request))
        for fields in ({"target": "☃" * 1_000}, {"preview": "x" * 9_000}, {"revision": "\ud800"},
                       {"authority_id": None}, {"action_digest": "abc"}, {"isolation_verified": 1}):
            with self.subTest(fields={"names": tuple(fields)}), self.assertRaises(ValueError):
                replace(request, **fields)

    # --- Assignment 9: server-issued authority / forged client rejection ---

    def test_browser_settings_token_is_not_an_owner_or_authority(self):
        # Browser settings sessions (flicker_chat/settings.py) use 32-hex
        # client-held tokens to select a connection. They are not proof of
        # user authorization and must never bootstrap or confirm authority.
        settings_token = "d" * 32
        with self.assertRaisesRegex(PolicyDenied, "session_unissued"):
            self.broker.issue_scope(settings_token, self.conversation)
        forged = action(settings_token, self.session)
        self.assertEqual(self.broker.prepare(forged).reason, "authority_unissued")
        self.assertEqual(self.broker.authorize(forged).reason, "authority_unissued")
        request = self.request()
        preview = self.broker.prepare(request)
        with self.assertRaisesRegex(PolicyDenied, "session_unissued"):
            self.broker.confirm(settings_token, preview.preview_id, request)
        self.assertFalse(self.broker.revoke_session(settings_token))
        self.assertFalse(self.broker.revoke_scope(settings_token, request.authority_id))
        # The real owner is unaffected by the forged attempts.
        grant = self.broker.confirm(self.owner, preview.preview_id, request)
        self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).effect, "allow")

    def test_forged_owner_and_scope_escalation_are_rejected(self):
        # A scoped authority cannot be widened by a client-supplied scope.
        request = self.request(scope=self.conversation)
        for escalated in (replace(request, scope=self.project),
                          replace(request, scope=Scope("conversation", "other-thread")),
                          replace(request, scope=self.session)):
            with self.subTest(scope=escalated.scope.kind):
                self.assertEqual(self.broker.prepare(escalated).reason, "scope_denied")
        # A session identity cannot be presented as a scoped authority.
        session_request = self.request()
        self.assertEqual(
            self.broker.prepare(replace(session_request, scope=self.conversation)).reason,
            "scope_denied")
        # Forged authority strings of every shape are unissued, never owners.
        for forged_id in ("0" * 64, "f" * 128, "owner", "", "x" * 129):
            with self.subTest(forged="len:%d" % len(forged_id)):
                try:
                    req = action(forged_id, self.session)
                except ValueError:
                    continue  # structurally invalid IDs are rejected at construction
                self.assertEqual(self.broker.prepare(req).reason, "authority_unissued")

    def test_worker_scope_cannot_spend(self):
        request = self.request("spend", self.worker)
        self.assertEqual(self.broker.prepare(request).reason, "scope_denied")
        self.assertEqual(self.broker.authorize(request).reason, "scope_denied")

    def test_grant_id_cannot_be_used_as_a_preview(self):
        request = self.request()
        grant = self.approve(request)
        with self.assertRaisesRegex(PolicyDenied, "preview_unavailable"):
            self.broker.confirm(self.owner, grant.grant_id, request)
        # The failed confirm does not destroy the still-unused grant.
        self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).effect, "allow")

    def test_cross_broker_replay_is_denied(self):
        request = self.request()
        grant = self.approve(request)
        other_broker = PolicyBroker(clock=self.clock)
        other_owner = other_broker.issue_session()
        self.assertEqual(other_broker.authorize(request, grant_id=grant.grant_id).reason,
                         "authority_unissued")
        # Even under a live second broker, this broker's grant does not transfer.
        foreign = action(other_owner, self.session)
        self.assertEqual(self.broker.authorize(foreign, grant_id=grant.grant_id).effect, "deny")
        self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).effect, "allow")

    def test_revocation_rejects_wrong_token_kind(self):
        request = self.request(scope=self.conversation)
        self.assertFalse(self.broker.revoke_session(request.authority_id))
        self.assertFalse(self.broker.revoke_scope(self.owner, self.owner))
        grant = self.approve(request)
        self.assertEqual(self.broker.authorize(request, grant_id=grant.grant_id).effect, "allow")

    def test_trusted_bootstrap_requires_the_server_held_capability(self):
        broker = PolicyBroker(clock=self.clock, require_trusted_bootstrap=True)
        with self.assertRaisesRegex(PolicyDenied, "bootstrap_required"):
            broker.issue_session()
        for forged in ("0" * 64, "0123456789abcdef" * 2, None, 123, object()):
            with self.subTest(forged=type(forged).__name__):
                with self.assertRaisesRegex(PolicyDenied, "bootstrap_untrusted"):
                    broker.bootstrap_owner(forged)
        other = PolicyBroker(clock=self.clock, require_trusted_bootstrap=True)
        with self.assertRaisesRegex(PolicyDenied, "bootstrap_untrusted"):
            broker.bootstrap_owner(other.owner_bootstrap)
        self.assertNotIsInstance(broker.owner_bootstrap, str)
        owner = broker.bootstrap_owner(broker.owner_bootstrap)
        request = action(owner, self.session)
        preview = broker.prepare(request)
        self.assertEqual(preview.effect, "ask")
        grant = broker.confirm(owner, preview.preview_id, request)
        self.assertEqual(broker.authorize(request, grant_id=grant.grant_id).effect, "allow")

    def test_bootstrap_owner_works_without_the_requirement_flag(self):
        owner = self.broker.bootstrap_owner(self.broker.owner_bootstrap)
        request = action(owner, self.session)
        self.assertEqual(self.broker.authorize(request).effect, "ask")
