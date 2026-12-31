import hashlib
import unittest
from dataclasses import replace
from unittest.mock import patch

from flicker_chat import egress, policy, secrets


def digest(body):
    return hashlib.sha256(body).hexdigest()


class EgressTests(unittest.TestCase):
    def setUp(self):
        self.broker = policy.PolicyBroker()
        self.owner = self.broker.issue_session()
        self.session = policy.Scope("session")
        self.gate = egress.EgressPolicy(allowed_https=["https://provider.example", "alt.example"])

    def request(self, destination="loopback:1234", purpose="chat", body=b"", **updates):
        return replace(egress.EgressRequest(destination, purpose, len(body), self.owner,
                                             self.session, "settings-1", digest(body)), **updates)

    def grant(self, request, gate=None):
        action = (gate or self.gate).action(request)
        preview = self.broker.prepare(action)
        return self.broker.confirm(self.owner, preview.preview_id, action).grant_id

    def test_loopback_aliases_use_literal_ips_without_network_io(self):
        offline = egress.EgressPolicy(offline_only=True)
        for value in ("loopback:1234", "HTTP://LOCALHOST:1234/", "http://127.0.0.1:1234"):
            with self.subTest(value=value), patch("socket.socket", side_effect=AssertionError("network used")):
                request = self.request(value, "discovery", payload_sha256=None)
                admitted = offline.authorize(self.broker, request, grant_id=self.grant(request, offline))
                self.assertEqual(egress.Destination("http", "127.0.0.1", 1234), admitted.destination)
                self.assertEqual({"destination": "loopback:1234", "purpose": "discovery", "payload_bytes": 0},
                                 admitted.manifest())

    def test_exact_allowlist_and_canonical_https_origin(self):
        target = self.request("HTTPS://PROVIDER.EXAMPLE:443/", body=b"synthetic payload")
        action = self.gate.action(target)
        self.assertEqual(action, self.gate.action(replace(target, destination="provider.example")))
        admitted = self.gate.authorize(self.broker, target, grant_id=self.grant(target))
        self.assertEqual(egress.Destination("https", "provider.example", 443), admitted.destination)
        self.assertEqual("provider.example", admitted.manifest()["destination"])
        for value in ("notprovider.example", "https://provider.example.evil.example", "sub.provider.example"):
            with self.subTest(value=value), self.assertRaises(egress.EgressDenied) as error:
                self.gate.action(replace(target, destination=value))
            self.assertEqual("host_denied", error.exception.reason)
        with self.assertRaises(egress.EgressDenied) as error:
            egress.EgressPolicy().action(target)
        self.assertEqual("host_denied", error.exception.reason)

    def test_invalid_destinations_are_rejected_without_echoing_input(self):
        invalid = [None, 1, "", "https://", "https://user:synthetic-secret@provider.example",
                   "https://provider.example:8443", "https://provider.example?", "https://provider.example/#",
                   "https://provider.example/v1/chat", "https://provider.example./", "ftp://provider.example",
                   "http://provider.example:443", " https://provider.example", "https://provider.example\n",
                   "https://provider.example\\evil.example", "https://%70rovider.example", "https://ｐrovider.example",
                   "https://*.example", "https://127.0.0.1", "https://127.0.0.0x1", "https://0177.0000.0000.0001",
                   "http://127.1:1234", "http://2130706433:1234",
                   "http://128.0.0.1:1234", "http://127.0.0.2:1234", "http://[::]:1234", "http://[::1%lo0]:1234",
                   "http://[::1]:1234", "http://[0:0:0:0:0:0:0:1]:1234",
                   "http://[::ffff:7f00:1]:1234", "http://localhost:1234@evil.example", "loopback:0",
                   "loopback:0001", "loopback:65536", "loopback:1234/", "loopback:1234#example"]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(egress.EgressDenied) as error:
                self.gate.action(self.request(value))
            self.assertEqual("invalid_destination", error.exception.reason)
            self.assertNotIn("synthetic-secret", str(error.exception))

    def test_offline_denies_hosted_even_with_a_live_grant(self):
        hosted = self.request("provider.example", body=b"synthetic")
        approved = self.grant(hosted)
        offline = egress.EgressPolicy(offline_only=True, allowed_https=["provider.example"])
        with (patch.object(self.broker, "authorize", side_effect=AssertionError("offline reached the broker")),
              patch("socket.socket", side_effect=AssertionError("network used")),
              self.assertRaises(egress.OfflineRefused) as error):
            offline.authorize(self.broker, hosted, grant_id=approved)
        self.assertEqual("offline_only", error.exception.reason)

    def test_purpose_cannot_expand_destination_or_worker_scope(self):
        for purpose in ("discovery", "embeddings", "calibration", "vector_worker"):
            with self.subTest(purpose=purpose), self.assertRaises(egress.EgressDenied) as error:
                self.gate.action(self.request("provider.example", purpose))
            self.assertEqual("purpose_denied", error.exception.reason)
        with self.assertRaises(egress.EgressDenied) as error:
            self.gate.action(self.request(purpose="mcp"))
        self.assertEqual("invalid_purpose", error.exception.reason)
        with self.assertRaises(egress.EgressDenied) as error:
            self.gate.action(self.request(purpose="vector_worker"))
        self.assertEqual("scope_denied", error.exception.reason)

        worker = policy.Scope("worker", thread_id="synthetic-thread", worker_id="synthetic-worker")
        authority = self.broker.issue_scope(self.owner, worker)
        job = self.request(purpose="vector_worker", body=b"fixture", scope=worker, authority_id=authority)
        approved = self.grant(job)
        self.assertTrue(self.broker.revoke_scope(self.owner, authority))
        with self.assertRaises(egress.EgressDenied) as error:
            self.gate.authorize(self.broker, job, grant_id=approved)
        self.assertEqual("authority_unissued", error.exception.reason)

    def test_confirmed_grant_binds_body_purpose_destination_and_revision(self):
        request = self.request(body=b"synthetic alpha")
        changes = [dict(purpose="embeddings"), dict(destination="loopback:1235"), dict(revision="settings-2"),
                   dict(payload_size=42), dict(payload_sha256=digest(b"synthetic omega"))]
        for change in changes:
            with self.subTest(change=change):
                approved = self.grant(request)
                with self.assertRaises(egress.EgressDenied) as error:
                    self.gate.authorize(self.broker, replace(request, **change), grant_id=approved)
                self.assertEqual("grant_changed", error.exception.reason)
        approved = self.grant(request)
        self.gate.authorize(self.broker, request, grant_id=approved)
        with self.assertRaises(egress.EgressDenied) as error:
            self.gate.authorize(self.broker, request, grant_id=approved)
        self.assertEqual("grant_unavailable", error.exception.reason)
        with self.assertRaises(egress.EgressDenied) as error:
            self.gate.authorize(self.broker, request)
        self.assertEqual("confirmation_required", error.exception.reason)

    def test_unknown_size_is_recorded_but_requires_the_payload_digest(self):
        request = self.request(payload_size="unknown", payload_sha256=digest(b"fixture"))
        admitted = self.gate.authorize(self.broker, request, grant_id=self.grant(request))
        self.assertEqual("unknown", admitted.manifest()["payload_bytes"])
        self.assertNotIn(request.payload_sha256, repr(admitted))
        for size in (True, None, -1, 2**63, "0"):
            with self.subTest(size=size), self.assertRaises(egress.EgressDenied) as error:
                self.gate.action(replace(request, payload_size=size))
            self.assertEqual("invalid_payload_size", error.exception.reason)
        for body in (None, "synthetic-secret", "B" * 64):
            with self.subTest(body=body), self.assertRaises(egress.EgressDenied) as error:
                self.gate.action(replace(request, payload_sha256=body))
            self.assertEqual("invalid_payload_digest", error.exception.reason)

    def test_canonical_destination_is_accepted_by_the_secret_approval_seam(self):
        store = secrets.MemorySecrets(self.owner)
        store.put("fixture", "synthetic-value")
        for raw, canonical in (("http://LOCALHOST:1234", "loopback:1234"),
                               ("HTTPS://PROVIDER.EXAMPLE:443/", "provider.example")):
            with self.subTest(raw=raw):
                request = self.request(raw)
                admitted = self.gate.authorize(self.broker, request, grant_id=self.grant(request))
                target = store.target("${secret:fixture}", admitted.destination.target, "authorization")
                self.assertTrue(target.startswith(canonical + "/authorization/"))

    def test_rejects_a_broker_subclass_that_bypasses_grants(self):
        class UncheckedBroker(policy.PolicyBroker):
            def authorize(self, *args, **kwargs):
                self.fail_called = True
                return policy.Decision("allow", "unchecked")

        broker = UncheckedBroker()
        with self.assertRaises(egress.EgressDenied) as error:
            self.gate.authorize(broker, self.request())
        self.assertEqual("invalid_broker", error.exception.reason)
        self.assertFalse(hasattr(broker, "fail_called"))

    def test_redirects_are_denied_without_a_location(self):
        for status in (300, 301, 302, 303, 304, 307, 308, 399):
            with self.subTest(status=status), self.assertRaises(egress.RedirectRefused):
                egress.reject_redirect(status)
        self.assertIsNone(egress.reject_redirect(200))
        self.assertIsNone(egress.reject_redirect(429))
        with self.assertRaises(egress.EgressDenied):
            egress.reject_redirect("302")
