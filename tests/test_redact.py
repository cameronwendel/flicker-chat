import base64
import hashlib
import json
import pickle
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from flicker_chat import redact
from flicker_chat.policy import ActionRequest, PolicyBroker, Scope
from flicker_chat.secrets import MemorySecrets, SecretError


KEY = "fixture-auth_37-A9"
HANDLE = "${secret:provider}"
DESTINATION = "api.example.invalid"


class SecretHandleTests(unittest.TestCase):
    def setUp(self):
        self.broker = PolicyBroker()
        self.owner = self.broker.issue_session()
        self.scope = Scope("conversation", "fixture-thread")
        self.authority = self.broker.issue_scope(self.owner, self.scope)
        self.store = MemorySecrets(self.authority)
        self.store.put("provider", KEY)

    def request(self, *, handle=HANDLE, destination=DESTINATION, header="authorization"):
        target = self.store.target(handle, destination, header)
        return ActionRequest(self.authority, self.scope, "secret.use", target,
                             hashlib.sha256(target.encode()).hexdigest(),
                             "Use the selected provider credential.", "fixture-revision")

    def grant(self, request, *, owner=None, broker=None):
        owner = self.owner if owner is None else owner
        broker = self.broker if broker is None else broker
        pending = broker.prepare(request)
        return broker.confirm(owner, pending.preview_id, request).grant_id

    def resolve(self, request, grant_id, *, handle=HANDLE, destination=DESTINATION, header="authorization"):
        return self.store.resolve(handle, destination, header, broker=self.broker,
                                  request=request, grant_id=grant_id)

    def test_exact_grant_is_single_use_and_only_the_header_carries_value(self):
        request = self.request()
        grant_id = self.grant(request)
        result = self.resolve(request, grant_id)
        self.assertNotIn(KEY, repr(self.store))
        self.assertNotIn(KEY, request.target)
        with self.assertRaises(TypeError):
            json.dumps(self.store)
        with self.assertRaises(TypeError):
            pickle.dumps(self.store)
        self.assertEqual(result, {"Authorization": "Bearer " + KEY})
        with self.assertRaises(SecretError):
            self.resolve(request, grant_id)

    def test_wrong_handle_destination_header_or_capability_cannot_reuse_approval(self):
        self.store.put("other", "fixture-for-other-handle")
        request = self.request()
        grant_id = self.grant(request)
        for kwargs in ({"handle": "${secret:other}"}, {"destination": "other.example.invalid"},
                       {"header": "x-api-key"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(SecretError):
                self.resolve(request, grant_id, **kwargs)
        unrelated = replace(request, capability="net_egress")
        with self.assertRaises(SecretError):
            self.resolve(unrelated, self.grant(unrelated))
        with self.assertRaises(SecretError):
            self.resolve(request, "0" * 64)
        self.assertEqual(self.resolve(request, grant_id), {"Authorization": "Bearer " + KEY})

    def test_grant_for_another_authority_cannot_read_this_store(self):
        request = self.request()
        other_owner = self.broker.issue_session()
        other = self.broker.issue_scope(other_owner, self.scope)
        same_target_other_authority = replace(request, authority_id=other)
        grant = self.grant(same_target_other_authority, owner=other_owner)
        with self.assertRaises(SecretError):
            self.resolve(same_target_other_authority, grant)
        with self.assertRaises(SecretError):
            self.resolve(request, grant)
        self.assertEqual(MemorySecrets(other).list(), ())
        self.assertEqual(MemorySecrets(self.authority).list(), ())

    def test_restored_name_and_key_still_require_new_approval_after_rotation(self):
        initial = self.request()
        stale = self.grant(initial)
        self.store.put("provider", "fixture-rotated-key")
        with self.assertRaises(SecretError):
            self.resolve(initial, stale)
        rotated = self.request()
        deleted = self.grant(rotated)
        self.assertTrue(self.store.delete("provider"))
        self.assertFalse(self.store.delete("provider"))
        self.assertEqual(self.store.list(), ())
        with self.assertRaises(SecretError):
            self.resolve(rotated, deleted)
        self.store.put("provider", KEY)
        current = self.request()
        self.assertNotEqual(current.target, initial.target)
        with self.assertRaises(SecretError):
            self.resolve(current, stale)
        self.assertEqual(self.resolve(current, self.grant(current)),
                         {"Authorization": "Bearer " + KEY})

    def test_grant_revocation_and_concurrent_use(self):
        request = self.request()
        stale = self.grant(request)
        self.assertTrue(self.broker.revoke_approval(self.owner, stale))
        with self.assertRaises(SecretError):
            self.resolve(request, stale)
        grant_id = self.grant(request)

        def try_use():
            try:
                return self.resolve(request, grant_id)
            except SecretError:
                return None

        with ThreadPoolExecutor(max_workers=2) as executor:
            uses = list(executor.map(lambda _: try_use(), range(2)))
        self.assertCountEqual(uses, [{"Authorization": "Bearer " + KEY}, None])

    def test_only_complete_handles_canonical_destinations_and_safe_headers_are_accepted(self):
        for handle in ("provider", "${secret:Provider}", "prefix ${secret:provider}",
                       "${secret:provider}${secret:other}", "${secret:../provider}"):
            with self.subTest(handle=handle), self.assertRaises(SecretError):
                self.store.target(handle, DESTINATION, "authorization")
        for destination in ("https://api.example.invalid", "api.example.invalid:443", "Api.Example.Invalid",
                            "api.example.invalid.", "127.0.0.1", "localhost", "loopback:0", "loopback:65536",
                            "loopback:08000", "api.example.invalid/path", "user@api.example.invalid"):
            with self.subTest(destination=destination), self.assertRaises(SecretError):
                self.store.target(HANDLE, destination, "authorization")
        for header in ("Authorization: other", "cookie", "host", "accept"):
            with self.subTest(header=header), self.assertRaises(SecretError):
                self.store.target(HANDLE, DESTINATION, header)
        for value in ("", "key with spaces", "unsafe\r\nheader: injected", "☃", "x" * 4_097):
            with self.assertRaises(SecretError) as error:
                self.store.put("provider", value)
            if value:
                self.assertNotIn(value, str(error.exception))
        self.assertEqual(self.store.list(), ("provider",))
        for header in ("x-api-key", "x-goog-api-key"):
            request = self.request(destination="loopback:8000", header=header)
            self.assertEqual(self.resolve(request, self.grant(request), destination="loopback:8000",
                                          header=header), {header: KEY})


class RedactTests(unittest.TestCase):
    def test_removes_known_values_and_common_encodings(self):
        unusual = 'fixture "+ spécial%'
        encoded = base64.b64encode(unusual.encode()).decode()
        urlsafe = base64.urlsafe_b64encode(unusual.encode()).decode().rstrip("=")
        escaped = json.dumps(unusual, ensure_ascii=True)[1:-1]
        url = "fixture%20%22%2B%20sp%C3%A9cial%25"
        text = f"literal {unusual} standard {encoded} unpadded {urlsafe} json {escaped} url {url} other {KEY}"
        result = redact.scrub(text, (unusual, KEY))
        self.assertEqual(result, "literal [REDACTED] standard [REDACTED] unpadded [REDACTED] "
                         "json [REDACTED] url [REDACTED] other [REDACTED]")

    def test_removes_known_values_split_by_literal_wrapping(self):
        split = KEY[:8] + '\r\n\t' + KEY[8:]
        conjugated = KEY[:8] + '" + "' + KEY[8:]
        self.assertEqual(redact.scrub(f"wrapped {split}\nsplit {conjugated}", KEY),
                         "wrapped [REDACTED]\nsplit [REDACTED]")

    def test_redacts_recognizable_auth_fields_without_a_known_value(self):
        text = ('status: refused\nAuthorization : Bearer fixture-first\n'
                'x-goog-api-key: fixture-second\n\tfixture-continuation\r\n fixture-another-continuation\n'
                '"api_key": "fixture-third"\nproxy-authorization=Basic fixture-fourth\nordinary diagnostic')
        self.assertEqual(redact.scrub(text), 'status: refused\nAuthorization : [REDACTED]\n'
                         'x-goog-api-key: [REDACTED]\n"api_key": [REDACTED]\n'
                         'proxy-authorization=[REDACTED]\nordinary diagnostic')

    def test_oversize_inputs_are_omitted_whole(self):
        self.assertEqual(redact.scrub("x" * 70_000 + KEY, (KEY,)), "[REDACTED]")
        self.assertEqual(redact.scrub(KEY, ("x" * 4_097,)), "[REDACTED]")
        self.assertEqual(redact.scrub(KEY, (KEY for _ in range(65))), "[REDACTED]")
        self.assertEqual(redact.scrub("healthy diagnostic", ("",)), "healthy diagnostic")

    def test_replacement_markers_are_applied_once(self):
        self.assertEqual(redact.scrub("value [ here", ("[", "R")), "value [REDACTED] here")
        self.assertEqual(redact.scrub("x " * 25_000, ("x",)), "[REDACTED]")
