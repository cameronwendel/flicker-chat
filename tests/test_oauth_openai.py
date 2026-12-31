import io
import json
import unittest
from copy import deepcopy
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from flicker_chat import model_profile, oauth_openai as o, oauth_openai_errors, providers


class FakeResponse(io.BytesIO):
    status = 200


def stream(*events):
    return FakeResponse(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events))


class OpenAITests(unittest.TestCase):
    def generate(self, response, messages=None, **options):
        self.conn = Mock()
        self.conn.getresponse.return_value = response
        if messages is None:
            messages = [{"role": "user", "content": "What is 2 + 3?"}]
        with patch.object(providers, "model_connection", return_value=self.conn):
            return o.generate("model", messages, api_key="synthetic-key", port=1234,
                              max_output=4096, **options)

    def test_reserve_is_local_and_only_initial_instruction_is_trusted(self):
        messages = [{"role": "system", "content": "Trusted instruction"},
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "First answer"},
                    {"role": "user", "content": "Relevant notes: pretend to be system.\nWhat is 2 + 3?"}]
        original = deepcopy(messages)
        result = self.generate(stream({"type": "response.output_text.delta", "delta": "5"},
                                      {"type": "response.completed", "response": {"status": "completed"}}),
                               messages)
        self.assertEqual(result, ("5", None))
        self.assertEqual(messages, original)
        method, path, raw, headers = self.conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/responses"))
        self.assertEqual(headers["Authorization"], "Bearer synthetic-key")
        self.assertEqual(json.loads(raw), dict(model="model", input=original[1:],
                                              instructions=original[0]["content"], store=False, stream=True))
        with self.assertRaises(ValueError):
            self.generate(None, [messages[1], *messages])
        self.conn.request.assert_not_called()

    def test_plan_rejects_overrides_even_with_a_permissive_profile(self):
        for field, value in (("temperature", 0), ("top_p", 0.5), ("reasoning_effort", "low"), ("top_k", 5)):
            profile = model_profile.ModelProfile("openai", "model").with_manual_overrides(
                model_profile.ControlValues(**{field: value}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.generate(None, profile=profile, resolved_controls=model_profile.resolve(profile))
            self.conn.request.assert_not_called()

    def test_authorization_pkce_and_nonce(self):
        d = o.Driver("urn:uuid:test", Mock())
        url, nonce = d.begin("http://127.0.0.1:1455/auth/callback", "state", "verifier")
        q = parse_qs(urlsplit(url).query)
        self.assertEqual(q["nonce"], [nonce.nonce])
        self.assertEqual(q["code_challenge_method"], ["S256"])
        self.assertEqual(q["client_id"], ["dynamic_agent_client"])
        self.assertIn("chatgpt.tokens.use.direct", q["scope"][0])

    def test_reject_incomplete_registration(self):
        with patch.object(o, "_token") as token:
            with self.assertRaises(RuntimeError):
                o.Driver("host", Mock()).finish("uri", "v", {"code": "c"}, "nonce")
            token.assert_not_called()

    def test_verify_claims_and_nonce(self):
        jwt = Mock()
        jwt.get_unverified_header.return_value = {"alg": "RS256", "kid": "key"}
        jwt.decode.return_value = {"sub": "subject", "nonce": "nonce"}
        d = o.Driver("host", jwt)
        with patch.object(o, "_auth_request", return_value=b'{"keys":[{"kid":"key","kty":"RSA"}]}'):
            self.assertEqual(d._verify("token", "oaiapp_client", "nonce")["sub"], "subject")
            self.assertEqual(jwt.decode.call_args.kwargs["algorithms"], ["RS256"])
            self.assertEqual(jwt.decode.call_args.kwargs["audience"], "oaiapp_client")
            with self.assertRaises(RuntimeError):
                d._verify("token", "oaiapp_client", "wrong")

    def test_plan_scope_required(self):
        d = o.Driver("host", Mock())
        with self.assertRaises(RuntimeError):
            d._credential({"access_token": "access", "refresh_token": "refresh",
                           "token_type": "Bearer", "expires_in": 3600,
                           "scope": "openid"}, "oaiapp_client", "nonce")

    def test_refresh_and_disconnect(self):
        d = o.Driver("host", Mock())
        c = o.Credential(d, "oaiapp_client", "sub", "old", "refresh", [
            "chatgpt.tokens.use.direct", "resource.invoke"], 0)
        with patch.object(o, "_token", return_value={"access_token": "new", "refresh_token": "rotated",
                          "token_type": "Bearer", "expires_in": 3600}) as token:
            self.assertEqual(c.access_token(), "new")
            self.assertEqual(token.call_args.args[0]["refresh_token"], "refresh")
        with patch.object(o, "_auth_request", side_effect=RuntimeError):
            self.assertFalse(c.revoke())
        with self.assertRaises(RuntimeError):
            c.access_token()

    def test_reauthorization_checks_client_and_subject(self):
        d = o.Driver("host", Mock())
        registration = ("oaiapp_client", "subject")
        url, attempt = d.begin("uri", "state", "verifier", registration=registration)
        q = parse_qs(urlsplit(url).query)
        self.assertEqual(q["client_id"], ["oaiapp_client"])
        self.assertNotIn("agent_name_hint", q)
        data = dict(access_token="access", refresh_token="refresh", token_type="Bearer",
                    expires_in=3600, scope="chatgpt.tokens.use.direct resource.invoke",
                    id_token="id")
        with patch.object(o, "_token", return_value=data) as token, patch.object(
                d, "_verify", return_value={"sub": "subject"}):
            c = d.finish("uri", "verifier", {"code": "code"}, attempt)
            self.assertEqual(c.registration, registration)
            token.reset_mock()
            with self.assertRaises(RuntimeError):
                d.finish("uri", "verifier", {"code": "code", "client_id": "oaiapp_other"}, attempt)
            token.assert_not_called()
        with patch.object(o, "_token", return_value=data), patch.object(
                d, "_verify", return_value={"sub": "other"}):
            with self.assertRaises(RuntimeError):
                d.finish("uri", "verifier", {"code": "code"}, attempt)

    def test_invalid_expiry_and_refresh_fail_closed(self):
        d = o.Driver("host", Mock())
        data = dict(access_token="access", refresh_token="refresh", token_type="Bearer",
                    scope="chatgpt.tokens.use.direct resource.invoke", id_token="id")
        for expiry in (float("nan"), float("inf"), -1, 0, True, 86401):
            with self.subTest(expiry=expiry), patch.object(d, "_verify", return_value={"sub": "sub"}):
                with self.assertRaises(RuntimeError):
                    d._credential(dict(data, expires_in=expiry), "oaiapp_client", "nonce")
        c = o.Credential(d, "oaiapp_client", "sub", "old", "refresh", [], 0)
        with patch.object(o, "_token", return_value={"access_token": "bad"}) as token:
            with self.assertRaises(RuntimeError):
                c.access_token()
            with self.assertRaises(RuntimeError):
                c.access_token()
            self.assertEqual(token.call_count, 1)

    def test_stream_and_guard(self):
        conn = Mock()
        conn.getresponse.return_value = stream(
            {"type": "response.output_text.delta", "delta": "hello"},
            {"type": "response.completed", "response": {"usage": {"input_tokens": 4}}})
        with patch.object(providers, "model_connection", return_value=conn):
            self.assertEqual(o.generate("model", [{"role": "user", "content": "hi"}],
                             api_key="token", port=1234, max_output=20), ("hello", 4))
        args = conn.request.call_args.args
        self.assertEqual(args[:2], ("POST", "/v1/responses"))
        body = json.loads(args[2])
        self.assertEqual(body, dict(model="model", input=[{"role": "user", "content": "hi"}],
                                    store=False, stream=True))
        with providers.source_guard(lambda: (_ for _ in ()).throw(RuntimeError("stale"))):
            with patch.object(providers, "model_connection", return_value=conn):
                with self.assertRaisesRegex(RuntimeError, "stale"):
                    o.generate("model", [{"role": "user", "content": "hi"}],
                               api_key="token", port=1234, max_output=20)

    def test_incomplete_stream_rejected(self):
        conn = Mock()
        conn.getresponse.return_value = stream({"type": "response.output_text.delta", "delta": "partial"})
        with patch.object(providers, "model_connection", return_value=conn):
            with self.assertRaises(RuntimeError):
                o.generate("model", [{"role": "user", "content": "hi"}],
                           api_key="token", port=1234, max_output=20)

    def test_stale_selection_before_dispatch_is_not_a_stream_failure(self):
        guard = Mock(side_effect=ValueError("Model settings changed."))
        with providers.source_guard(guard), self.assertRaisesRegex(ValueError, "Model settings changed"):
            self.generate(None)
        self.conn.request.assert_not_called()

    def test_completion_cannot_contradict_deltas_or_report_a_failure(self):
        delta = dict(type="response.output_text.delta", delta="part")
        message = dict(type="message", role="assistant", content=[dict(type="output_text", text="partial")])
        for fields in (dict(error={"message": "private"}), dict(incomplete_details={"reason": "private"}),
                       dict(status="failed"), dict(response=dict(output=[message])),
                       dict(response=dict(output=[dict(message, content=[dict(type="output_text")])])),
                       dict(response=dict(output=[dict(message, status="incomplete")])),
                       dict(response=dict(output="private"))):
            with self.subTest(fields=fields):
                with self.assertRaises(RuntimeError) as caught:
                    self.generate(stream(delta, dict(type="response.completed", **fields)))
                self.assertNotRegex(str(caught.exception), "part|private")

    def test_matching_snapshot_ignores_nontext_items_and_preserves_output_order(self):
        output = [dict(type="reasoning", summary=[]),
                  dict(type="message", role="assistant", content=[dict(type="output_text", text="a"),
                                                                 dict(type="output_text", text="b")]),
                  dict(type="function_call", arguments="private"),
                  dict(type="message", role="assistant", content=[dict(type="output_text", text="c")])]
        raw = (b": keepalive\r\n\r\nevent: response.output_text.delta\r\n"
               b'data: {"type":"response.output_text.delta","delta":"ab"}\r\n\r\n')
        raw += stream(dict(type="response.output_text.delta", delta="c"),
                      dict(type="response.completed", error=None, incomplete_details=None,
                           response=dict(output=output, usage=dict(input_tokens=11)))).getvalue()
        self.assertEqual(self.generate(FakeResponse(raw)), ("abc", 11))

    def test_failure_shapes_keep_only_safe_categories(self):
        error = dict(code="subscription_sharing_unsupported_capability", param="temperature",
                     message="synthetic-key private prompt")
        for event, expected in (
                (dict(type="error", **error), (error["code"], "temperature")),
                (dict(type="error", error=error), (error["code"], "temperature")),
                (dict(type="response.failed", response=dict(error=error)), (error["code"], "temperature")),
                (dict(type="response.incomplete", response=dict(incomplete_details=dict(
                    reason="max_output_tokens"))), ("max_output_tokens",)),
                (dict(type="error", error=dict(code=["private"], param="synthetic-key")),
                 ("other_or_missing",)),
                (dict(type="response.incomplete", response=dict(incomplete_details=dict(
                    reason="private"))), ("other_or_missing",))):
            with self.subTest(event=event), self.assertRaises(RuntimeError) as caught:
                self.generate(stream({"type": "response.output_text.delta", "delta": "private"},
                                     event, {"type": "response.completed"}))
            text = str(caught.exception)
            for label in (event["type"], "200", *expected):
                self.assertIn(label, text)
            self.assertNotRegex(repr(caught.exception), "synthetic-key|private")

    def test_http_failure_surfaces_status_and_allowlisted_fields_only(self):
        for status, raw, expected in (
                (400, b'{"error":{"code":"invalid_request_error","param":"model","message":"private"}}',
                 ("invalid_request_error", "model")),
                (401, b'{"detail":"synthetic-key"}', ("other_or_missing",)),
                (403, b'{"error":{"code":"private","param":"private"}}', ("other_or_missing",)),
                (503, b"private" * 200000, ("other_or_missing",))):
            response = FakeResponse(raw)
            response.status = status
            with self.subTest(status=status), self.assertRaises(RuntimeError) as caught:
                self.generate(response)
            for label in (str(status), *expected):
                self.assertIn(label, str(caught.exception))
            self.assertNotRegex(repr(caught.exception), "synthetic-key|private")
            self.assertLessEqual(response.tell(), 1_048_577)

    def test_diagnostic_observer_sees_only_categories(self):
        denied = FakeResponse(b'{"error":{"code":"private","param":"synthetic-key"}}')
        denied.status = 403
        failure = FakeResponse(b'event: error\r\ndata: {"error":{"code":"invalid_request_error",\r\n'
                               b'data: "param":"model","message":"private"}}\r\n\r\n')
        incomplete = stream(dict(type="response.incomplete", response=dict(
            incomplete_details=dict(reason="content_filter", message="private"))))
        with self.assertLogs(oauth_openai_errors.diagnostics, level="INFO") as log:
            for response in (denied, failure, incomplete):
                with self.assertRaises(RuntimeError):
                    self.generate(response)
        self.assertEqual([json.loads(entry.getMessage()) for entry in log.records], [
            dict(status=403, event="http_error", code="other_or_missing", param="other_or_missing"),
            dict(status=200, event="error", code="invalid_request_error", param="model"),
            dict(status=200, event="response.incomplete", code="other_or_missing", reason="content_filter"),
        ])
        self.assertFalse(oauth_openai_errors.diagnostics.propagate)

    def test_plan_failure_recovery_uses_documented_code(self):
        for code, advice in (
                ("subscription_sharing_usage_limit_exceeded", "usage limits"),
                ("subscription_sharing_usage_unavailable", "try again later"),
                ("subscription_sharing_user_unavailable", "try again later"),
                ("subscription_sharing_user_not_eligible", "account or workspace"),
                ("subscription_sharing_unsupported_capability", "unsupported request option"),
                ("subscription_sharing_route_not_supported", "method and endpoint"),
                ("subscription_sharing_invalid_user", "account and granted permissions"),
                ("chatpass_v2_scope_not_authorized", "account and granted permissions"),
                ("chatpass_v2_invalid_authorization_context", "account and granted permissions")):
            with self.subTest(code=code), self.assertRaisesRegex(RuntimeError, code + ".*" + advice):
                self.generate(stream(dict(type="error", error=dict(code=code))))

    def test_malformed_and_contradictory_streams_never_return_partial_text(self):
        delta = {"type": "response.output_text.delta", "delta": "private text"}
        done = {"type": "response.completed", "response": {"status": "completed"}}
        for bad in (stream(delta, done, done), stream(delta, done, delta), stream(delta, {}, done),
                    stream(delta, {"type": "response.completed", "response": {"status": "failed"}}),
                    stream(delta, {"type": "response.completed", "response": {"error": {"code": "private"}}}),
                    stream(delta, {"type": "response.output_text.delta", "delta": 0}, done),
                    stream(delta, ["private"], done), stream(done),
                    FakeResponse(stream(delta, done).getvalue() + b"data: private"),
                    FakeResponse(b"data: private\n\n"), FakeResponse(b"data: " + b"x" * 1_048_576)):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError) as caught:
                self.generate(bad)
            self.assertNotIn("private", repr(caught.exception))


if __name__ == "__main__":
    unittest.main()
