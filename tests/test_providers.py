"""All network connections in these tests are mocks."""

import json
import unittest
from unittest.mock import patch

from flicker_chat import egress
from flicker_chat.model_profile import (
    ControlSpec, Incompatibility, ModelProfile, Support, resolve,
)
from flicker_chat.providers import generate, local_models

KEY = "stub-private-credential"
MESSAGES = [
    {"role": "system", "content": "Cite sources."},
    {"role": "user", "content": "Bonjour"},
    {"role": "assistant", "content": "Ça va ?"},
    {"role": "user", "content": "Oui"},
]


def chat(text="Reply"):
    return {"choices": [{"message": {"content": text}}]}


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.http = self.enterContext(patch("http.client.HTTPConnection"))
        self.https = self.enterContext(patch("http.client.HTTPSConnection"))

    def respond(self, connection, data, status=200):
        response = connection.return_value.getresponse.return_value
        response.status = status
        response.read.return_value = data if isinstance(data, bytes) else json.dumps(data).encode()
        return response

    def check_hosted(self, host, path, payload, **headers):
        self.http.assert_not_called()
        self.https.assert_called_once_with(host, timeout=90)
        conn = self.https.return_value
        conn.close.assert_called_once()
        conn.request.assert_called_once()
        method, route, body, sent = conn.request.call_args.args
        self.assertEqual((method, route), ("POST", path))
        self.assertNotIn(KEY.encode(), body)
        self.assertEqual(json.loads(body), payload)
        self.assertEqual(sent, {"Content-Type": "application/json", **headers})

    def test_loopback_optional_bearer_and_usage(self):
        self.respond(self.http, chat() | {"usage": {"prompt_tokens": 18}})
        for key in ("", KEY):
            self.http.reset_mock()
            result = generate("local", "llama:8b", MESSAGES, port=11434, api_key=key)
            self.assertEqual(result, ("Reply", 18))
            self.https.assert_not_called()
            self.http.assert_called_once_with("127.0.0.1", 11434, timeout=90)
            method, path, body, headers = self.http.return_value.request.call_args.args
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            self.assertEqual(json.loads(body), dict(model="llama:8b", messages=MESSAGES,
                                                    max_tokens=512, stream=False))
            self.assertEqual(headers.get("Authorization"), "Bearer " + key if key else None)

    def test_discovery_skips_invalid_duplicate_and_secret_ids(self):
        ids = ["model:1", None, "model:1", "foo/bar@q4", "bad\nid", KEY, ""]
        self.respond(self.http, {"data": [{"id": m} for m in ids]})
        self.assertEqual(local_models(1234, KEY), ["model:1", "foo/bar@q4"])
        self.http.assert_called_once_with("127.0.0.1", 1234, timeout=5)
        self.http.return_value.request.assert_called_once_with(
            "GET", "/v1/models", None, {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
        self.respond(self.http, {"data": []})
        self.assertEqual(local_models(1234), [])
        self.respond(self.http, {"not_data": []})
        with self.assertRaises(RuntimeError):
            local_models(1234)
        self.https.assert_not_called()

    def test_openai(self):
        self.respond(self.https, chat() | {"usage": {"prompt_tokens": 20, "total_tokens": 24}})
        self.assertEqual(generate("openai", "test", MESSAGES, api_key=KEY, max_output=123), ("Reply", 20))
        self.check_hosted("api.openai.com", "/v1/chat/completions",
                          dict(model="test", messages=MESSAGES, stream=False,
                               store=False, max_completion_tokens=123), Authorization="Bearer " + KEY)

    def test_openrouter(self):
        self.respond(self.https, chat())
        model = "vendor/test:free"
        self.assertEqual(generate("openrouter", model, MESSAGES, api_key=KEY), ("Reply", None))
        self.check_hosted("openrouter.ai", "/api/v1/chat/completions",
                          dict(model=model, messages=MESSAGES, stream=False, max_tokens=512),
                          Authorization="Bearer " + KEY)

    def test_anthropic_splits_system_and_counts_cached_tokens(self):
        blocks = [{"type": "thinking", "thinking": "hidden"},
                  {"type": "text", "text": "A "}, {"type": "text", "text": "B"}]
        usage = dict(input_tokens=7, cache_read_input_tokens=4, cache_creation_input_tokens=2)
        self.respond(self.https, dict(content=blocks, usage=usage))
        result = generate("anthropic", "claude-test", MESSAGES, api_key=KEY, max_output=37)
        self.assertEqual(result, ("A B", 13))
        self.check_hosted("api.anthropic.com", "/v1/messages",
                          dict(model="claude-test", system="Cite sources.", messages=MESSAGES[1:],
                               max_tokens=37), **{"x-api-key": KEY, "anthropic-version": "2023-06-01"})

    def test_google_maps_roles_and_skips_thoughts(self):
        parts = [{"thought": True, "text": "hidden"}, {"text": "A"}, {"text": "B"}]
        self.respond(self.https, {"candidates": [{"content": {"parts": parts}}],
                                  "usageMetadata": {"promptTokenCount": 77}})
        for model in ("gemini-test", "models/gemini-test"):
            self.https.reset_mock()
            self.assertEqual(generate("google", model, MESSAGES, api_key=KEY), ("AB", 77))
            self.check_hosted("generativelanguage.googleapis.com", "/v1beta/models/gemini-test:generateContent",
                              dict(systemInstruction={"parts": [{"text": "Cite sources."}]},
                                   contents=[dict(role="user", parts=[{"text": "Bonjour"}]),
                                             dict(role="model", parts=[{"text": "Ça va ?"}]),
                                             dict(role="user", parts=[{"text": "Oui"}])],
                                   generationConfig={"maxOutputTokens": 512}), **{"x-goog-api-key": KEY})

    def test_reject_invalid_settings_before_network(self):
        for port in (True, 0, 65536, "80", 3.5):
            with self.assertRaises(ValueError):
                local_models(port)
            with self.assertRaises(ValueError):
                generate("local", "test", MESSAGES, port=port)
        for provider in ("openai", "anthropic", "google", "openrouter", "unknown"):
            with self.assertRaises(ValueError):
                generate(provider, "test", MESSAGES)
        for model in ("", "..", "../model", "model?key=oops", KEY, "a/b", "test\n", "z" * 257, None):
            with self.assertRaises(ValueError):
                generate("google", model, MESSAGES, api_key=KEY)
        for key in (KEY + "\r\nX-Header: injected", "☃", None, "x" * 4097):
            with self.assertRaises(ValueError):
                generate("local", "test", MESSAGES, api_key=key)
            with self.assertRaises(ValueError):
                local_models(1234, key)
        for output in (False, 0, -1, "12"):
            with self.assertRaises(ValueError):
                generate("local", "test", MESSAGES, max_output=output)
        for messages in ([], None, MESSAGES[:-1], MESSAGES + MESSAGES, [dict(role="user", content=5)]):
            with self.assertRaises(ValueError):
                generate("local", "test", messages)
        self.http.assert_not_called()
        self.https.assert_not_called()

    def test_reject_redirects_and_errors_without_reading_body(self):
        for status in (302, 307, 401, 429, 500):
            self.https.reset_mock()
            response = self.respond(self.https, {"error": KEY}, status)
            with self.assertRaisesRegex(RuntimeError, f"HTTP {status}") as ctx:
                generate("openai", "test", MESSAGES, api_key=KEY)
            self.assertNotIn(KEY, str(ctx.exception))
            response.read.assert_not_called()
            self.https.return_value.request.assert_called_once()
            self.https.return_value.close.assert_called_once()

    def test_no_remote_errors_or_key_echo(self):
        for data in (b"bad-json", b"x" * 1_048_577, {"error": KEY}, chat("echo " + KEY),
                     chat(" "), chat(None), chat("\ud800"), {"choices": []}, []):
            self.respond(self.https, data)
            with self.assertRaises(RuntimeError) as ctx:
                generate("openai", "test", MESSAGES, api_key=KEY)
            self.assertNotIn(KEY, str(ctx.exception))
        for error in (OSError(KEY), TimeoutError(KEY)):
            self.https.return_value.request.side_effect = error
            with self.assertRaises(RuntimeError) as ctx:
                generate("openai", "test", MESSAGES, api_key=KEY)
            self.assertNotIn(KEY, str(ctx.exception))
            self.assertTrue(ctx.exception.__suppress_context__)

    def test_ignore_unusable_counts(self):
        for count in ("15", True, None, -1, 1.5):
            self.respond(self.http, chat() | {"usage": {"prompt_tokens": count}})
            self.assertEqual(generate("local", "test", MESSAGES), ("Reply", None))


_CHAT_PROVIDERS = (
    ("local", "test", "", "127.0.0.1"),
    ("openai", "test", KEY, "api.openai.com"),
    ("openrouter", "test", KEY, "openrouter.ai"),
    ("anthropic", "claude-test", KEY, "api.anthropic.com"),
    ("google", "gemini-test", KEY, "generativelanguage.googleapis.com"),
)


def _strict_temperature():
    return ControlSpec("temperature", Support.SUPPORTED, minimum=0.0, maximum=1.0,
                       range_source="provider")


class SendBoundaryControlsTests(unittest.TestCase):
    """ResolvedControls are re-validated at the provider send boundary (M1)."""

    def setUp(self):
        self.http = self.enterContext(patch("http.client.HTTPConnection"))
        self.https = self.enterContext(patch("http.client.HTTPSConnection"))
        self.socket = self.enterContext(
            patch("socket.socket", side_effect=AssertionError("real socket")))

    def respond(self, connection, data, status=200):
        response = connection.return_value.getresponse.return_value
        response.status = status
        response.read.return_value = data if isinstance(data, bytes) else json.dumps(data).encode()
        return response

    def respond_for(self, provider):
        if provider == "anthropic":
            self.respond(self.https, dict(content=[{"type": "text", "text": "Reply"}]))
        elif provider == "google":
            self.respond(self.https, {"candidates": [{"content": {"parts": [{"text": "Reply"}]}}]})
        elif provider == "local":
            self.respond(self.http, chat())
        else:
            self.respond(self.https, chat())

    def connection_for(self, provider):
        return self.http.return_value if provider == "local" else self.https.return_value

    def assert_no_connection(self):
        self.http.assert_not_called()
        self.https.assert_not_called()
        self.socket.assert_not_called()

    def reset_transports(self):
        self.http.reset_mock()
        self.https.reset_mock()

    def test_invalid_controls_fail_before_connection_on_every_chat_path(self):
        invalid_kinds = (
            ("enforced_range", {"temperature": 2.0},
             dict(controls=(_strict_temperature(),)), "temperature"),
            ("unsupported", {"top_k": 5},
             dict(controls=(ControlSpec("top_k", Support.UNSUPPORTED),)), "top_k"),
            ("incompatible", {"temperature": 0.5, "top_p": 0.5},
             dict(incompatibilities=(Incompatibility(("temperature", "top_p"), "test pairing"),)),
             "temperature"),
            ("allowlist", {"reasoning_effort": "high"},
             dict(controls=(ControlSpec("reasoning_effort", Support.SUPPORTED,
                                         allowed_values=("low", "medium"),
                                         range_source="provider"),)), "reasoning_effort"),
        )
        for provider, model, key, _host in _CHAT_PROVIDERS:
            for kind, overrides, strict_kwargs, field in invalid_kinds:
                with self.subTest(provider=provider, kind=kind):
                    permissive = ModelProfile(provider=provider, model=model)
                    controls = resolve(permissive, overrides)
                    strict = ModelProfile(provider=provider, model=model, **strict_kwargs)
                    with self.assertRaisesRegex(ValueError, field) as ctx:
                        generate(provider, model, MESSAGES, api_key=key, port=1234,
                                 profile=strict, resolved_controls=controls)
                    if key:
                        self.assertNotIn(key, str(ctx.exception))
                    self.assert_no_connection()
                    self.reset_transports()

    def test_changed_profile_after_resolve_fails_at_send(self):
        permissive = ModelProfile(provider="local", model="test")
        controls = resolve(permissive, {"temperature": 2.0})
        changed = ModelProfile(provider="local", model="test",
                               controls=(_strict_temperature(),))
        with self.assertRaisesRegex(ValueError, "temperature"):
            generate("local", "test", MESSAGES, port=1234,
                     profile=changed, resolved_controls=controls)
        self.assert_no_connection()

    def test_one_sided_or_wrong_typed_controls_fail_before_connection(self):
        profile = ModelProfile(provider="local", model="test")
        controls = resolve(profile, {"temperature": 0.5})
        cases = (
            ("profile_only", dict(profile=profile)),
            ("controls_only", dict(resolved_controls=controls)),
            ("profile_not_a_model_profile", dict(profile="nope", resolved_controls=controls)),
            ("controls_not_resolved", dict(profile=profile, resolved_controls={"temperature": 0.5})),
            ("controls_wrong_type", dict(profile=profile, resolved_controls="controls")),
        )
        for label, kwargs in cases:
            with self.subTest(case=label):
                with self.assertRaises(TypeError):
                    generate("local", "test", MESSAGES, port=1234, api_key=KEY, **kwargs)
                self.assert_no_connection()
                self.reset_transports()

    def test_valid_controls_including_zero_reach_payload_exactly_once(self):
        for provider, model, key, host in _CHAT_PROVIDERS:
            with self.subTest(provider=provider):
                values = {"temperature": 0.0, "top_p": 0.0, "top_k": 0}
                if provider in ("local", "openai", "openrouter"):
                    values["reasoning_effort"] = "low"
                profile = ModelProfile(provider=provider, model=model)
                controls = resolve(profile, values)
                self.respond_for(provider)
                text, _usage = generate(provider, model, MESSAGES, api_key=key, port=1234,
                                        profile=profile, resolved_controls=controls)
                self.assertEqual("Reply", text)
                conn = self.connection_for(provider)
                conn.request.assert_called_once()
                raw = conn.request.call_args.args[2]
                if key:
                    self.assertNotIn(key.encode(), raw)
                body = json.loads(raw)
                if provider == "google":
                    config = body["generationConfig"]
                    self.assertEqual(0.0, config["temperature"])
                    self.assertEqual(0.0, config["topP"])
                    self.assertEqual(0, config["topK"])
                    self.assertNotIn("top_p", config)
                    self.assertNotIn("top_k", config)
                    for token in (b'"temperature"', b'"topP"', b'"topK"'):
                        self.assertEqual(1, raw.count(token), token)
                elif provider == "anthropic":
                    self.assertEqual(0.0, body["temperature"])
                    self.assertEqual(0.0, body["top_p"])
                    self.assertEqual(0, body["top_k"])
                    for token in (b'"temperature"', b'"top_p"', b'"top_k"'):
                        self.assertEqual(1, raw.count(token), token)
                else:
                    self.assertEqual(0.0, body["temperature"])
                    self.assertEqual(0.0, body["top_p"])
                    self.assertEqual(0, body["top_k"])
                    if provider == "openrouter":
                        self.assertEqual({"effort": "low"}, body["reasoning"])
                        self.assertNotIn("reasoning_effort", body)
                    else:
                        self.assertEqual("low", body["reasoning_effort"])
                    for token in (b'"temperature"', b'"top_p"', b'"top_k"'):
                        self.assertEqual(1, raw.count(token), token)
                if provider == "local":
                    self.http.assert_called_once_with("127.0.0.1", 1234, timeout=90)
                else:
                    self.https.assert_called_once_with(host, timeout=90)
                self.reset_transports()

    def test_all_omit_controls_payload_is_byte_identical_to_baseline(self):
        for provider, model, key, _host in _CHAT_PROVIDERS:
            with self.subTest(provider=provider):
                self.respond_for(provider)
                generate(provider, model, MESSAGES, api_key=key, port=1234)
                baseline = self.connection_for(provider).request.call_args.args[2]
                self.reset_transports()
                self.respond_for(provider)
                profile = ModelProfile(provider=provider, model=model)
                generate(provider, model, MESSAGES, api_key=key, port=1234,
                         profile=profile, resolved_controls=resolve(profile))
                with_controls = self.connection_for(provider).request.call_args.args[2]
                self.assertEqual(baseline, with_controls)
                self.assertEqual(json.loads(baseline), json.loads(with_controls))
                self.reset_transports()

    def test_reasoning_effort_without_provider_mapping_fails_before_connection(self):
        for provider, model in (("anthropic", "claude-test"), ("google", "gemini-test")):
            with self.subTest(provider=provider):
                profile = ModelProfile(provider=provider, model=model)
                controls = resolve(profile, {"reasoning_effort": "low"})
                with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                    generate(provider, model, MESSAGES, api_key=KEY, port=1234,
                             profile=profile, resolved_controls=controls)
                self.assert_no_connection()
                self.reset_transports()

    def test_redirect_and_oversize_guards_apply_with_controls(self):
        profile = ModelProfile(provider="local", model="test")
        controls = resolve(profile, {"temperature": 0.0})
        response = self.respond(self.http, {"error": KEY}, 302)
        with self.assertRaises(egress.RedirectRefused):
            generate("local", "test", MESSAGES, port=1234, api_key=KEY,
                     profile=profile, resolved_controls=controls)
        response.read.assert_not_called()
        self.reset_transports()
        self.respond(self.http, b"x" * 1_048_577)
        with self.assertRaisesRegex(RuntimeError, "exceeded 1 MiB") as ctx:
            generate("local", "test", MESSAGES, port=1234, api_key=KEY,
                     profile=profile, resolved_controls=controls)
        self.assertNotIn(KEY, str(ctx.exception))
        self.http.assert_called_once_with("127.0.0.1", 1234, timeout=90)
