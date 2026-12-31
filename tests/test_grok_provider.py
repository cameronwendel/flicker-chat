"""Synthetic contract tests for Grok inference and Claude credential selection."""

import json
import unittest
from unittest.mock import patch

from flicker_chat import providers


class GrokProviderTests(unittest.TestCase):
    def setUp(self):
        self.https = self.enterContext(patch("http.client.HTTPSConnection"))
        self.http = self.enterContext(patch("http.client.HTTPConnection"))

    def respond(self, data, status=200):
        response = self.https.return_value.getresponse.return_value
        response.status = status
        response.read.return_value = json.dumps(data).encode()
        return response

    def test_xai_key_transport_payload_and_usage(self):
        self.respond({"status": "completed", "output": [
            {"type": "reasoning"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Reply"}]},
        ], "usage": {"input_tokens": 17}})
        messages = [{"role": "user", "content": "Hello"}]
        result = providers.generate("xai", "grok-test", messages, api_key="test-key", max_output=42)
        self.assertEqual(result, ("Reply", 17))
        self.https.assert_called_once_with("api.grok.com", timeout=90)
        self.http.assert_not_called()
        method, path, body, headers = self.https.return_value.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/responses"))
        self.assertEqual(json.loads(body), dict(model="grok-test", input=messages,
                                                stream=False, store=False, max_output_tokens=42))
        self.assertEqual(headers, {"Content-Type": "application/json", "Authorization": "Bearer test-key"})
        self.https.return_value.close.assert_called_once()

    def test_controls_and_unsupported_top_k(self):
        messages = [{"role": "user", "content": "Hello"}]
        _, payload = providers._payload("xai", "grok-test", messages, 42,
                                       {"temperature": 0.2, "top_p": 0.8, "reasoning_effort": "low"})
        self.assertEqual(payload["temperature"], 0.2)
        self.assertEqual(payload["top_p"], 0.8)
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        with self.assertRaisesRegex(ValueError, "top_k"):
            providers._payload("xai", "grok-test", messages, 42, {"top_k": 4})

    def test_xai_requires_key_and_rejects_redirect(self):
        messages = [{"role": "user", "content": "Hello"}]
        with self.assertRaises(ValueError):
            providers.generate("xai", "grok-test", messages)
        self.https.assert_not_called()
        response = self.respond({}, 307)
        with self.assertRaises(RuntimeError):
            providers.generate("xai", "grok-test", messages, api_key="test-key")
        response.read.assert_not_called()

    def test_anthropic_oauth_uses_bearer_on_messages_route(self):
        self.respond({"content": [{"type": "text", "text": "Reply"}],
                      "usage": {"input_tokens": 8}})
        result = providers.generate("anthropic", "claude-test",
                                    [{"role": "user", "content": "Hello"}],
                                    api_key="test-token", auth_method="oauth")
        self.assertEqual(result, ("Reply", 8))
        self.https.assert_called_once_with("api.anthropic.com", timeout=90)
        method, path, body, headers = self.https.return_value.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/messages"))
        self.assertEqual(headers, {"Content-Type": "application/json",
                                   "Authorization": "Bearer test-token",
                                   "anthropic-version": "2026-10-21"})
        self.assertNotIn(b"test-token", body)

    def test_oauth_rejected_for_other_providers(self):
        for provider in ("local", "openai", "openrouter", "xai"):
            with self.subTest(provider=provider), self.assertRaises(ValueError):
                providers.generate(provider, "test-model", [{"role": "user", "content": "Hello"}],
                                   api_key="test-token", auth_method="oauth")
        self.http.assert_not_called()
        self.https.assert_not_called()

    def test_legacy_request_signature_preserved(self):
        with patch.object(providers, "_request", return_value={"content": [{"type": "text", "text": "ok"}]}) as request:
            providers.generate("anthropic", "claude-test", [{"role": "user", "content": "Hello"}],
                               api_key="test-key")
        self.assertEqual(request.call_args.kwargs, {})
