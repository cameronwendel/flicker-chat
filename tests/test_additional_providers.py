"""Synthetic fixed-endpoint BYOK adapters; all HTTP is mocked."""
import json
import unittest
from unittest.mock import patch

from flicker_chat import egress, providers, quota_metadata, settings
from flicker_chat.model_profile import ControlValues


CASES = {
    "groq": ("api.groq.com", "/openai/v1/chat/completions", "max_completion_tokens", "GROQ_API_KEY"),
    "together": ("api.together.ai", "/v1/chat/completions", "max_tokens", "TOGETHER_API_KEY"),
    "mistral": ("api.mistral.ai", "/v1/chat/completions", "max_tokens", "MISTRAL_API_KEY"),
    "deepseek": ("api.deepseek.com", "/v1/chat/completions", "max_tokens", "DEEPSEEK_API_KEY"),
}
MESSAGES = [{"role": "user", "content": "synthetic question"}]


class AdditionalProviderTests(unittest.TestCase):
    def test_request_usage_and_controls(self):
        for provider, (host, path, limit, env) in CASES.items():
            with self.subTest(provider=provider), patch("http.client.HTTPSConnection") as https:
                response = https.return_value.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps({"choices": [{"message": {"content": "answer"},
                    "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 4,
                    "total_tokens": 13, "prompt_cache_hit_tokens": 3}}).encode()
                events = []
                connection = settings.Connection(provider, "vendor/model", key="fake-key",
                    controls=ControlValues(reasoning_effort="high"))
                with providers.chat_observer(events.append):
                    self.assertEqual(providers.generate(provider, connection.model, MESSAGES, api_key=connection.key,
                                     max_output=42, **connection.generation_options()), ("answer", 9))
                https.assert_called_once_with(host, timeout=90)
                method, actual_path, body, headers = https.return_value.request.call_args.args
                self.assertEqual((method, actual_path), ("POST", path))
                self.assertEqual(json.loads(body), {"model": "vendor/model", "messages": MESSAGES,
                    "stream": False, limit: 42, "reasoning_effort": "high"})
                self.assertEqual(headers["Authorization"], "Bearer fake-key")
                self.assertEqual(settings.KEY_NAMES[provider], env)
                self.assertIn({"total_tokens": 13}, events)
                usage = next(e for e in events if "input_tokens" in e)
                self.assertEqual((usage["input_tokens"], usage["output_tokens"]), (9, 4))
                if provider == "deepseek":
                    self.assertEqual(usage["cached_input_tokens"], 3)
                self.assertEqual(quota_metadata.total_tokens(provider, {"usage": {"prompt_tokens": 9,
                    "completion_tokens": 4}}), 13)

    def test_transport_auth_and_unsupported_controls_fail_closed(self):
        for provider in CASES:
            with self.subTest(provider=provider), patch("http.client.HTTPSConnection") as https:
                with providers.use_transport_policy(providers.transport_policy(offline_only=True)):
                    with self.assertRaises(egress.EgressDenied):
                        providers.generate(provider, "model", MESSAGES, api_key="fake-key")
                with self.assertRaises(ValueError):
                    providers.generate(provider, "model", MESSAGES, api_key="fake-key", auth_method="oauth")
                with self.assertRaises(ValueError):
                    settings.Connection(provider, "model", oauth=object())
                https.assert_not_called()
        for provider in ("groq", "deepseek"):
            with self.subTest(provider=provider):
                self.assertEqual(settings.control_support()[provider]["top_k"], "unsupported")
                with self.assertRaises(ValueError):
                    settings.Connection(provider, "model", key="fake-key", controls=ControlValues(top_k=4))
                with self.assertRaises(ValueError):
                    providers._payload(provider, "model", MESSAGES, 10, {"top_k": 4})

    def test_dispatch_is_bound_to_fixed_destination(self):
        for provider, (host, path, _, _) in CASES.items():
            with self.subTest(provider=provider), patch("http.client.HTTPSConnection") as https:
                def deny(target, purpose, method, request_path, body, key, thread, send):
                    self.assertEqual((target, purpose, method, request_path), (host, "chat", "POST", path))
                    raise egress.EgressDenied("scope_denied", "denied")
                with providers.use_dispatch(deny), self.assertRaises(egress.EgressDenied):
                    providers.generate(provider, "model", MESSAGES, api_key="fake-key")
                https.return_value.request.assert_not_called()

    def test_openrouter_effort_uses_reasoning_object(self):
        _, body = providers._payload("openrouter", "model", MESSAGES, 10, {"reasoning_effort": "high"})
        self.assertEqual(body["reasoning"], {"effort": "high"})
        self.assertNotIn("reasoning_effort", body)

    def test_mistral_chunked_reply_excludes_thinking(self):
        with patch("http.client.HTTPSConnection") as https:
            response = https.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({"choices": [{"message": {"content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "private"}]},
                {"type": "text", "text": "visible"}]}}]}).encode()
            self.assertEqual(providers.generate("mistral", "model", MESSAGES, api_key="fake-key"),
                             ("visible", None))


if __name__ == "__main__":
    unittest.main()
