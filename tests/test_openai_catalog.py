"""Synthetic transport checks for the account-specific ChatGPT model catalog."""

import json
import unittest
from unittest.mock import Mock, patch

from flicker_chat import egress, oauth, oauth_openai, openai_catalog, providers


class OpenAICatalogTests(unittest.TestCase):
    def setUp(self):
        self.https = self.enterContext(patch("http.client.HTTPSConnection"))
        self.connection = self.https.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.credential = Mock(spec=oauth_openai.Credential)
        self.credential.access_token.return_value = "synthetic-access"

    def test_fixed_request_and_visible_slugs_only(self):
        self.response.read.return_value = json.dumps({"models": [
            {"slug": "second", "visibility": "list", "display_name": "Label"},
            {"slug": "hidden", "visibility": "hide"},
            {"slug": "missing"},
            {"slug": "first", "visibility": "list"},
            {"slug": "second", "visibility": "list"},
            {"id": "wrong-field", "visibility": "list"},
            {"slug": "echo-synthetic-access", "visibility": "list"},
            {"slug": "../bad", "visibility": "list"},
            {"slug": "bad id", "visibility": "list"},
            None,
        ]}).encode()
        models = openai_catalog.list_models(self.credential, 1234)
        self.assertEqual([("second", "Label"), ("first", "first")], list(models.items()))
        self.credential.access_token.assert_called_once_with()
        self.https.assert_called_once_with("api.openai.com", timeout=15)
        self.connection.set_debuglevel.assert_called_once_with(0)
        self.connection.request.assert_called_once_with(
            "GET", "/v1/models", None,
            {"Accept": "application/json", "Authorization": "Bearer synthetic-access"})
        self.response.read.assert_called_once_with(1_048_577)
        self.connection.close.assert_called_once()

    def test_unusable_or_sensitive_display_name_falls_back_to_slug(self):
        labels = (None, " ", "x" * 129, "two\nlines", "<script>", "echo synthetic-access", "\u202e", [])
        self.response.read.return_value = json.dumps({"models": [
            {"slug": str(i), "display_name": label, "visibility": "list"} for i, label in enumerate(labels)
        ]}).encode()
        models = openai_catalog.list_models(self.credential, 1234)
        self.assertEqual({str(i): str(i) for i in range(len(labels))}, models)

    def test_no_fallback_or_shared_cache_between_accounts(self):
        other = Mock(spec=oauth_openai.Credential)
        other.access_token.return_value = "synthetic-other"
        self.response.read.side_effect = [
            b'{"models":[{"slug":"one","visibility":"list"}]}',
            b'{"models":[]}',
            b'{"models":[{"slug":"two","visibility":"list"}]}',
        ]
        self.assertEqual({"one": "one"}, openai_catalog.list_models(self.credential, 1234))
        self.assertEqual({}, openai_catalog.list_models(other, 1234))
        self.assertEqual({"two": "two"}, openai_catalog.list_models(self.credential, 1234))
        headers = [call.args[3]["Authorization"] for call in self.connection.request.call_args_list]
        self.assertEqual(["Bearer synthetic-access", "Bearer synthetic-other", "Bearer synthetic-access"], headers)

    def test_rejects_non_chatgpt_or_disconnected_credentials(self):
        for credential in (None, "synthetic-key", oauth.OpenRouterCredential("synthetic-router")):
            with self.assertRaises(ValueError):
                openai_catalog.list_models(credential, 1234)
        self.credential.access_token.return_value = "synthetic-access\n"
        with self.assertRaisesRegex(RuntimeError, "Sign in again"):
            openai_catalog.list_models(self.credential, 1234)
        self.credential.access_token.side_effect = RuntimeError("Disconnected")
        with self.assertRaisesRegex(RuntimeError, "Disconnected"):
            openai_catalog.list_models(self.credential, 1234)
        self.https.assert_not_called()

    def test_offline_agent_and_host_exclusion_precede_refresh(self):
        with (providers.use_transport_policy(providers.transport_policy(offline_only=True)),
              self.assertRaises(egress.OfflineRefused)):
            openai_catalog.list_models(self.credential, 1234)
        with providers.use_transport_policy(egress.EgressPolicy()), self.assertRaises(egress.EgressDenied):
            openai_catalog.list_models(self.credential, 1234)
        dispatch = Mock()
        with providers.use_dispatch(dispatch), self.assertRaises(egress.EgressDenied):
            openai_catalog.list_models(self.credential, 1234)
        dispatch.assert_not_called()
        self.credential.access_token.assert_not_called()
        self.https.assert_not_called()

    def test_catalog_cannot_enable_other_methods_routes_or_generic_discovery(self):
        policy = providers.transport_policy()
        for target, method, path in (
            ("api.openai.com", "POST", "/v1/models"),
            ("api.openai.com", "GET", "/v1/models?more=1"),
            ("api.openai.com", "GET", "/v1/responses"),
            ("api.anthropic.com", "GET", "/v1/models"),
            ("loopback:1234", "GET", "/v1/models"),
        ):
            with self.subTest(target=target, method=method, path=path), self.assertRaises(egress.EgressDenied):
                policy.check_openai_catalog(target, method, path)
        with self.assertRaises(egress.EgressDenied):
            providers._request("openai", 1234, "synthetic-key", "/v1/models")
        self.https.assert_not_called()

    def test_stale_guard_blocks_http_write(self):
        guard = Mock(side_effect=ValueError("Settings changed"))
        with providers.source_guard(guard), self.assertRaisesRegex(ValueError, "Settings changed"):
            openai_catalog.list_models(self.credential, 1234)
        self.connection.request.assert_not_called()
        self.connection.close.assert_called_once()

    def test_redirect_refused_without_reading_headers_or_body(self):
        self.response.status = 307
        with self.assertRaises(egress.RedirectRefused):
            openai_catalog.list_models(self.credential, 1234)
        self.https.assert_called_once()
        self.response.getheader.assert_not_called()
        self.response.read.assert_not_called()
        self.connection.close.assert_called_once()

    def test_bad_catalog_and_excess_bytes_fail_without_echo(self):
        for raw in (b"synthetic-access", b"[]", b'{"data":[]}', b'{"models":false}',
                    b'{"models":[],"error":"synthetic-access"}', b" " * 1_048_577):
            self.response.read.return_value = raw
            with self.assertRaises(RuntimeError) as error:
                openai_catalog.list_models(self.credential, 1234)
            self.assertNotIn("synthetic-access", str(error.exception))

    def test_redacted_http_and_network_errors(self):
        self.response.status = 403
        self.response.read.return_value = b'{"error":{"message":"synthetic-access"}}'
        with self.assertRaisesRegex(RuntimeError, "403") as error:
            openai_catalog.list_models(self.credential, 1234)
        self.assertNotIn("synthetic-access", str(error.exception))
        self.connection.getresponse.side_effect = OSError("synthetic-access")
        with self.assertRaises(RuntimeError) as error:
            openai_catalog.list_models(self.credential, 1234)
        self.assertNotIn("synthetic-access", str(error.exception))
