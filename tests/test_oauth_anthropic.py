import base64
import hashlib
import io
import os
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from flicker_chat import oauth_anthropic as claude


def tokens(**changes):
    return {"access_token": "access", "refresh_token": "refresh",
            "token_type": "Bearer", "scope": "workspace:inference",
            "expires_in": 3600, "connection_id": "ocon_123", **changes}


class ClaudeOAuthTests(unittest.TestCase):
    def setUp(self):
        self.driver = claude.Driver("clid_123", "uprof_123", secret="secret")

    def test_configuration_is_explicit(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(claude.load())
        env = {"FLICKER_CHAT_CLAUDE_OAUTH_CLIENT_ID": "clid_123",
               "FLICKER_CHAT_CLAUDE_OAUTH_USER_PROFILE_ID": "uprof_123",
               "FLICKER_CHAT_CLAUDE_OAUTH_CLIENT_SECRET": "secret"}
        with patch.dict(os.environ, env, clear=True):
            self.assertIsInstance(claude.load(), claude.Driver)
            os.environ["FLICKER_CHAT_CLAUDE_OAUTH_ASSERTION_FILE"] = "/tmp/assertion"
            self.assertIsNone(claude.load())

    @patch.object(claude, "_post")
    def test_par_and_exchange(self, post):
        post.side_effect = [{"request_uri": "urn:example:request"}, tokens()]
        url, context = self.driver.begin("http://localhost/cb", "state", "verifier")
        target = urlsplit(url)
        self.assertEqual((target.hostname, target.path), ("auth.claude.com", "/oauth/authorize"))
        self.assertEqual(parse_qs(target.query), {"client_id": ["clid_123"], "request_uri": ["urn:example:request"]})
        path, body, status = post.call_args.args
        self.assertEqual((path, status), ("/v1/oauth/par", 201))
        challenge = base64.urlsafe_b64encode(hashlib.sha256(b"verifier").digest()).rstrip(b"=").decode()
        self.assertEqual(body["code_challenge"], challenge)
        self.assertEqual(body["scope"], "billing:attribution")
        self.assertEqual(body["user_profile_id"], "uprof_123")
        cred = self.driver.finish("http://localhost/cb", "verifier",
                                  {"iss": claude._ISSUER, "code": "code"}, context)
        self.assertEqual(cred.access_token(), "access")
        self.assertEqual(post.call_args.args[1]["code_verifier"], "verifier")
        self.assertNotIn("secret", url)

    @patch.object(claude, "_post")
    def test_nonrenewable_connection_expires_without_refresh(self, post):
        cred = claude.Credential(self.driver, tokens(refresh_token=None))
        self.assertEqual(cred.access_token(), "access")
        cred._expires = 0
        with self.assertRaisesRegex(claude.ClaudeOAuthError, "Reconnect"):
            cred.access_token()
        post.assert_not_called()

    @patch.object(claude, "_post")
    def test_bad_callback_never_exchanges(self, post):
        for query in ({"code": "code"}, {"iss": "wrong", "code": "code"},
                      {"iss": claude._ISSUER, "error": "access_denied"},
                      {"iss": claude._ISSUER}):
            with self.assertRaises(claude.ClaudeOAuthError):
                self.driver.finish("http://localhost/cb", "verifier", query, None)
        post.assert_not_called()

    @patch.object(claude, "_post")
    def test_refresh_rotation(self, post):
        cred = claude.Credential(self.driver, tokens())
        cred._expires = 0
        post.return_value = tokens(access_token="new", refresh_token="new-refresh")
        self.assertEqual(cred.access_token(), "new")
        body = post.call_args.args[1]
        self.assertEqual(body["refresh_token"], "refresh")
        self.assertNotIn("scope", body)
        cred._expires = 0
        self.assertEqual(cred.access_token(), "new")
        self.assertEqual(post.call_args.args[1]["refresh_token"], "new-refresh")

    @patch.object(claude, "_post", side_effect=claude.ClaudeOAuthError("failed"))
    def test_ambiguous_refresh_never_reused(self, post):
        cred = claude.Credential(self.driver, tokens())
        cred._expires = 0
        for _ in range(2):
            with self.assertRaises(claude.ClaudeOAuthError):
                cred.access_token()
        self.assertEqual(post.call_count, 1)

    def test_invalid_tokens(self):
        renewable = claude.Driver("clid_123", "uprof_123", secret="secret", renewable=True)
        for result in (tokens(scope="other"), tokens(expires_in=True),
                       tokens(connection_id="wrong"), tokens(refresh_token=None)):
            with self.assertRaises(claude.ClaudeOAuthError):
                claude.Credential(renewable, result)

    def test_assertion_reread(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "assertion")
            driver = claude.Driver("clid_123", "uprof_123", assertion_file=path)
            with open(path, "w") as f:
                f.write("first")
            os.chmod(path, 0o600)
            self.assertEqual(driver._auth()["client_assertion"], "first")
            with open(path, "w") as f:
                f.write("second")
            self.assertEqual(driver._auth()["client_assertion"], "second")

    def test_transport_rejects_redirect_and_oversize(self):
        handler = claude._NoRedirect()
        self.assertIsNone(handler.redirect_request(None, None, 302, "", {}, "https://evil.example"))
        class Response(io.BytesIO):
            status = 200
        with patch.object(claude.request, "build_opener") as build:
            build.return_value.open.return_value = Response(b"x" * (claude._LIMIT + 1))
            with self.assertRaises(claude.ClaudeOAuthError) as err:
                claude._post("/v1/oauth/token", {"secret": "sensitive"}, 200)
            self.assertNotIn("sensitive", str(err.exception))
        with self.assertRaises(claude.ClaudeOAuthError):
            claude._post("https://evil.example", {}, 200)


if __name__ == "__main__":
    unittest.main()
