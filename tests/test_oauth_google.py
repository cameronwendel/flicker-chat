import base64
import hashlib
import json
import os
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from flicker_chat import oauth_google as g, providers

CLIENT = "123-test.apps.googleusercontent.com"
SECRET = "synthetic-secret"
PROJECT = "sample-project"
URI = "http://127.0.0.1:8765/auth/callback"


class GoogleOAuthTests(unittest.TestCase):
    def test_configuration(self):
        env = dict(FLICKER_CHAT_GOOGLE_CLIENT_ID=CLIENT, FLICKER_CHAT_GOOGLE_CLIENT_SECRET=SECRET,
                   FLICKER_CHAT_GOOGLE_PROJECT=PROJECT)
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(g.load().project, PROJECT)
            for project in ("../other", "a", "sample-project/other", "SAMPLE-project", "sample-"):
                os.environ["FLICKER_CHAT_GOOGLE_PROJECT"] = project
                self.assertIsNone(g.load())
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(g.load())

    def test_pkce_and_loopback(self):
        d = g.Driver(CLIENT, SECRET, PROJECT)
        url, context = d.begin(URI, "state", "verifier")
        self.assertIsNone(context)
        self.assertEqual(urlsplit(url).netloc, "accounts.google.com")
        q = parse_qs(urlsplit(url).query)
        expected = base64.urlsafe_b64encode(hashlib.sha256(b"verifier").digest()).rstrip(b"=").decode()
        self.assertEqual(q["code_challenge"], [expected])
        self.assertEqual(q["scope"], [g._SCOPE])
        self.assertEqual(q["redirect_uri"], [URI])
        self.assertNotIn(SECRET, url)
        for uri in ("http://localhost:8765/auth/callback", "https://127.0.0.1:8765/auth/callback",
                    "http://127.0.0.1:8765/other", URI + "?bad=1"):
            with self.assertRaises(ValueError):
                d.begin(uri, "state", "verifier")

    def test_exchange_and_refresh(self):
        initial = dict(access_token="access", refresh_token="refresh", token_type="Bearer",
                       expires_in=3600, scope=g._SCOPE)
        d = g.Driver(CLIENT, SECRET, PROJECT)
        with patch.object(g, "_token", return_value=initial) as token:
            c = d.finish(URI, "verifier", {"code": "code"}, None)
            self.assertEqual(token.call_args.args[0]["code_verifier"], "verifier")
            self.assertEqual(token.call_args.args[0]["redirect_uri"], URI)
            self.assertEqual(c.access_token(), "access")
        c._expires = time.time() - 1
        with patch.object(g, "_token", return_value=dict(access_token="new", token_type="Bearer",
                                                        expires_in=3600)) as token:
            self.assertEqual(c.access_token(), "new")
            self.assertEqual(token.call_args.args[0]["refresh_token"], "refresh")
            self.assertEqual(token.call_count, 1)

    def test_denial_and_invalid_grants(self):
        d = g.Driver(CLIENT, SECRET, PROJECT)
        with patch.object(g, "_token") as token:
            for query in ({"error": "denied"}, {"code": "code", "iss": "https://example.com"}, {}):
                with self.assertRaises(RuntimeError):
                    d.finish(URI, "verifier", query, None)
            token.assert_not_called()
        for data in ({}, dict(access_token="a", refresh_token="r", token_type="Bearer",
                              expires_in=3600, scope="other"),
                     dict(access_token="a", refresh_token="r", token_type="Bearer",
                          expires_in=float("nan"))):
            with self.assertRaises(RuntimeError):
                g._credentials(data)

    def test_token_endpoint_refuses_redirect_and_hides_errors(self):
        with patch("http.client.HTTPSConnection") as https:
            response = https.return_value.getresponse.return_value
            response.status = 307
            with self.assertRaises(RuntimeError) as error:
                g._token({"client_secret": SECRET})
            self.assertNotIn(SECRET, str(error.exception))
            https.assert_called_once_with("oauth2.googleapis.com", timeout=15)
            response.read.assert_not_called()
            response.status = 200
            response.read.return_value = json.dumps({"access_token": "a"}).encode()
            self.assertEqual(g._token({"code": "c"}), {"access_token": "a"})

    @patch("http.client.HTTPSConnection")
    def test_oauth_and_key_use_distinct_gemini_transports(self, https):
        response = https.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps({
            "candidates": [{"content": {"parts": [{"text": "Reply"}]}}],
            "usageMetadata": {"promptTokenCount": 13},
        }).encode()
        messages = [{"role": "user", "content": "Synthetic input"}]
        self.assertEqual(providers.generate("google", "models/gemini-fixture", messages,
                                            api_key="mock-bearer", auth_method="oauth",
                                            billing_project=PROJECT), ("Reply", 13))
        https.assert_called_once_with("aiplatform.googleapis.com", timeout=90)
        method, path, body, headers = https.return_value.request.call_args.args
        self.assertEqual((method, path), ("POST", f"/v1/projects/{PROJECT}/locations/global/"
                                                  "publishers/google/models/gemini-fixture:generateContent"))
        self.assertEqual(headers["Authorization"], "Bearer mock-bearer")
        self.assertNotIn("x-goog-api-key", headers)
        self.assertNotIn(b"mock-bearer", body)
        https.reset_mock()
        with self.assertRaises(ValueError):
            providers.generate("google", "gemini-fixture", messages, api_key="mock-bearer",
                               auth_method="oauth", billing_project="../wrong")
        https.assert_not_called()
        providers.generate("google", "gemini-fixture", messages, api_key="mock-google-key")
        https.assert_called_once_with("generativelanguage.googleapis.com", timeout=90)
        headers = https.return_value.request.call_args.args[3]
        self.assertEqual(headers["x-goog-api-key"], "mock-google-key")
        self.assertNotIn("Authorization", headers)
