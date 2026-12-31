"""Verify OAuth routes, browser-session isolation and the real send entry point."""

import io
import json
import threading
import unittest
from email.message import Message
from http.cookies import SimpleCookie
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from flicker_chat import memory, oauth, oauth_openai, providers
from flicker_chat.__main__ import Handler
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


class BrowserOAuthTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.db.commit()
        self.session = "a" * 32
        self.other = "b" * 32
        self.origin = "http://127.0.0.1:8765"
        self.handler = object.__new__(Handler)
        self.handler.reply = Mock()
        self.handler.server = SimpleNamespace(server_port=8765, writer=threading.Lock(),
                                              sessions=Sessions(Connection()), embedding=EmbeddingConnection(),
                                              transport_policy=providers.transport_policy())
        self.flow = oauth.BrowserOAuth(self.handler.server.sessions, self.handler.server.writer, 8765,
                                      {"openrouter": oauth.OpenRouter()})
        self.handler.server.oauth = self.flow
        self.request = self.enterContext(patch.object(providers, "_request"))
        self.request.return_value = {"key": "synthetic-provider-credential"}
        self.settings = dict(session=self.session, revision=self.config().revision, provider="openrouter",
                             auth_method="oauth", model="example/model", port=1234, context=0,
                             max_output=512, target=0)

    def config(self, session=None):
        return self.handler.server.sessions.get(session or self.session)

    def http_post(self, action, data, origin=None):
        handler = self.handler
        body = json.dumps(data).encode()
        handler.path = "/api/oauth/" + action
        handler.headers = Message()
        handler.headers["Content-Type"] = "application/json"
        handler.headers["Content-Length"] = str(len(body))
        handler.headers["Host"] = "127.0.0.1:8765"
        if origin is not None:
            handler.headers["Origin"] = origin
        handler.read_body = lambda size: body
        handler.do_POST()
        return handler.reply.call_args

    def begin(self):
        args, kwargs = self.http_post("start", self.settings, self.origin)
        payload = json.loads(args[0])
        header, cookie = kwargs["headers"][0]
        self.assertEqual("Set-Cookie", header)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)
        self.assertNotIn("synthetic-provider-credential", str(payload))
        return payload, cookie

    def callback(self, state, cookie=None):
        handler = self.handler
        handler.path = "/auth/callback?state=" + state + "&code=synthetic-code"
        handler.headers = Message()
        handler.headers["Host"] = "127.0.0.1:8765"
        if cookie:
            handler.headers["Cookie"] = cookie
        handler.do_GET()
        args, kwargs = handler.reply.call_args
        self.assertEqual(args, (b"", 303))
        return dict(kwargs["headers"])

    def test_openrouter_sign_in_and_send_without_persisting_credential(self):
        payload, cookie = self.begin()
        url = urlsplit(payload["url"])
        params = parse_qs(url.query)
        self.assertEqual(url.netloc, "openrouter.ai")
        self.assertEqual(params["state"], [payload["state"]])
        self.assertEqual(params["callback_url"], [self.origin + "/auth/callback"])
        self.assertEqual(params["code_challenge_method"], ["S256"])
        name = oauth.cookie_name(payload["state"])
        browser = SimpleCookie(cookie)[name].value
        self.assertEqual(self.callback(payload["state"])["Location"], "/auth/failed")
        self.request.assert_not_called()
        self.assertEqual(self.callback(payload["state"], f"{name}={browser}")["Location"], "/auth/complete")
        self.assertEqual(self.callback(payload["state"], f"{name}={browser}")["Location"], "/auth/failed")
        self.request.assert_called_once()
        provider, port, key, path, body = self.request.call_args.args
        self.assertEqual((provider, port, key, path), ("openrouter", 1234, "", "/api/v1/auth/keys"))
        self.assertEqual(body["code"], "synthetic-code")
        self.assertEqual(body["code_challenge_method"], "S256")
        self.assertNotIn(body["code_verifier"], payload["url"])
        self.assertEqual(self.config(self.other).provider, "offline")
        self.assertEqual(self.flow.status(self.other, payload["state"]), {"status": "expired"})
        current = self.flow.status(self.session, payload["state"])["connection"]
        self.assertEqual(current["auth_method"], "oauth")
        self.assertFalse(current["has_key"])
        self.request.return_value = {"choices": [{"message": {"content": "reply"}}],
                                     "usage": {"prompt_tokens": 18}}
        self.handler.path = "/api/send"
        result = self.handler.dispatch(self.db, dict(session=self.session, revision=current["revision"],
                                                     embedding_revision=self.handler.server.embedding.revision,
                                                     text="Synthetic message"))
        self.assertEqual(result["trace"]["input_tokens"], 18)
        self.assertEqual(self.request.call_args.args[2], "synthetic-provider-credential")
        self.assertNotIn(b"synthetic-provider-credential", self.db.serialize())
        self.assertNotIn("synthetic-provider-credential", json.dumps(result))

    def test_stale_revision_and_cancel_leave_key_in_place(self):
        payload, cookie = self.begin()
        changed = Connection("openrouter", "example/key-model", key="synthetic-api-key")
        self.handler.server.sessions.set(self.session, changed)
        self.assertEqual(self.callback(payload["state"], cookie)["Location"], "/auth/failed")
        self.assertIs(changed, self.config())
        self.request.assert_not_called()
        self.settings["revision"] = changed.revision
        attempt, cookie = self.begin()
        self.flow.cancel(self.other, attempt["state"])
        self.assertEqual(self.flow.status(self.session, attempt["state"]), {"status": "pending"})
        self.flow.cancel(self.session, attempt["state"])
        self.assertEqual(self.callback(attempt["state"], cookie)["Location"], "/auth/failed")
        self.request.assert_not_called()

    def test_origin_and_offline_gates_do_not_start(self):
        for origin in (None, "http://localhost:8765", "https://example.com"):
            args, _ = self.http_post("start", self.settings, origin)
            self.assertEqual(args[1], 403)
        self.handler.server.transport_policy = providers.transport_policy(offline_only=True)
        args, _ = self.http_post("start", self.settings, self.origin)
        self.assertEqual(args[1], 503)
        self.assertIn("Offline-only", json.loads(args[0])["error"])
        self.request.assert_not_called()

    def test_settings_change_during_exchange_does_not_apply_stale_grant(self):
        payload, cookie = self.begin()
        changed = Connection("openrouter", "example/key-model", key="synthetic-api-key")

        def exchange(*args):
            with self.handler.server.writer:
                self.handler.server.sessions.set(self.session, changed)
                self.flow.settings_changed(self.session)
            return {"key": "synthetic-new-grant"}

        self.request.side_effect = exchange
        self.assertEqual(self.callback(payload["state"], cookie)["Location"], "/auth/failed")
        self.assertIs(changed, self.config())
        self.request.assert_called_once()

    def test_callback_never_logs_authorization_code(self):
        self.handler.raw_requestline = b"GET /auth/callback?code=synthetic-code HTTP/1.1"
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.handler.log_message("%s", "synthetic-code")
            self.assertEqual(stderr.getvalue(), "")
        self.assertRaises(ValueError, oauth.parse_callback, "state=" + "a" * 48 + "&code=first&code=second")

    def test_disconnect_drops_local_grant_without_key_admin_access(self):
        payload, cookie = self.begin()
        self.callback(payload["state"], cookie)
        result = self.flow.disconnect(dict(session=self.session, revision=self.config().revision))
        self.assertEqual(result["connection"]["provider"], "offline")
        self.assertFalse(result["revoked"])
        self.request.assert_called_once()

    def connect_plan(self):
        driver = Mock()
        driver.begin.return_value = ("https://auth.openai.com/", None)
        driver.finish.return_value = oauth_openai.Credential(
            driver, "oaiapp_test", "test-user", "synthetic-access", "synthetic-refresh",
            ["resource.invoke", "chatgpt.tokens.use.direct"], float("inf"))
        self.flow.drivers["openai"] = driver
        self.settings.update(provider="openai", model="old-choice", revision=self.config().revision,
                             context=8192, max_output=4096)
        attempt, cookie = self.begin()
        self.assertEqual(self.callback(attempt["state"], cookie)["Location"], "/auth/complete")
        self.assertEqual(self.config().model, "")
        self.https = self.enterContext(patch("http.client.HTTPSConnection")).return_value

    def plan_action(self, action, status=200, **extra):
        data = dict(session=self.session, revision=self.config().revision)
        data.update(extra)
        args, _ = self.http_post(action, data, self.origin)
        self.assertEqual(args[1] if len(args) > 1 else 200, status)
        self.assertNotIn(b"synthetic-access", args[0])
        return json.loads(args[0])

    def load_models(self, slug="test-model"):
        response = io.BytesIO(json.dumps({"models": [
            dict(visibility="hide", slug="hidden"),
            dict(visibility="list", slug=slug, display_name="Test model")
        ]}).encode())
        response.status = 200
        self.https.getresponse.return_value = response
        self.assertEqual(self.plan_action("models"), {"models": [slug], "labels": {slug: "Test model"}})

    def apply_model(self, model="test-model"):
        self.handler.path = "/api/settings"
        return self.handler.dispatch(self.db, dict(self.settings, model=model, revision=self.config().revision))

    def plan_send(self, thread=None):
        self.handler.path = "/api/send"
        return self.handler.dispatch(self.db, dict(
            session=self.session, revision=self.config().revision, thread=thread,
            embedding_revision=self.handler.server.embedding.revision, text="What is 2 + 3?"))

    def plan_reply(self, text="5", terminal=b'{"type":"response.completed"}'):
        event = json.dumps(dict(type="response.output_text.delta", delta=text)).encode()
        response = io.BytesIO(b"data: " + event + b"\n\ndata: " + terminal + b"\n\n")
        response.status = 200
        self.https.getresponse.return_value = response

    def test_plan_check_then_real_send_only_commits_normal_exchange(self):
        self.connect_plan()
        self.load_models()
        self.apply_model()
        self.plan_reply()
        self.assertEqual(self.plan_action("check", thread="ignored"), {"passed": True})
        self.assertEqual(self.db.execute("SELECT count(*) FROM threads").fetchone()[0], 0)
        self.plan_reply()
        result = self.plan_send()
        self.assertEqual([row["assistant"] for row in result["turns"]], ["5"])
        self.assertEqual(result["trace"]["max_output"], 4096)
        self.assertEqual(result["trace"]["messages"][0], {"role": "system", "content": memory.SYSTEM})
        get, probe, chat = self.https.request.call_args_list
        for call in (get, probe, chat):
            self.assertEqual(call.args[3]["Authorization"], "Bearer synthetic-access")
        self.assertEqual(get.args[:2], ("GET", "/v1/models"))
        body = dict(model="test-model", input=[dict(role="user", content="What is 2 + 3?")],
                    stream=True, store=False)
        self.assertEqual(json.loads(probe.args[2]), body)
        self.assertEqual(json.loads(chat.args[2]), dict(body, instructions=memory.SYSTEM))
        self.assertNotIn(b"synthetic-access", self.db.serialize())
        self.assertNotIn("synthetic-refresh", json.dumps(result))
        self.plan_reply("private unexpected response")
        self.assertEqual(self.plan_action("check"), {"passed": False})
        self.https.getresponse.return_value = Mock(status=200)
        self.https.getresponse.return_value.read.return_value = b""
        self.assertTrue(self.plan_action("disconnect")["revoked"])
        self.assertEqual(self.config().provider, "offline")
        self.plan_action("models", 400)
        self.plan_action("check", 400)
        self.request.assert_not_called()

    def test_plan_requires_listed_model_from_current_grant(self):
        self.connect_plan()
        with self.assertRaisesRegex(ValueError, "Choose"):
            self.apply_model()
        with self.assertRaisesRegex(ValueError, "Choose"):
            self.plan_send()
        self.plan_action("check", 400)
        self.https.request.assert_not_called()
        self.load_models()
        with self.assertRaisesRegex(ValueError, "Choose"):
            self.apply_model("hidden")
        self.apply_model()
        self.load_models("other-model")
        with self.assertRaisesRegex(ValueError, "Choose"):
            self.plan_send()
        self.plan_action("check", 400)
        self.assertEqual(self.https.request.call_count, 2)
        self.assertEqual(self.db.execute("SELECT count(*) FROM threads").fetchone()[0], 0)
        self.connect_plan()
        with self.assertRaisesRegex(ValueError, "Choose"):
            self.apply_model("other-model")

    def test_plan_routes_check_session_revision_origin_policy_and_fixed_inputs(self):
        self.connect_plan()
        self.load_models()
        self.apply_model()
        self.https.reset_mock()
        for action in ("models", "check"):
            self.plan_action(action, 400, session=self.other)
            self.plan_action(action, 400, revision=self.config(self.other).revision)
            self.plan_action(action, 400, model="override")
            self.plan_action(action, 400, text="private")
            data = dict(session=self.session, revision=self.config().revision)
            self.assertEqual(self.http_post(action, data).args[1], 403)
            with patch.object(self.handler.server, "owner", object(), create=True):
                self.plan_action(action, 403)
            policy = providers.transport_policy(offline_only=True)
            with (patch.object(self.handler.server, "transport_policy", policy),
                  patch.object(self.config().oauth, "access_token") as token):
                self.plan_action(action, 503)
                token.assert_not_called()
        self.https.request.assert_not_called()

    def test_catalog_discarded_when_settings_change_during_lookup(self):
        self.connect_plan()
        prior = self.config()

        def change():
            self.assertFalse(self.handler.server.writer.locked())
            self.handler.server.sessions.set(self.session, Connection())
            response = io.BytesIO(b'{"models":[{"slug":"stale","visibility":"list"}]}')
            response.status = 200
            return response

        self.https.getresponse.side_effect = change
        self.assertNotIn("stale", str(self.plan_action("models", 400)))
        self.assertFalse(prior.oauth.visible_models)

    def test_older_catalog_cannot_overwrite_a_later_refresh(self):
        self.connect_plan()
        data = dict(session=self.session, revision=self.config().revision)

        def slow_lookup(*args):
            with patch("flicker_chat.openai_catalog.list_models", return_value={"new": "New"}):
                self.assertEqual(self.flow.chatgpt(data)["models"], ["new"])
            return {"stale": "Stale"}

        with patch("flicker_chat.openai_catalog.list_models", side_effect=slow_lookup):
            with self.assertRaisesRegex(ValueError, "newer"):
                self.flow.chatgpt(data)
        with self.assertRaisesRegex(ValueError, "Choose"):
            self.apply_model("stale")
        self.apply_model("new")

    def test_refresh_removing_selected_model_during_inference_blocks_commit(self):
        self.connect_plan()
        self.load_models()
        self.apply_model()

        def generate(*args, **kwargs):
            self.load_models("new")
            return "5", 2

        with patch.object(oauth_openai, "generate", side_effect=generate):
            with self.assertRaisesRegex(ValueError, "Choose"):
                self.plan_send()
        self.assertEqual(self.db.execute("SELECT count(*) FROM threads").fetchone()[0], 0)

    def test_failed_plan_stream_never_saves_partial_exchange(self):
        self.connect_plan()
        self.load_models()
        self.apply_model()
        self.plan_reply("partial", b'{"type":"error","error":{"code":"model_not_found"}}')
        with self.assertRaisesRegex(RuntimeError, "model_not_found"):
            self.plan_send()
        self.assertEqual(self.db.execute("SELECT count(*) FROM threads").fetchone()[0], 0)
        self.plan_reply()
        result = self.plan_send()
        def conversation():
            return [line for line in self.db.iterdump() if not line.startswith('INSERT INTO "chat_attempts"')]

        before = conversation()
        for terminal in (b'{"type":"response.failed"}', b'{"type":"response.incomplete"}', b'invalid'):
            with self.subTest(terminal=terminal):
                self.plan_reply("partial", terminal)
                with self.assertRaises(RuntimeError):
                    self.plan_send(result["current"])
                self.assertEqual(conversation(), before)
                attempt = self.db.execute("SELECT * FROM chat_attempts ORDER BY rowid DESC LIMIT 1").fetchone()
                self.assertEqual(attempt["status"], "dispatch_uncertain")
                self.assertIsNone(attempt["turn_id"])
                self.assertIsNone(attempt["model"])
                self.assertEqual(len(attempt["request_sha256"]), 64)
                self.assertNotIn("partial", str(dict(attempt)))
        self.request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
