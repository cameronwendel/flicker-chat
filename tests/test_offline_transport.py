import io
import json
import sys
import threading
import unittest
from contextlib import closing, redirect_stdout
from email.message import Message
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from flicker_chat import __main__ as app, egress, memory, providers, semantic
from flicker_chat.model_profile import (
    ControlSpec, ModelProfile, Support, resolve,
)
from tests.test_backup import make_archive

_SESSION = "a" * 32
_KEY = "synthetic-provider-credential"
_MESSAGES = [{"role": "user", "content": "synthetic prompt"}]
_EMBEDDING = dict(model="fixture-local", port=1234, profile="plain", revision="unversioned", threshold=.5)


class OfflineTransportTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        self.path = Path(temporary).resolve() / "archive.sqlite3"
        self.thread = make_archive(self.path)
        self.socket = self.enterContext(patch("socket.socket", side_effect=AssertionError("real socket")))
        self.dns = self.enterContext(patch("socket.getaddrinfo", side_effect=AssertionError("real DNS")))
        self.https = self.enterContext(patch("http.client.HTTPSConnection"))
        self.http = self.enterContext(patch("http.client.HTTPConnection"))

    def run_app(self, serve, *extra, offline_only=True):
        class SocketlessServer:
            server_port = 8765

            def __init__(self, address, handler):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def serve_forever(self):
                serve(self)

        argv = ["flicker_chat", "--db", str(self.path)]
        if offline_only:
            argv.append("--offline-only")
        argv.extend(extra)
        with (patch.object(app, "ThreadingHTTPServer", SocketlessServer), patch.object(sys, "argv", argv),
              redirect_stdout(io.StringIO())):
            app.main()

    def request(self, server, path, **fields):
        handler = object.__new__(app.Handler)
        payload = json.dumps({"session": _SESSION, **fields}).encode()
        handler.server = server
        handler.path = path
        handler.headers = Message()
        handler.headers["Host"] = "127.0.0.1:8765"
        handler.headers["Content-Type"] = "application/json"
        handler.headers["Content-Length"] = str(len(payload))
        handler.connection = Mock()
        handler.rfile = io.BytesIO(payload)
        handler.reply = Mock()
        handler.do_POST()
        handler.reply.assert_called_once()
        body, *status = handler.reply.call_args.args
        return (status[0] if status else 200), json.loads(body)

    def configure_chat(self, server, provider, model, key=""):
        status, configuration = self.request(server, "/api/settings", revision=server.sessions.get(_SESSION).revision,
                                             provider=provider, model=model, port=1234, api_key=key,
                                             context=0, max_output=512, target=0)
        self.assertEqual(200, status, configuration)
        return configuration["revision"]

    def assert_no_real_network(self):
        self.socket.assert_not_called()
        self.dns.assert_not_called()

    def test_offline_hosted_send_refuses_before_connection_and_preserves_archive(self):
        before = self.path.read_bytes()

        def serve(server):
            for provider in ("openai", "anthropic", "google", "openrouter"):
                with self.subTest(provider=provider):
                    revision = self.configure_chat(server, provider, "fixture", _KEY)
                    with patch.object(memory, "build", side_effect=AssertionError("began a denied turn")):
                        status, payload = self.request(server, "/api/send", text="synthetic request",
                                                       revision=revision, embedding_revision=server.embedding.revision)
                    self.assertEqual(503, status)
                    self.assertIn("Offline-only", payload["error"])
            # Leaving the request restores the standalone transport's default in this thread.
            providers.check_chat_transport("openai", 1234)

        self.run_app(serve)
        self.assertEqual(before, self.path.read_bytes())
        self.http.assert_not_called()
        self.https.assert_not_called()
        self.assert_no_real_network()

    def test_hosted_chat_still_works_by_default(self):
        response = self.https.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"choices":[{"message":{"content":"Hosted fixture reply"}}]}'

        def serve(server):
            revision = self.configure_chat(server, "openai", "fixture", _KEY)
            status, payload = self.request(server, "/api/send", thread=self.thread, text="synthetic request",
                                           revision=revision, embedding_revision=server.embedding.revision)
            self.assertEqual(200, status, payload)
            self.assertEqual("Hosted fixture reply", payload["turns"][-1]["assistant"])

        self.run_app(serve, offline_only=False)
        self.https.assert_called_once_with("api.openai.com", timeout=90)
        self.http.assert_not_called()
        self.assert_no_real_network()

    def test_loopback_chat_discovery_calibration_and_vectors_share_offline_policy(self):
        with closing(memory.connect(self.path)) as db, db:
            semantic.enqueue(db, self.thread, _EMBEDDING)
        calls = []
        finished = threading.Event()
        worker_failures = []
        real_run_pending = semantic.run_pending

        def connection(host, port, *, timeout):
            self.assertEqual(("127.0.0.1", 1234), (host, port))
            mock = Mock()

            def request(method, path, body, headers):
                calls.append((method, path, threading.current_thread() is threading.main_thread()))
                if path == "/v1/models":
                    payload = {"data": [{"id": "fixture-local"}]}
                elif path == "/v1/chat/completions":
                    payload = {"choices": [{"message": {"content": "Fixture reply"}}]}
                elif path == "/v1/embeddings":
                    size = len(json.loads(body)["input"])
                    payload = {"data": [{"index": index, "embedding": [1, 0]} for index in range(size)]}
                else:
                    self.fail(f"Unexpected loopback path {path!r}")
                response = mock.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps(payload).encode()

            mock.request.side_effect = request
            return mock

        def worker(db, settings):
            try:
                # A probe of the real worker thread must inherit the configured endpoint policy.
                with self.assertRaises(egress.OfflineRefused):
                    providers.check_chat_transport("openai", 1234)
                return real_run_pending(db, settings)
            except Exception as exc:
                worker_failures.append(exc)
                return 0
            finally:
                finished.set()

        def serve(server):
            self.assertTrue(finished.wait(5))
            self.assertFalse(worker_failures)
            self.assertEqual((200, ["fixture-local"]), self.request(server, "/api/models", provider="local", port=1234))
            revision = self.configure_chat(server, "local", "fixture-local")
            status, payload = self.request(server, "/api/send", thread=self.thread, text="synthetic question",
                                           revision=revision, embedding_revision=server.embedding.revision)
            self.assertEqual(200, status, payload)
            self.assertEqual("Fixture reply", payload["turns"][-1]["assistant"])
            self.assertTrue(any(path == "/v1/embeddings" and main for _, path, main in calls))
            examples = [dict(split=split, query=f"query {split} {n}", user=f"source {split} {n}", relevant=bool(n))
                        for split in ("train", "holdout") for n in (0, 1)]
            prior = len(calls)
            status, payload = self.request(server, "/api/calibrate-embedding", embedding=_EMBEDDING, examples=examples)
            self.assertEqual(200, status, payload)
            self.assertIn("holdout", payload)
            self.assertTrue(any(path == "/v1/embeddings" and main for _, path, main in calls[prior:]))

        self.http.side_effect = connection
        with patch.object(semantic, "run_pending", side_effect=worker):
            self.run_app(serve, "--embedding-model", "fixture-local")
        self.assertIn(("POST", "/v1/embeddings", False), calls)
        self.assertIn(("GET", "/v1/models", True), calls)
        self.assertIn(("POST", "/v1/chat/completions", True), calls)
        self.https.assert_not_called()
        self.assert_no_real_network()

    def test_context_restores_default_after_refusal_and_redirects_make_no_second_connection(self):
        offline = providers.transport_policy(offline_only=True)
        with self.assertRaises(egress.OfflineRefused), providers.use_transport_policy(offline):
            providers.generate("openai", "fixture", _MESSAGES, api_key=_KEY)
        self.https.assert_not_called()
        response = self.https.return_value.getresponse.return_value
        response.status = 307
        response.getheader.side_effect = AssertionError("read untrusted redirect Location")
        with self.assertRaisesRegex(egress.RedirectRefused, "HTTP 307"):
            providers.generate("openai", "fixture", _MESSAGES, api_key=_KEY)
        self.https.assert_called_once_with("api.openai.com", timeout=90)
        response.read.assert_not_called()
        response.getheader.assert_not_called()
        self.http.assert_not_called()

        response = self.http.return_value.getresponse.return_value
        response.status = 302
        response.getheader.side_effect = AssertionError("read untrusted redirect Location")
        with self.assertRaisesRegex(egress.RedirectRefused, "HTTP 302"), providers.use_transport_policy(offline):
            semantic._embed("fixture-local", 1234, ["synthetic"])
        self.http.assert_called_once_with("127.0.0.1", 1234, timeout=15)
        self.https.assert_called_once()
        response.read.assert_not_called()
        response.getheader.assert_not_called()
        self.assert_no_real_network()

    def test_nested_transports_cannot_replace_offline_policy(self):
        offline, online = providers.transport_policy(offline_only=True), providers.transport_policy()
        with providers.use_transport_policy(offline):
            with self.assertRaisesRegex(egress.EgressDenied, "cannot be replaced"), providers.use_transport_policy(online):
                self.fail("entered a conflicting policy context")
            with self.assertRaises(egress.OfflineRefused):
                providers.generate("openai", "fixture", _MESSAGES, api_key=_KEY)
        providers.check_chat_transport("openai", 1234)
        self.https.assert_not_called()
        self.assert_no_real_network()

    def test_endpoint_denial_does_not_increment_vector_worker_attempts(self):
        denied = egress.EgressDenied("scope_denied", "Synthetic endpoint denial.")
        with closing(memory.connect(self.path)) as db:
            with db:
                semantic.enqueue(db, self.thread, _EMBEDDING)
            with patch.object(providers, "model_connection", side_effect=denied):
                with self.assertRaises(egress.EgressDenied):
                    semantic.run_pending(db, _EMBEDDING)
            self.assertEqual(0, semantic.status(db, self.thread, _EMBEDDING)["attempts"])
        self.http.assert_not_called()
        self.https.assert_not_called()
        self.assert_no_real_network()

    def test_offline_hosted_chat_with_controls_refuses_before_socket(self):
        profile = ModelProfile(provider="openai", model="fixture")
        controls = resolve(profile, {"temperature": 0.0})
        offline = providers.transport_policy(offline_only=True)
        with self.assertRaises(egress.OfflineRefused), providers.use_transport_policy(offline):
            providers.generate("openai", "fixture", _MESSAGES, api_key=_KEY,
                               profile=profile, resolved_controls=controls)
        self.http.assert_not_called()
        self.https.assert_not_called()
        self.assert_no_real_network()

    def test_invalid_controls_fail_before_socket_when_online(self):
        permissive = ModelProfile(provider="openai", model="fixture")
        controls = resolve(permissive, {"temperature": 2.0})
        strict = ModelProfile(
            provider="openai", model="fixture",
            controls=(ControlSpec("temperature", Support.SUPPORTED, minimum=0.0,
                                  maximum=1.0, range_source="provider"),))
        with self.assertRaisesRegex(ValueError, "temperature") as ctx:
            providers.generate("openai", "fixture", _MESSAGES, api_key=_KEY,
                               profile=strict, resolved_controls=controls)
        self.assertNotIn(_KEY, str(ctx.exception))
        self.http.assert_not_called()
        self.https.assert_not_called()
        self.assert_no_real_network()

    def test_offline_invalid_controls_still_refuse_before_socket(self):
        permissive = ModelProfile(provider="openai", model="fixture")
        controls = resolve(permissive, {"temperature": 2.0})
        strict = ModelProfile(
            provider="openai", model="fixture",
            controls=(ControlSpec("temperature", Support.SUPPORTED, minimum=0.0,
                                  maximum=1.0, range_source="provider"),))
        offline = providers.transport_policy(offline_only=True)
        with self.assertRaises(egress.EgressDenied), providers.use_transport_policy(offline):
            providers.generate("openai", "fixture", _MESSAGES, api_key=_KEY,
                               profile=strict, resolved_controls=controls)
        self.http.assert_not_called()
        self.https.assert_not_called()
        self.assert_no_real_network()

    def test_loopback_discovery_unchanged_without_profile(self):
        response = self.http.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"data":[{"id":"fixture-local"}]}'
        offline = providers.transport_policy(offline_only=True)
        with providers.use_transport_policy(offline):
            self.assertEqual(["fixture-local"], providers.local_models(1234))
        self.http.assert_called_once_with("127.0.0.1", 1234, timeout=5)
        self.http.return_value.request.assert_called_once_with(
            "GET", "/v1/models", None, {"Content-Type": "application/json"})
        self.https.assert_not_called()
        self.assert_no_real_network()
