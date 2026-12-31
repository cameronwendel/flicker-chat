"""Synthetic end-to-end checks for both opt-in clients. No real sockets."""
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from flicker_chat import __main__ as app
from flicker_chat import backup, egress, headless, memory, owner, providers, runs, runtime_startup, tool_loop, worker
from flicker_chat.settings import Connection


class AgentIntegration(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / "fixture.sqlite3"
        self.lease = self.enterContext(backup.lease(self.path))
        app.initialize(self.path, admission=self.lease, agent_mode=True)
        self.pair = runtime_startup.startup(self.lease)
        self.db = self.enterContext(closing(memory.connect(self.path)))
        self.policy = providers.transport_policy(offline_only=True)

    def verify(self):
        self.pair[0].assert_association(runtime_startup.association(self.lease))

    def cli(self, data):
        output = io.StringIO()
        code = headless.execute(self.db, self.verify, source=io.BytesIO(json.dumps(data).encode()), output=output)
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertTrue(all(line["version"] == 1 for line in lines))
        self.assertEqual(1, sum(line["type"] == "status" for line in lines))
        return code, lines[-1]

    def test_headless_pause_reopen_and_replay(self):
        with patch("socket.socket", side_effect=AssertionError("network")):
            code, waiting = self.cli(dict(operation="submit", submission="one"))
            self.assertEqual(2, code)
            self.assertEqual("waiting", waiting["state"])
            self.assertIn("+    return left + right", waiting["artifacts"][0]["diff"])
            self.assertEqual(3, len(waiting["artifacts"][0]["trace"]))
            proposal = waiting["artifacts"][0]
            self.assertEqual("fixture_v1", proposal["hooks"])
            for step, record in zip(proposal["trace"], proposal["trajectory"]["records"], strict=True):
                self.assertEqual(step["request_sha256"], record["request"]["sha256"])
                self.assertIn("value", record["response"])
            wake = dict(operation="resume", run=waiting["run"], generation=waiting["generation"],
                        digest=runs.events(self.db, waiting["run"])[-1]["artifact_hash"])
            self.assertEqual(3, self.cli(dict(wake, digest="0" * 64))[0])
            code, result = self.cli(wake)
            self.assertEqual(0, code)
            self.assertTrue(result["artifacts"][-1]["undo_exact"])
            self.assertEqual(0, result["artifacts"][-1]["external_tests_run"])
            self.assertEqual(3, self.cli(wake)[0])
            self.assertEqual(1, self.db.execute("SELECT count(*) FROM runs").fetchone()[0])
            self.assertEqual(3, self.cli({"operation":"exec"})[0])

    def test_browser_envelope_only_accepts_rehearsal_fields(self):
        handler = Mock(path="/api/rehearsal")
        data = dict(operation="submit", submission="browser", thread=None, session="a" * 32,
                    revision="test", embedding_revision="test")
        handler.server.rehearsal.failure = False
        request = app.Handler.dispatch
        job = request(handler, self.db, data)
        self.assertEqual("queued", job["state"])
        handler.server.rehearsal.signal.set.assert_called_once()
        with self.assertRaises(ValueError):
            request(handler, self.db, dict(data, files={"x.py": "no"}))
        self.assertEqual(0, self.cli(dict(operation="list"))[0])

    def test_daemon_wakes_sleeps_and_cancels(self):
        service = worker.Worker(lambda: app._open_archive(self.lease), self.verify)
        service.start()
        self.addCleanup(service.close)
        run = worker.request(self.db, dict(operation="submit", submission="test"))["run"]
        service.signal.set()
        deadline = time.monotonic() + 4
        while runs.get(self.db, run)["state"] != "waiting" and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual("waiting", runs.get(self.db, run)["state"])
        self.assertFalse(worker.advance(self.db, self.verify))
        self.assertEqual("cancelled", worker.request(self.db, dict(operation="cancel", run=run))["state"])
        self.assertFalse(service.failure)

    def test_grants_before_network_and_no_credential_in_audit(self):
        requests = []
        def confirm(action, request):
            requests.append((action.capability, request.purpose))
            return True
        local = owner.Owner(self.policy, self.pair, verify=self.verify, confirm=confirm)
        key = "test-only-credential"
        conn = Mock()
        for path, thread, purpose in (("/api/send", "a" * 32, "chat"),
                                      ("/api/models", None, "discovery"),
                                      ("/api/calibrate-embedding", None, "embeddings"),
                                      ("worker", None, "embeddings")):
            with (providers.use_dispatch(local.for_call(path, thread, lambda: "r1")),
                  providers.vector_scope("b"*32 if path == "worker" else None)):
                providers.send_request(conn, "loopback:1234", purpose, "POST", "/v1/models",
                                       b"private fixture", {}, api_key=key if purpose=="chat" else "")
        self.assertEqual(4, conn.request.call_count)
        self.assertEqual({"chat", "discovery", "calibration", "vector_worker"}, {p for _,p in requests})
        self.assertIn(("secret.use", "chat"), requests)
        self.assertFalse(self.pair[0].unresolved())
        for hidden in (key.encode(), b"private fixture"):
            self.assertNotIn(hidden, self.pair[0].path.read_bytes())

    def test_denied_or_changed_before_effect(self):
        conn = Mock()
        revision = ["one"]
        def change(*args):
            revision[0] = "two"
            return True
        for callback in (lambda *args: False, change):
            local = owner.Owner(self.policy, self.pair, verify=self.verify, confirm=callback)
            with providers.use_dispatch(local.for_call("/api/models", None, lambda: revision[0])):
                with self.assertRaises(egress.EgressDenied):
                    providers.send_request(conn, "loopback:1234", "discovery", "GET", "/v1/models", None, {})
        conn.request.assert_not_called()

    def test_connection_preserves_zero_and_omission(self):
        base = Connection()
        params = dict(provider="local", model="fixture", port=1234, context=32768, target=8000, max_output=256)
        plain = base.configure(params)
        self.assertNotIn("controls", plain.public())
        chosen = plain.configure(dict(params, controls=dict(temperature=0, top_p=0, top_k=0)))
        self.assertEqual(dict(temperature=0, top_p=0, top_k=0), chosen.public()["controls"])
        self.assertEqual(chosen.public()["controls"],
                         chosen.generation_options()["resolved_controls"].payload_fragment())
        self.assertEqual(8000, chosen.budget.limit)
        for invalid in ({"temperature": True}, {"top_k": -1}, {"unexpected": "value"}):
            with self.assertRaises(ValueError):
                base.configure(dict(params, controls=invalid))
        with self.assertRaises(ValueError):
            base.configure(dict(params, provider="google", api_key="synthetic-key", controls={"reasoning_effort":"high"}))

    def test_malformed_proposals_cannot_run_forever(self):
        callback = Mock(return_value={"choices": []})
        with self.assertRaisesRegex(ValueError, "Repeated malformed"):
            tool_loop.plan(worker.project(), "repair", callback)
        self.assertEqual(3, callback.call_count)

    def test_real_cli_bundle_and_mismatch_blocks_start(self):
        path = self.root / "separate.sqlite3"
        def invoke(*args, command=None):
            return subprocess.run([sys.executable, "-m", "flicker_chat", *map(str, args)],
                                  input=json.dumps(command), capture_output=True, text=True, timeout=10)
        cli = ["--agent-mode", "--db", path]
        out = invoke(*cli, "--headless", command={"operation":"submit", "submission":"example"})
        self.assertEqual(2, out.returncode, out.stderr)
        waiting = json.loads(out.stdout.splitlines()[-1])
        event = json.loads(out.stdout.splitlines()[-2])["event"]
        bundle = self.root / "bundle"
        self.assertEqual(0, invoke(*cli, "--backup-to", bundle).returncode)
        self.assertNotEqual(0, invoke("--db", self.root/"bad", "--restore-from", bundle/"archive.sqlite3").returncode)
        target = self.root / "fresh.sqlite3"
        self.assertEqual(0, invoke("--agent-mode", "--db", target, "--restore-from", bundle).returncode)
        wake = dict(operation="resume", run=waiting["run"], generation=waiting["generation"],
                    digest=event["artifact_hash"])
        self.assertEqual(0, invoke("--agent-mode","--db",target,"--headless",command=wake).returncode)
        with backup.lease(target) as admission:
            log, _ = runtime_startup.startup(admission)
            log.head.rename(self.root / "held-anchor")
        with patch.object(app,"run_server") as server, patch.object(sys, "argv",
                ["flicker","--agent-mode","--db",str(target)]), self.assertRaises(SystemExit):
            app.main()
        server.assert_not_called()
