"""Synthetic regression tests for dispatch, worker and terminal fences."""
import re
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from flicker_chat import backup, egress, memory, owner, policy, runs, runtime_startup, worker
from flicker_chat.__main__ import initialize


class FakeTerminal:
    def __init__(self):
        self.output = bytearray()
        self.last = b""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def fileno(self):
        return 99

    def write(self, data):
        self.last = data
        self.output.extend(data)

    def read(self, size):
        if b"Type view" in self.last:
            return b"view"
        challenge = re.search(rb"Type ([0-9a-f]{6}) to approve", self.last)
        return challenge.group(1) if challenge else b""


class AgentFenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "agent.sqlite3"
        initialize(self.path, agent_mode=True)
        self.admission = self.enterContext(backup.lease(self.path))
        self.pair = runtime_startup.startup(self.admission)

    def verify(self):
        claim = runtime_startup.association(self.admission)
        if claim != self.pair[1]:
            raise RuntimeError("Archive association changed.")
        self.pair[0].assert_association(claim)

    def dispatch(self, guard, body=b'{"text":"hello"}', key=""):
        app = owner.Owner(egress.EgressPolicy(offline_only=True), self.pair,
                          verify=self.verify, confirm=guard)
        sent = []
        def send():
            sent.append(True)
            return "sent"
        result = app._dispatch("loopback:1234", "chat", policy.Scope("session"),
                               lambda: "revision", "POST", "/v1/chat", body, key, send)
        return result, sent

    def test_archive_change_during_confirmation_blocks_dispatch(self):
        sent = []
        def change_identity(action, request):
            if not sent:
                with closing(memory.connect(self.path)) as db, db:
                    db.execute("UPDATE agent_archive_identity SET nonce=?", ("a" * 32,))
                sent.append("changed")
            return True
        with self.assertRaises(RuntimeError):
            self.dispatch(change_identity)
        self.assertEqual(sent, ["changed"])

    def test_expired_claim_during_planning_does_not_stop_worker(self):
        with closing(memory.connect(self.path)) as db:
            run = runs.submit(db, worker.KIND, "expiry-test")
            def expire(check):
                db.execute("UPDATE runs SET lease_ms=0 WHERE id=?", (run,))
                db.commit()
                check()
            with patch.object(worker, "_plan", side_effect=expire):
                self.assertTrue(worker.advance(db, self.verify, run=run))
            self.assertEqual(runs.get(db, run)["state"], "uncertain")
            next_run = runs.submit(db, worker.KIND, "next-test")
            self.assertTrue(worker.advance(db, self.verify, run=next_run))
            self.assertEqual(runs.get(db, next_run)["state"], "waiting")

    def test_terminal_preview_escapes_control_characters(self):
        tty = FakeTerminal()
        body = b'{"text":"hello' + bytes([27]) + b'[31m"}'
        with (patch("builtins.open", return_value=tty),
              patch.object(owner.os, "isatty", return_value=True),
              patch.object(owner.select, "select", return_value=([tty], [], []))):
            result, sent = self.dispatch(owner.terminal_confirm, body)
        self.assertEqual((result, sent), ("sent", [True]))
        self.assertIn(b"Untrusted request data", tty.output)
        self.assertNotIn(b"\x1b", tty.output)
        self.assertIn(b"\\x1b", tty.output)

    def test_known_secret_in_body_blocks_before_dispatch(self):
        with self.assertRaises(egress.EgressDenied):
            self.dispatch(lambda *_: True, b'{"text":"fake-key-1234"}', "fake-key-1234")


if __name__ == "__main__":
    unittest.main()
