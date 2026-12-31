import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from flicker_chat import sandbox
from flicker_chat.resource_watchdog import ResourceReceipt, SamplingUnavailable


class SandboxTests(unittest.TestCase):
    def test_bounded_stream_tracks_lines_and_edges(self):
        stream = sandbox._BoundedStream(edge=4)
        stream.feed(b"abc\n")
        stream.feed(b"def\nghi")
        summary = stream.summary(True)
        self.assertEqual((summary.head, summary.tail), ("abc\n", "\nghi"))
        self.assertEqual((summary.bytes_seen, summary.lines_seen), (11, 3))
        self.assertTrue(summary.truncated)
        self.assertFalse(stream.summary(False).complete)

    def test_unsupported_and_nested_never_launch(self):
        with patch.object(sandbox.sys, "platform", "linux"), patch.object(
                sandbox, "_run", side_effect=AssertionError("unexpected launch")):
            self.assertFalse(sandbox.probe().passed)
        with patch.object(sandbox.sys, "platform", "darwin"), patch.object(
                sandbox.os.path, "isfile", return_value=True), patch.dict(
                os.environ, {"FLICKER_SANDBOX_ACTIVE": "1"}), patch.object(
                sandbox, "_run", side_effect=AssertionError("unexpected launch")):
            self.assertEqual(sandbox.probe().reason, "nested_sandbox")

    def test_reopened_rehearsal_matches_fixed_grader_inputs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from case_studies import agent_sandbox
        with TemporaryDirectory() as directory:
            original, edited, proposal = agent_sandbox._rehearse(Path(directory) / "fixture.sqlite3")
        self.assertEqual(64, len(proposal))
        self.assertIn("return left - right", original.content("arithmetic.py"))
        self.assertIn("return left + right", edited.content("arithmetic.py"))

    def test_live_fixed_synthetic_probe_fails_closed_or_passes_all_checks(self):
        result = sandbox.probe()
        if result.passed:
            self.assertTrue(all(dict(result.checks).values()))
            self.assertEqual(set(dict(result.checks)), {
                "control", "outside_read", "home_read", "outside_write", "inside_write",
                "network", "minimal_env", "descendant", "timeout", "output_limit", "tree_cleanup"})
        else:
            self.assertNotEqual(result.reason, "passed")


class _FakeMonitor:
    """Recording monitor for injected _run cleanup faults (Q7b)."""

    def __init__(self, *, finish_exc=None, attach_exc=None, receipt_factory=None):
        self.attached = []
        self.finished = []
        self.pid = None
        self._finish_exc = finish_exc
        self._attach_exc = attach_exc
        self._receipt_factory = receipt_factory

    def ready(self):
        pass

    def attach(self, pid):
        self.attached.append(pid)
        self.pid = pid
        if self._attach_exc is not None:
            raise self._attach_exc

    def finish(self, pid):
        self.finished.append(pid)
        if self._finish_exc is not None:
            raise self._finish_exc
        if self._receipt_factory is not None:
            return self._receipt_factory(pid)
        return ResourceReceipt(pid, 1, 1, 10**9, 10**9, "completed", 1)


def _stop_then_raise(process):
    try:
        os.killpg(process.pid, 9)
    except ProcessLookupError:
        pass
    raise OSError("synthetic stop failure")


def _stop_raise_only(process):
    raise OSError("synthetic stop failure")


class RunPreservationTests(unittest.TestCase):
    """Q7b: sandbox._run primary preservation, independent finish()."""

    def _call_run(self, monitor, cancel=None, code="import time; time.sleep(5)"):
        with tempfile.TemporaryDirectory() as cwd:
            return sandbox._run([sys.executable, "-I", "-S", "-B", "-c", code],
                                cwd=cwd, env={"PATH": "/usr/bin:/bin"}, timeout=8,
                                output_limit=4096, cancel=cancel, monitor=monitor)

    def _kill_quietly(self, pid):
        # Kill and reap unconditionally: a bare SIGKILL leaves a zombie
        # (and a still-running Popen warning when its handle is GC'd).
        # Bounded WNOHANG polls handle already-reaped children.
        if not pid:
            return
        try:
            os.kill(pid, 9)
        except (ProcessLookupError, PermissionError):
            pass
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                done, _status = os.waitpid(pid, os.WNOHANG)
            except (ChildProcessError, OSError):
                return
            if done == pid:
                return
            time.sleep(0.01)
        try:
            os.waitpid(pid, 0)
        except (ChildProcessError, OSError):
            pass

    def test_body_primary_preserved_finish_failure_noted(self):
        monitor = _FakeMonitor(finish_exc=SamplingUnavailable("synthetic finish sampling"))
        def cancel():
            raise ValueError("synthetic body failure")
        with self.assertRaises(ValueError) as caught:
            self._call_run(monitor, cancel=cancel)
        self.assertEqual(str(caught.exception), "synthetic body failure")
        notes = getattr(caught.exception, "__notes__", [])
        self.assertTrue(any("SamplingUnavailable" in note for note in notes), notes)
        self.assertTrue(any("synthetic finish sampling" in note for note in notes), notes)
        self.assertEqual(monitor.finished, monitor.attached)
        self.assertEqual(len(monitor.finished), 1)

    def test_body_baseexception_preserved_stop_and_finish_failures_noted(self):
        monitor = _FakeMonitor(finish_exc=RuntimeError("synthetic finish boom"))
        def cancel():
            raise KeyboardInterrupt("synthetic interrupt")
        with patch.object(sandbox, "_stop_tree", side_effect=_stop_then_raise):
            with self.assertRaises(KeyboardInterrupt) as caught:
                self._call_run(monitor, cancel=cancel)
        self.assertEqual(str(caught.exception), "synthetic interrupt")
        notes = getattr(caught.exception, "__notes__", [])
        self.assertTrue(any("synthetic stop failure" in note for note in notes), notes)
        self.assertTrue(any("synthetic finish boom" in note for note in notes), notes)
        self.assertEqual(monitor.finished, monitor.attached)

    def test_attach_primary_preserved_stop_failure_noted_finish_not_attempted(self):
        monitor = _FakeMonitor(attach_exc=ValueError("synthetic attach failure"))
        with patch.object(sandbox, "_stop_tree", side_effect=_stop_then_raise):
            with self.assertRaises(ValueError) as caught:
                self._call_run(monitor, cancel=lambda: True)
        self.assertEqual(str(caught.exception), "synthetic attach failure")
        notes = getattr(caught.exception, "__notes__", [])
        self.assertTrue(any("synthetic stop failure" in note for note in notes), notes)
        # Never attached, so finish must not be claimed/attempted; the
        # child was still tree-stopped and reaped by cleanup.
        self.assertEqual(monitor.finished, [])
        self.assertEqual(len(monitor.attached), 1)
        self.assertIsNotNone(monitor.pid)
        with self.assertRaises(ProcessLookupError):
            os.kill(monitor.pid, 0)

    def test_no_primary_stop_failure_still_attempts_finish(self):
        monitor = _FakeMonitor()
        with patch.object(sandbox, "_stop_tree", side_effect=_stop_then_raise):
            with self.assertRaisesRegex(OSError, "synthetic stop failure"):
                self._call_run(monitor, cancel=lambda: True)
        self.assertEqual(monitor.finished, monitor.attached)
        self.assertEqual(len(monitor.finished), 1)

    def test_stop_and_wait_failure_still_attempts_finish(self):
        monitor = _FakeMonitor(finish_exc=SamplingUnavailable("synthetic finish sampling"))
        calls = []
        def cancel():
            calls.append(1)
            return len(calls) >= 2  # break the loop on the second poll
        try:
            with patch.object(sandbox, "_stop_tree", side_effect=_stop_raise_only):
                with self.assertRaises(OSError) as caught:
                    self._call_run(monitor, cancel=cancel)
            # First cleanup failure (stop) propagates; wait's
            # TimeoutExpired and finish's failure are notes on it.
            self.assertIn("synthetic stop failure", str(caught.exception))
            notes = getattr(caught.exception, "__notes__", [])
            self.assertTrue(any("TimeoutExpired" in note for note in notes), notes)
            self.assertTrue(any("synthetic finish sampling" in note for note in notes), notes)
            # Secondary notes are sanitized: no argv/code leakage from
            # the TimeoutExpired (whose str() embeds the command).
            joined = "\n".join(notes)
            self.assertNotIn("time.sleep", joined)
            self.assertNotIn(sys.executable, joined)
            self.assertEqual(monitor.finished, monitor.attached)
        finally:
            self._kill_quietly(monitor.pid)  # stop never landed; kill directly

    def test_no_primary_finish_failure_propagates(self):
        monitor = _FakeMonitor(finish_exc=SamplingUnavailable("synthetic finish sampling"))
        with self.assertRaises(SamplingUnavailable) as caught:
            self._call_run(monitor, cancel=lambda: True)
        self.assertIn("synthetic finish sampling", str(caught.exception))
        self.assertEqual(monitor.finished, monitor.attached)

    def test_body_primary_preserved_unconfirmed_receipt_noted(self):
        def unconfirmed(pid):
            return ResourceReceipt(pid, 1, 1, 10**9, 10**9, "completed", 1,
                                   cleanup_unconfirmed=True,
                                   cleanup_error="PermissionError: errno=1 synthetic")
        monitor = _FakeMonitor(receipt_factory=unconfirmed)
        def cancel():
            raise ValueError("synthetic body failure")
        with self.assertRaises(ValueError) as caught:
            self._call_run(monitor, cancel=cancel)
        self.assertEqual(str(caught.exception), "synthetic body failure")
        notes = getattr(caught.exception, "__notes__", [])
        self.assertTrue(any("unconfirmed" in note for note in notes), notes)
        self.assertTrue(any("PermissionError" in note for note in notes), notes)
        self.assertEqual(monitor.finished, monitor.attached)

    def test_body_primary_preserved_cleanup_error_and_unconfirmed_receipt_noted(self):
        # Both details are noted independently: a cleanup (stop)
        # failure does not suppress the unconfirmed-receipt note.
        def unconfirmed(pid):
            return ResourceReceipt(pid, 1, 1, 10**9, 10**9, "completed", 1,
                                   cleanup_unconfirmed=True,
                                   cleanup_error="PermissionError: errno=1 synthetic")
        monitor = _FakeMonitor(receipt_factory=unconfirmed)
        def cancel():
            raise ValueError("synthetic body failure")
        try:
            with patch.object(sandbox, "_stop_tree", side_effect=_stop_raise_only):
                with self.assertRaises(ValueError) as caught:
                    self._call_run(monitor, cancel=cancel)
        finally:
            self._kill_quietly(monitor.pid)  # stop never landed; kill directly
        self.assertEqual(str(caught.exception), "synthetic body failure")
        notes = getattr(caught.exception, "__notes__", [])
        self.assertTrue(any("synthetic stop failure" in note for note in notes), notes)
        self.assertTrue(any("unconfirmed" in note for note in notes), notes)
        self.assertTrue(any("PermissionError" in note for note in notes), notes)
        joined = "\n".join(notes)
        self.assertNotIn("time.sleep", joined)
        self.assertNotIn(sys.executable, joined)
        self.assertEqual(monitor.finished, monitor.attached)

    def test_clean_return_preserves_unconfirmed_receipt_intact(self):
        def unconfirmed(pid):
            return ResourceReceipt(pid, 1, 1, 10**9, 10**9, "completed", 3,
                                   cleanup_unconfirmed=True,
                                   cleanup_error="PermissionError: errno=1 synthetic")
        monitor = _FakeMonitor(receipt_factory=unconfirmed)
        result = self._call_run(monitor, code="print(42)")
        self.assertEqual(result.exit_code, 0)
        self.assertIn("42", result.stdout.head)
        receipt = result.resource_receipt
        self.assertEqual(receipt.pgid, monitor.pid)
        self.assertEqual(receipt.reason, "completed")
        self.assertTrue(receipt.cleanup_unconfirmed)
        self.assertIn("PermissionError", receipt.cleanup_error)
        self.assertEqual(monitor.finished, [monitor.pid])

    def test_clean_return_preserves_completed_receipt(self):
        monitor = _FakeMonitor()
        result = self._call_run(monitor, code="print(42)")
        self.assertEqual(result.exit_code, 0)
        receipt = result.resource_receipt
        self.assertEqual(receipt.pgid, monitor.pid)
        self.assertEqual(receipt.reason, "completed")
        self.assertFalse(receipt.cleanup_unconfirmed)
        self.assertEqual(monitor.finished, [monitor.pid])


if __name__ == "__main__":
    unittest.main()
