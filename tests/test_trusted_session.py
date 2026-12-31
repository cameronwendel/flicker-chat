"""Trusted session lifetime: child death, timeout, caps, monitor failure.

Synthetic temporary snapshots only. Cleanup must reap the child and call
monitor.finish() even when a submit, the monitor or the tree-stop fails.
"""
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from flicker_chat import trusted_session
from flicker_chat.projects import ProjectSnapshot
from flicker_chat.resource_watchdog import (
    ResourceExceeded,
    ResourceReceipt,
    ResourceWatchdog,
    SamplingUnavailable,
)

MiB = 1024 * 1024


class FakeMonitor:
    """Records the attached pid; check() can be made to fail deterministically."""

    group_limit = 10**9

    def __init__(self, failure=None, finish_exc=None, receipt_factory=None):
        self.pid = None
        self.finished = []
        self.failure = failure
        self.finish_exc = finish_exc
        self.receipt_factory = receipt_factory

    def ready(self):
        pass

    def attach(self, pgid):
        self.pid = pgid

    def check(self, pgid):
        if self.failure == "sampling":
            raise SamplingUnavailable("synthetic sampling failure")
        if self.failure == "exceeded":
            raise ResourceExceeded("synthetic limit")

    def finish(self, pgid):
        self.finished.append(pgid)
        if self.finish_exc is not None:
            raise self.finish_exc
        if self.receipt_factory is not None:
            return self.receipt_factory(pgid)
        return ResourceReceipt(pgid, 1, 1, self.group_limit, self.group_limit, "completed", 1)


class _SentinelBase(BaseException):
    """Custom BaseException (not an Exception) for cleanup injection."""


class _PrimaryMonitor(FakeMonitor):
    """Monitor whose check() always raises one pre-created instance."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.primary = ResourceExceeded("synthetic limit")

    def check(self, pgid):
        raise self.primary


class FakeActions:
    def __init__(self):
        self.approved = 0
        self.finished = []

    def approve(self, capability, detail):
        self.approved += 1
        return True

    def finish(self, status):
        self.finished.append(status)


class TrustedSessionTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = ProjectSnapshot.create("fixture", {"a.py": "x = 0\n"})

    def run_session(self, codes, monitor=None, actions=None, language="python"):
        monitor = monitor if monitor is not None else FakeMonitor()
        actions = actions if actions is not None else FakeActions()
        output = io.StringIO()
        source = tempfile.TemporaryFile()
        try:
            for code in codes:
                source.write((json.dumps({"code": code}) + "\n").encode())
            source.seek(0)
            result = trusted_session.interact(
                self.snapshot, language, actions, monitor, source, output, root=Path("/tmp"))
            return result, output.getvalue(), monitor, actions
        finally:
            source.close()

    def _run_logging_scenario(self, monitor, actions, holder, *, codes=("print(42)",),
                              audit_exc=None, stop_tree_exc=None,
                              stdin_close_exc=None, stdout_close_exc=None,
                              wait_exc=None, monitor_finish_exc=None):
        """Run interact() with every cleanup step logged.

        Returns (caught, result, log, wrappers). `caught` is whatever
        BaseException escaped interact() (or None on a clean return);
        `result` is the receipt/None returned. The caller owns
        `holder` and must _force_reap() it in a finally block: when the
        code under test fails to reap (injected wait failure), the
        (real) child may still need kill+wait.
        """
        log = []
        wrappers = {}

        class _StreamWrapper:
            def __init__(self, real, label, fail_exc):
                self._real = real
                self._label = label
                self._fail_exc = fail_exc
                self.closed = False

            def fileno(self):
                return self._real.fileno()

            def close(self):
                self.closed = True
                log.append((self._label,))
                real_error = None
                try:
                    self._real.close()
                except BaseException as exc:  # re-raised below if no injection
                    real_error = exc
                if self._fail_exc is not None:
                    raise self._fail_exc
                if real_error is not None:
                    raise real_error

        real_popen = trusted_session.subprocess.Popen
        real_stop_tree = trusted_session.sandbox._stop_tree

        def recording_stop_tree(child):
            log.append(("stop_tree", child.pid))
            if stop_tree_exc is not None:
                raise stop_tree_exc
            return real_stop_tree(child)

        def fake_popen(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            holder["child"] = child
            real_wait = child.wait
            holder["real_wait"] = real_wait
            holder["real_kill"] = child.kill
            wait_state = {"attempted": False}

            def logging_wait(timeout=None):
                log.append(("child_wait", timeout))
                if wait_exc is not None and not wait_state["attempted"]:
                    wait_state["attempted"] = True
                    raise wait_exc
                return real_wait(timeout=timeout)

            def logging_kill(*kill_args, **kill_kwargs):
                log.append(("child_kill",))
                return holder["real_kill"](*kill_args, **kill_kwargs)

            child.wait = logging_wait
            child.kill = logging_kill
            wrappers["stdin"] = _StreamWrapper(child.stdin, "stdin_close", stdin_close_exc)
            wrappers["stdout"] = _StreamWrapper(child.stdout, "stdout_close", stdout_close_exc)
            child.stdin = wrappers["stdin"]
            child.stdout = wrappers["stdout"]
            return child

        real_actions_finish = actions.finish

        def logging_actions_finish(status):
            log.append(("actions_finish", status))
            real_actions_finish(status)
            if audit_exc is not None and status == "failed":
                raise audit_exc

        actions.finish = logging_actions_finish

        real_monitor_finish = monitor.finish

        def logging_monitor_finish(pgid):
            log.append(("monitor_finish", pgid))
            if monitor_finish_exc is not None:
                raise monitor_finish_exc
            return real_monitor_finish(pgid)

        monitor.finish = logging_monitor_finish

        caught = None
        result = None
        with patch.object(trusted_session.subprocess, "Popen", side_effect=fake_popen), \
                patch.object(trusted_session.sandbox, "_stop_tree",
                             side_effect=recording_stop_tree):
            try:
                result, _output, _monitor, _actions = self.run_session(
                    list(codes), monitor=monitor, actions=actions)
            except BaseException as exc:
                caught = exc
        return caught, result, log, wrappers

    def _force_reap(self, holder, monitor):
        """Unconditionally kill/reap the real child (test-side finally)."""
        child = holder.get("child") if holder else None
        pid = getattr(monitor, "pid", None)
        if pid is None and child is not None:
            pid = child.pid
        if pid is not None:
            try:
                os.killpg(pid, 9)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if child is not None:
            real_wait = holder.get("real_wait")
            try:
                if real_wait is not None:
                    real_wait(timeout=2)
                else:
                    child.wait(timeout=2)
            except BaseException:
                pass

    def assert_pid_gone(self, pid):
        self.assertIsNotNone(pid)
        deadline = time.monotonic() + 2
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            if time.monotonic() >= deadline:
                try:
                    os.killpg(pid, 9)
                except (ProcessLookupError, PermissionError):
                    pass
                self.fail(f"session child {pid} leaked")
            time.sleep(0.02)

    def test_normal_commands_share_state_and_cleanup(self):
        receipt, output, monitor, actions = self.run_session(["x = 42", "print(x)"])
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt.reason, "completed")
        lines = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(lines[1]["output"], "42\n")
        self.assertEqual(actions.finished, ["succeeded", "succeeded"])
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_child_death_mid_submit_cleanup(self):
        monitor = FakeMonitor()
        with self.assertRaisesRegex(RuntimeError, "Session exited"):
            self.run_session(["import os; os._exit(3)"], monitor=monitor)
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_sh_child_death_mid_submit_cleanup(self):
        monitor = FakeMonitor()
        with self.assertRaisesRegex(RuntimeError, "Session exited"):
            self.run_session(["exit 3"], monitor=monitor, language="sh")
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_timeout_cleanup(self):
        real_submit = trusted_session._submit

        def fast_submit(child, language, source, monitor, timeout):
            return real_submit(child, language, source, monitor, 0.5)

        monitor = FakeMonitor()
        with patch.object(trusted_session, "_submit", fast_submit):
            with self.assertRaises(TimeoutError):
                self.run_session(["import time; time.sleep(5)"], monitor=monitor)
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_output_cap_cleanup(self):
        monitor = FakeMonitor()
        with self.assertRaisesRegex(RuntimeError, "output limit"):
            self.run_session(["print('x' * 20000)"], monitor=monitor)
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_monitor_sampling_failure_cleanup(self):
        monitor = FakeMonitor(failure="sampling")
        with self.assertRaises(SamplingUnavailable):
            self.run_session(["print(42)"], monitor=monitor)
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_monitor_exceeded_returns_receipt_and_cleans_up(self):
        monitor = FakeMonitor(failure="exceeded")
        actions = FakeActions()
        receipt, output, monitor, actions = self.run_session(
            ["print(42)"], monitor=monitor, actions=actions)
        self.assertIsNotNone(receipt)
        self.assertEqual(actions.finished, ["failed"])
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_stop_tree_failure_unconfirmed_and_direct_kill_cleans_leader(self):
        # Group-kill failure is best-effort direct kill only and marks
        # cleanup unconfirmed: a normal exit raises SamplingUnavailable
        # (never an apparently-successful receipt/None substitute).
        monitor = FakeMonitor()
        with patch.object(trusted_session.sandbox, "_stop_tree",
                          side_effect=OSError("synthetic stop failure")):
            with self.assertRaises(SamplingUnavailable) as caught:
                self.run_session(["print(42)"], monitor=monitor)
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_finish_sampling_unavailable_propagates_as_sampling(self):
        monitor = FakeMonitor(finish_exc=SamplingUnavailable("synthetic finish sampling"))
        with self.assertRaises(SamplingUnavailable) as caught:
            self.run_session(["print(42)"], monitor=monitor)
        self.assertIsInstance(caught.exception.__cause__, SamplingUnavailable)
        self.assertEqual(str(caught.exception.__cause__), "synthetic finish sampling")
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_finish_other_exception_becomes_sampling_unavailable(self):
        monitor = FakeMonitor(finish_exc=RuntimeError("synthetic finish boom"))
        with self.assertRaises(SamplingUnavailable) as caught:
            self.run_session(["print(42)"], monitor=monitor)
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        self.assertEqual(str(caught.exception.__cause__), "synthetic finish boom")
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_unconfirmed_receipt_raises_sampling_unavailable(self):
        def unconfirmed(pgid):
            return ResourceReceipt(pgid, 1, 1, FakeMonitor.group_limit, FakeMonitor.group_limit,
                                   "completed", 1, cleanup_unconfirmed=True,
                                   cleanup_error="PermissionError: errno=1 Operation not permitted")
        monitor = FakeMonitor(receipt_factory=unconfirmed)
        with self.assertRaises(SamplingUnavailable) as caught:
            self.run_session(["print(42)"], monitor=monitor)
        # Q-E4: detail is fixed label + sanitized type only; the
        # receipt cleanup_error text is never copied into the
        # synthesized detail/cause or notes.
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        self.assertEqual(str(caught.exception),
                         "Session cleanup is unconfirmed: RuntimeError")
        self.assertNotIn("PermissionError", str(caught.exception))
        self.assertNotIn("Operation not permitted", str(caught.exception))
        self.assertNotIn("errno=1", str(caught.exception))
        self.assertNotIn("PermissionError", str(caught.exception.__cause__))
        self.assertNotIn("Operation not permitted", str(caught.exception.__cause__))
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_body_failure_primary_preserved_cleanup_noted(self):
        monitor = FakeMonitor(finish_exc=RuntimeError("synthetic finish failure"))
        with patch.object(trusted_session.sandbox, "_stop_tree",
                          side_effect=OSError("synthetic stop failure")):
            with self.assertRaisesRegex(RuntimeError, "Session exited") as caught:
                self.run_session(["import os; os._exit(3)"], monitor=monitor)
        notes = getattr(caught.exception, "__notes__", [])
        joined = "\n".join(notes)
        # Q-E universal type-only: types present, messages absent.
        self.assertIn("OSError", joined)
        self.assertIn("RuntimeError", joined)
        self.assertNotIn("synthetic stop failure", joined)
        self.assertNotIn("synthetic finish failure", joined)
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_resource_exceeded_primary_preserved_finish_sampling_noted(self):
        # F2: ResourceExceeded body + finish() SamplingUnavailable =>
        # ResourceExceeded survives (never a success receipt), cleanup
        # failure attached as a note.
        monitor = FakeMonitor(failure="exceeded",
                              finish_exc=SamplingUnavailable("synthetic finish sampling"))
        actions = FakeActions()
        with self.assertRaises(ResourceExceeded) as caught:
            self.run_session(["print(42)"], monitor=monitor, actions=actions)
        self.assertIs(type(caught.exception), ResourceExceeded)
        self.assertEqual(str(caught.exception), "synthetic limit")
        notes = getattr(caught.exception, "__notes__", [])
        joined = "\n".join(notes)
        # Q-E: type present, secondary message absent; primary preserved.
        self.assertTrue(any("SamplingUnavailable" in note for note in notes), notes)
        self.assertNotIn("synthetic finish sampling", joined)
        self.assertEqual(actions.finished, ["failed"])
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_resource_exceeded_primary_preserved_finish_other_noted(self):
        monitor = FakeMonitor(failure="exceeded",
                              finish_exc=RuntimeError("synthetic finish boom"))
        actions = FakeActions()
        with self.assertRaises(ResourceExceeded) as caught:
            self.run_session(["print(42)"], monitor=monitor, actions=actions)
        self.assertIs(type(caught.exception), ResourceExceeded)
        self.assertEqual(str(caught.exception), "synthetic limit")
        notes = getattr(caught.exception, "__notes__", [])
        joined = "\n".join(notes)
        # Q-E: type present, secondary message absent; primary preserved.
        self.assertTrue(any("RuntimeError" in note for note in notes), notes)
        self.assertNotIn("synthetic finish boom", joined)
        self.assertEqual(actions.finished, ["failed"])
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_resource_exceeded_primary_preserved_stop_tree_failure_noted(self):
        monitor = FakeMonitor(failure="exceeded")
        actions = FakeActions()
        with patch.object(trusted_session.sandbox, "_stop_tree",
                          side_effect=OSError("synthetic stop failure")):
            with self.assertRaises(ResourceExceeded) as caught:
                self.run_session(["print(42)"], monitor=monitor, actions=actions)
        self.assertIs(type(caught.exception), ResourceExceeded)
        self.assertEqual(str(caught.exception), "synthetic limit")
        notes = getattr(caught.exception, "__notes__", [])
        joined = "\n".join(notes)
        # Q-E: OSError type present, strerror/message absent.
        self.assertIn("OSError", joined)
        self.assertNotIn("synthetic stop failure", joined)
        self.assertEqual(actions.finished, ["failed"])
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)  # best-effort direct-kill fallback ran

    def test_resource_exceeded_primary_preserved_unconfirmed_receipt_noted(self):
        def unconfirmed(pgid):
            return ResourceReceipt(pgid, 1, 1, FakeMonitor.group_limit, FakeMonitor.group_limit,
                                   "completed", 1, cleanup_unconfirmed=True,
                                   cleanup_error="PermissionError: errno=1 Operation not permitted")
        monitor = FakeMonitor(failure="exceeded", receipt_factory=unconfirmed)
        actions = FakeActions()
        with self.assertRaises(ResourceExceeded) as caught:
            self.run_session(["print(42)"], monitor=monitor, actions=actions)
        self.assertIs(type(caught.exception), ResourceExceeded)
        self.assertEqual(str(caught.exception), "synthetic limit")
        notes = getattr(caught.exception, "__notes__", [])
        joined = "\n".join(notes)
        # Q-E: fixed unconfirmed label present; receipt cleanup_error
        # text (type/errno/strerror) is not copied into the note.
        self.assertTrue(any("cleanup is unconfirmed" in note for note in notes), notes)
        self.assertNotIn("PermissionError", joined)
        self.assertNotIn("errno=1", joined)
        self.assertNotIn("Operation not permitted", joined)
        self.assertEqual(actions.finished, ["failed"])
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_no_child_returns_none(self):
        receipt, output, monitor, _actions = self.run_session([])
        self.assertIsNone(receipt)
        self.assertEqual(output, "")
        self.assertEqual(monitor.finished, [])

    def test_select_interrupted_retried_within_deadline(self):
        real_select = trusted_session.select.select
        attempts = []
        def flaky(rlist, wlist, xlist, timeout=None):
            if wlist:
                attempts.append(1)
                if len(attempts) <= 2:
                    raise InterruptedError("synthetic interrupt")
            return real_select(rlist, wlist, xlist, timeout)
        monitor = FakeMonitor()
        with patch.object(trusted_session.select, "select", flaky):
            receipt, output, monitor, _actions = self.run_session(["print(42)"], monitor=monitor)
        self.assertIsNotNone(receipt)
        self.assertEqual(json.loads(output.splitlines()[0])["output"], "42\n")
        self.assertGreaterEqual(len(attempts), 3)
        self.assert_pid_gone(monitor.pid)

    def test_select_oserror_becomes_session_exited_chained(self):
        import errno as errno_module
        real_select = trusted_session.select.select
        def failing(rlist, wlist, xlist, timeout=None):
            if wlist:
                raise OSError(errno_module.EIO, "synthetic select failure")
            return real_select(rlist, wlist, xlist, timeout)
        monitor = FakeMonitor()
        with patch.object(trusted_session.select, "select", failing):
            with self.assertRaisesRegex(RuntimeError, "Session exited") as caught:
                self.run_session(["print(42)"], monitor=monitor)
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(caught.exception.__cause__.errno, errno_module.EIO)
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_select_closed_descriptor_valueerror_chained(self):
        real_select = trusted_session.select.select
        def failing(rlist, wlist, xlist, timeout=None):
            if wlist:
                raise ValueError("closed file")
            return real_select(rlist, wlist, xlist, timeout)
        monitor = FakeMonitor()
        with patch.object(trusted_session.select, "select", failing):
            with self.assertRaisesRegex(RuntimeError, "Session exited") as caught:
                self.run_session(["print(42)"], monitor=monitor)
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        self.assertEqual(monitor.finished, [monitor.pid])
        self.assert_pid_gone(monitor.pid)

    def test_group_kill_failure_surviving_descendant_unconfirmed(self):
        monitor = FakeMonitor()
        descendant_pid = None
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "descendant.pid"
            code = (
                "import subprocess,sys\n"
                "from pathlib import Path\n"
                "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(5)'])\n"
                f"Path({str(pidfile)!r}).write_text(str(p.pid))\n"
                "print(p.pid)\n")
            try:
                with patch.object(trusted_session.sandbox, "_stop_tree",
                                  side_effect=OSError("synthetic group kill failure")):
                    with self.assertRaises(SamplingUnavailable) as caught:
                        self.run_session([code], monitor=monitor)
                self.assertIsInstance(caught.exception.__cause__, OSError)
                descendant_pid = int(pidfile.read_text())
                os.kill(descendant_pid, 0)  # descendant survived group-kill failure
                self.assert_pid_gone(monitor.pid)  # leader got best-effort direct kill
            finally:
                if descendant_pid is None and pidfile.exists():
                    try:
                        descendant_pid = int(pidfile.read_text())
                    except ValueError:
                        descendant_pid = None
                if descendant_pid:
                    try:
                        os.kill(descendant_pid, 9)
                    except (ProcessLookupError, PermissionError):
                        pass

    def test_stream_close_failure_does_not_abort_remaining_cleanup(self):
        # One stream close raising a non-OSError/ValueError must not
        # abort the other stream close, wait, or monitor.finish():
        # each cleanup step is attempted independently, the failure is
        # noted/recorded, and (no primary here) it surfaces as
        # SamplingUnavailable chained from the close failure.
        import subprocess as subprocess_module

        class _StreamWrapper:
            def __init__(self, real, fail=False):
                self._real = real
                self._fail = fail
                self.closed = False

            def fileno(self):
                return self._real.fileno()

            def close(self):
                self.closed = True
                real_error = None
                result = None
                try:
                    result = self._real.close()
                except Exception as exc:  # preserve synthetic failure below
                    real_error = exc
                if self._fail:
                    raise RuntimeError("synthetic stdin close failure")
                if real_error is not None:
                    raise real_error
                return result

        real_popen = subprocess_module.Popen
        wrappers = {}

        def fake_popen(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            wrappers["stdin"] = _StreamWrapper(child.stdin, fail=True)
            wrappers["stdout"] = _StreamWrapper(child.stdout)
            child.stdin = wrappers["stdin"]
            child.stdout = wrappers["stdout"]
            return child

        monitor = FakeMonitor()
        with patch.object(trusted_session.subprocess, "Popen", side_effect=fake_popen):
            with self.assertRaises(SamplingUnavailable) as caught:
                self.run_session(["print(42)"], monitor=monitor)
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        # Q-E: helper is universal type-only; sentinel must not appear
        # in the sanitized rendering. Chained cause itself is preserved.
        self.assertEqual(trusted_session._safe_error_text(caught.exception.__cause__),
                         "RuntimeError")
        self.assertNotIn("synthetic stdin close failure",
                         trusted_session._safe_error_text(caught.exception.__cause__))
        self.assertNotIn("synthetic stdin close failure", str(caught.exception))
        self.assertEqual(str(caught.exception.__cause__), "synthetic stdin close failure")
        self.assertTrue(wrappers["stdout"].closed)  # remaining close attempted
        self.assertTrue(wrappers["stdin"].closed)
        self.assertEqual(monitor.finished, [monitor.pid])  # finish still attempted
        self.assert_pid_gone(monitor.pid)

    def test_audit_finish_failure_during_resource_exceeded_still_cleans_up(self):
        # Regression: actions.finish("failed") raising inside the
        # ResourceExceeded handler must not skip cleanup. Every step
        # (tree stop, each stream close, bounded wait, monitor.finish)
        # is attempted independently; the primary ResourceExceeded is
        # preserved with the audit failure noted, and no clean receipt
        # (false success) is returned.
        import subprocess as subprocess_module

        log = []

        class _LoggingActions:
            def __init__(self):
                self.approved = 0
                self.finished = []

            def approve(self, capability, detail):
                self.approved += 1
                return True

            def finish(self, status):
                log.append(("actions_finish", status))
                self.finished.append(status)
                raise RuntimeError("synthetic audit finish failure")

        class _LoggingMonitor(FakeMonitor):
            def finish(self, pgid):
                log.append(("monitor_finish", pgid))
                return super().finish(pgid)

        class _StreamWrapper:
            def __init__(self, real, label):
                self._real = real
                self._label = label
                self.closed = False

            def fileno(self):
                return self._real.fileno()

            def close(self):
                self.closed = True
                log.append((self._label,))
                return self._real.close()

        real_popen = subprocess_module.Popen
        real_stop_tree = trusted_session.sandbox._stop_tree
        wrappers = {}

        def recording_stop_tree(child):
            log.append(("stop_tree", child.pid))
            return real_stop_tree(child)

        def fake_popen(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            real_wait = child.wait

            def logging_wait(timeout=None):
                log.append(("child_wait", timeout))
                return real_wait(timeout=timeout)

            child.wait = logging_wait
            wrappers["stdin"] = _StreamWrapper(child.stdin, "stdin_close")
            wrappers["stdout"] = _StreamWrapper(child.stdout, "stdout_close")
            child.stdin = wrappers["stdin"]
            child.stdout = wrappers["stdout"]
            return child

        monitor = _LoggingMonitor(failure="exceeded")
        actions = _LoggingActions()
        caught = None
        try:
            with patch.object(trusted_session.subprocess, "Popen", side_effect=fake_popen), \
                    patch.object(trusted_session.sandbox, "_stop_tree",
                                 side_effect=recording_stop_tree):
                try:
                    self.run_session(["print(42)"], monitor=monitor, actions=actions)
                except BaseException as exc:
                    caught = exc
            self.assertIs(type(caught), ResourceExceeded, caught)
            self.assertEqual(str(caught), "synthetic limit")
            notes = getattr(caught, "__notes__", [])
            joined = "\n".join(notes)
            # Q-E1: preserve scenario/primary behavior, not the old
            # message assertion. Require audit label + RuntimeError
            # type present; require message/sentinel absent.
            self.assertTrue(any("audit finish" in note and "RuntimeError" in note
                                for note in notes), notes)
            self.assertNotIn("synthetic audit finish failure", joined)
            self.assertNotIn("synthetic audit finish failure", str(caught))
            self.assertEqual(actions.finished, ["failed"])
            self.assertEqual(log, [
                ("actions_finish", "failed"),
                ("stop_tree", monitor.pid),
                ("stdin_close",),
                ("stdout_close",),
                ("child_wait", 2),
                ("monitor_finish", monitor.pid),
            ])
            self.assertTrue(wrappers["stdin"].closed)
            self.assertTrue(wrappers["stdout"].closed)
            self.assertEqual(monitor.finished, [monitor.pid])
            self.assert_pid_gone(monitor.pid)
        finally:
            if monitor.pid is not None:
                try:
                    os.killpg(monitor.pid, 9)
                except (ProcessLookupError, PermissionError, OSError):
                    pass

    def test_audit_finish_baseexceptions_preserve_resource_and_cleanup(self):
        # Q-D(1)/Q-B: audit finish raising KeyboardInterrupt, SystemExit
        # or GeneratorExit (separately) is secondary. The original
        # ResourceExceeded instance stays primary, every cleanup step
        # is attempted, the secondary is noted by TYPE only (sentinel
        # message absent), and no clean receipt is returned.
        cases = [
            ("KeyboardInterrupt", KeyboardInterrupt),
            ("SystemExit", SystemExit),
            ("GeneratorExit", GeneratorExit),
        ]
        for label, exc_type in cases:
            with self.subTest(audit_exc=label):
                sentinel = f"SENTINEL_AUDIT_{label.upper()}"
                monitor = _PrimaryMonitor()
                actions = FakeActions()
                holder = {}
                try:
                    caught, result, log, wrappers = self._run_logging_scenario(
                        monitor, actions, holder,
                        audit_exc=exc_type(sentinel))
                    self.assertIsNone(result)  # no clean receipt
                    self.assertIs(caught, monitor.primary)
                    self.assertIs(type(caught), ResourceExceeded)
                    self.assertEqual(caught.args, ("synthetic limit",))
                    self.assertEqual(str(caught), "synthetic limit")
                    notes = getattr(caught, "__notes__", [])
                    joined = "\n".join(notes)
                    self.assertIn("audit finish", joined)
                    self.assertIn(label, joined)
                    self.assertNotIn(sentinel, joined)
                    self.assertNotIn(sentinel, str(caught))
                    self.assertEqual(actions.finished, ["failed"])
                    self.assertEqual(log, [
                        ("actions_finish", "failed"),
                        ("stop_tree", monitor.pid),
                        ("stdin_close",),
                        ("stdout_close",),
                        ("child_wait", 2),
                        ("monitor_finish", monitor.pid),
                    ])
                    self.assertTrue(wrappers["stdin"].closed)
                    self.assertTrue(wrappers["stdout"].closed)
                    self.assertEqual(monitor.finished, [monitor.pid])
                    self.assert_pid_gone(monitor.pid)
                finally:
                    self._force_reap(holder, monitor)

    def test_cleanup_baseexception_each_step_preserves_primary_and_continues(self):
        # Q-D(2)/Q-C: a custom BaseException injected separately into
        # tree stop, stdin close, stdout close, wait/reap and
        # monitor.finish: every later step is still attempted in the
        # existing order, the primary ResourceExceeded instance
        # remains raised, and the secondary is noted by TYPE only.
        for step in ("tree_stop", "stdin_close", "stdout_close", "wait",
                     "monitor_finish"):
            with self.subTest(cleanup_step=step):
                sentinel = f"SENTINEL_CLEANUP_{step.upper()}"
                inject = _SentinelBase(sentinel)
                kwargs = {}
                if step == "tree_stop":
                    kwargs["stop_tree_exc"] = inject
                elif step == "stdin_close":
                    kwargs["stdin_close_exc"] = inject
                elif step == "stdout_close":
                    kwargs["stdout_close_exc"] = inject
                elif step == "wait":
                    kwargs["wait_exc"] = inject
                else:
                    kwargs["monitor_finish_exc"] = inject
                monitor = _PrimaryMonitor()
                actions = FakeActions()
                holder = {}
                try:
                    caught, result, log, wrappers = self._run_logging_scenario(
                        monitor, actions, holder, **kwargs)
                    self.assertIsNone(result)  # no clean receipt
                    self.assertIs(caught, monitor.primary)
                    self.assertIs(type(caught), ResourceExceeded)
                    self.assertEqual(caught.args, ("synthetic limit",))
                    self.assertEqual(str(caught), "synthetic limit")
                    notes = getattr(caught, "__notes__", [])
                    joined = "\n".join(notes)
                    self.assertIn("_SentinelBase", joined)
                    self.assertNotIn(sentinel, joined)
                    self.assertNotIn(sentinel, str(caught))
                    self.assertEqual(log, [
                        ("actions_finish", "failed"),
                        ("stop_tree", monitor.pid),
                        ("stdin_close",),
                        ("stdout_close",),
                        ("child_wait", 2),
                        ("monitor_finish", monitor.pid),
                    ])
                    self.assertTrue(wrappers["stdin"].closed)
                    self.assertTrue(wrappers["stdout"].closed)
                    if step != "monitor_finish":
                        self.assertEqual(monitor.finished, [monitor.pid])
                    else:
                        # finish raised before recording; attempt is logged above.
                        self.assertEqual(monitor.finished, [])
                    if step != "wait":
                        # Code successfully waited/reaped on these paths.
                        self.assert_pid_gone(monitor.pid)
                finally:
                    self._force_reap(holder, monitor)
                if step == "wait":
                    # Injected wait failure means the code could not reap;
                    # the unconditional finally above reaped it instead.
                    self.assert_pid_gone(monitor.pid)

    def test_body_baseexception_primary_over_cleanup_baseexceptions(self):
        # Q-D(3): body BaseException followed by cleanup BaseExceptions
        # (tree stop and monitor.finish): the body instance remains
        # primary, secondaries are noted by TYPE only (sentinels absent
        # from notes), and every later cleanup step is attempted.
        body_sentinel = "SENTINEL_BODY_PRIMARY"
        stop_sentinel = "SENTINEL_CLEANUP_STOP"
        finish_sentinel = "SENTINEL_CLEANUP_FINISH"
        body_exc = _SentinelBase(body_sentinel)

        class _BodyActions(FakeActions):
            def __init__(self, exc):
                super().__init__()
                self._exc = exc
                self.approve_calls = 0

            def approve(self, capability, detail):
                self.approve_calls += 1
                if self.approve_calls == 2:
                    raise self._exc
                return True

        monitor = FakeMonitor()
        actions = _BodyActions(body_exc)
        holder = {}
        try:
            caught, result, log, wrappers = self._run_logging_scenario(
                monitor, actions, holder,
                codes=("print(42)", "print(43)"),
                stop_tree_exc=_SentinelBase(stop_sentinel),
                monitor_finish_exc=_SentinelBase(finish_sentinel))
            self.assertIsNone(result)
            self.assertIs(caught, body_exc)
            self.assertEqual(caught.args, (body_sentinel,))
            notes = getattr(caught, "__notes__", [])
            joined = "\n".join(notes)
            self.assertIn("_SentinelBase", joined)
            self.assertIn("cleanup", joined)
            self.assertNotIn(stop_sentinel, joined)
            self.assertNotIn(finish_sentinel, joined)
            self.assertEqual(log, [
                ("actions_finish", "succeeded"),
                ("stop_tree", monitor.pid),
                ("stdin_close",),
                ("stdout_close",),
                ("child_wait", 2),
                ("monitor_finish", monitor.pid),
            ])
            self.assertTrue(wrappers["stdin"].closed)
            self.assertTrue(wrappers["stdout"].closed)
            self.assertEqual(actions.finished, ["succeeded"])
            self.assert_pid_gone(monitor.pid)
        finally:
            self._force_reap(holder, monitor)

    def test_ordinary_runtime_audit_finish_sentinel_sanitized_resource_primary(self):
        # Q-E regression 1: ordinary RuntimeError(SENTINEL) from
        # actions.finish("failed") on the ResourceExceeded path.
        # Same primary instance, every cleanup step attempted in
        # order, no clean receipt, audit label + RuntimeError type
        # noted, sentinel absent from secondary notes/primary str.
        sentinel = "SENTINEL_AUDIT_RUNTIME_ORDINARY"
        monitor = _PrimaryMonitor()
        actions = FakeActions()
        holder = {}
        try:
            caught, result, log, wrappers = self._run_logging_scenario(
                monitor, actions, holder, audit_exc=RuntimeError(sentinel))
            self.assertIsNone(result)  # no clean receipt
            self.assertIs(caught, monitor.primary)
            self.assertIs(type(caught), ResourceExceeded)
            self.assertEqual(caught.args, ("synthetic limit",))
            self.assertEqual(str(caught), "synthetic limit")
            notes = getattr(caught, "__notes__", [])
            joined = "\n".join(notes)
            self.assertTrue(any("audit finish" in note and "RuntimeError" in note
                                for note in notes), notes)
            self.assertNotIn(sentinel, joined)
            self.assertNotIn(sentinel, str(caught))
            self.assertEqual(actions.finished, ["failed"])
            self.assertEqual(log, [
                ("actions_finish", "failed"),
                ("stop_tree", monitor.pid),
                ("stdin_close",),
                ("stdout_close",),
                ("child_wait", 2),
                ("monitor_finish", monitor.pid),
            ])
            self.assertTrue(wrappers["stdin"].closed)
            self.assertTrue(wrappers["stdout"].closed)
            self.assertEqual(monitor.finished, [monitor.pid])
            self.assert_pid_gone(monitor.pid)
        finally:
            self._force_reap(holder, monitor)

    def test_ordinary_runtime_cleanup_sentinel_sanitized_both_primaries(self):
        # Q-E regression 2: ordinary RuntimeError(SENTINEL) from a
        # cleanup step, on both the ResourceExceeded-primary path
        # and the generic body-primary path. Primary instance
        # preserved, later steps attempted, no clean receipt,
        # sentinel absent from secondary notes.
        # --- ResourceExceeded primary ---
        sentinel = "SENTINEL_CLEANUP_RUNTIME_RESOURCE"
        monitor = _PrimaryMonitor()
        actions = FakeActions()
        holder = {}
        try:
            caught, result, log, wrappers = self._run_logging_scenario(
                monitor, actions, holder,
                stdin_close_exc=RuntimeError(sentinel))
            self.assertIsNone(result)
            self.assertIs(caught, monitor.primary)
            self.assertIs(type(caught), ResourceExceeded)
            self.assertEqual(caught.args, ("synthetic limit",))
            self.assertEqual(str(caught), "synthetic limit")
            notes = getattr(caught, "__notes__", [])
            joined = "\n".join(notes)
            self.assertIn("RuntimeError", joined)
            self.assertIn("cleanup", joined)
            self.assertNotIn(sentinel, joined)
            self.assertNotIn(sentinel, str(caught))
            self.assertEqual(log, [
                ("actions_finish", "failed"),
                ("stop_tree", monitor.pid),
                ("stdin_close",),
                ("stdout_close",),
                ("child_wait", 2),
                ("monitor_finish", monitor.pid),
            ])
            self.assertTrue(wrappers["stdin"].closed)
            self.assertTrue(wrappers["stdout"].closed)
            self.assertEqual(monitor.finished, [monitor.pid])
            self.assert_pid_gone(monitor.pid)
        finally:
            self._force_reap(holder, monitor)
        # --- generic body primary (ordinary RuntimeError instance) ---
        body_sentinel = "SENTINEL_BODY_RUNTIME_PRIMARY"
        cleanup_sentinel = "SENTINEL_CLEANUP_RUNTIME_BODY"
        body_exc = RuntimeError(body_sentinel)

        class _BodyActions(FakeActions):
            def __init__(self, exc):
                super().__init__()
                self._exc = exc
                self.approve_calls = 0

            def approve(self, capability, detail):
                self.approve_calls += 1
                if self.approve_calls == 2:
                    raise self._exc
                return True

        monitor = FakeMonitor()
        actions = _BodyActions(body_exc)
        holder = {}
        try:
            caught, result, log, wrappers = self._run_logging_scenario(
                monitor, actions, holder,
                codes=("print(42)", "print(43)"),
                stdin_close_exc=RuntimeError(cleanup_sentinel))
            self.assertIsNone(result)
            self.assertIs(caught, body_exc)
            self.assertEqual(caught.args, (body_sentinel,))
            # Primary's own message is separate and preserved;
            # only the secondary cleanup text must be sanitized.
            self.assertEqual(str(caught), body_sentinel)
            notes = getattr(caught, "__notes__", [])
            joined = "\n".join(notes)
            self.assertIn("RuntimeError", joined)
            self.assertIn("cleanup", joined)
            self.assertNotIn(cleanup_sentinel, joined)
            self.assertEqual(log, [
                ("actions_finish", "succeeded"),
                ("stop_tree", monitor.pid),
                ("stdin_close",),
                ("stdout_close",),
                ("child_wait", 2),
                ("monitor_finish", monitor.pid),
            ])
            self.assertTrue(wrappers["stdin"].closed)
            self.assertTrue(wrappers["stdout"].closed)
            self.assertEqual(actions.finished, ["succeeded"])
            self.assertEqual(monitor.finished, [monitor.pid])
            self.assert_pid_gone(monitor.pid)
        finally:
            self._force_reap(holder, monitor)

    def test_oserror_sentinel_strerror_filename_sanitized(self):
        # Q-E regression 3: OSError with sentinel-bearing strerror
        # AND filename as a cleanup secondary. Type noted; none of
        # strerror/filename/args/errno rendering in secondary notes.
        import errno as errno_module

        strerror_sentinel = "SENTINEL_OSERROR_STRERROR"
        filename_sentinel = "SENTINEL_OSERROR_FILENAME"
        os_exc = OSError(errno_module.EIO, strerror_sentinel, filename_sentinel)
        self.assertEqual(os_exc.strerror, strerror_sentinel)
        self.assertEqual(os_exc.filename, filename_sentinel)
        self.assertIn(strerror_sentinel, str(os_exc))  # sanity: bearing
        self.assertIn(filename_sentinel, str(os_exc))
        self.assertEqual(trusted_session._safe_error_text(os_exc), "OSError")
        monitor = _PrimaryMonitor()
        actions = FakeActions()
        holder = {}
        try:
            caught, result, log, wrappers = self._run_logging_scenario(
                monitor, actions, holder, monitor_finish_exc=os_exc)
            self.assertIsNone(result)
            self.assertIs(caught, monitor.primary)
            self.assertEqual(str(caught), "synthetic limit")
            notes = getattr(caught, "__notes__", [])
            joined = "\n".join(notes)
            self.assertIn("OSError", joined)
            self.assertNotIn(strerror_sentinel, joined)
            self.assertNotIn(filename_sentinel, joined)
            self.assertNotIn(str(os_exc), joined)
            self.assertNotIn(repr(os_exc), joined)
            self.assertNotIn(f"errno={errno_module.EIO}", joined)
            self.assertNotIn(strerror_sentinel, str(caught))
            self.assertEqual(log, [
                ("actions_finish", "failed"),
                ("stop_tree", monitor.pid),
                ("stdin_close",),
                ("stdout_close",),
                ("child_wait", 2),
                ("monitor_finish", monitor.pid),
            ])
            self.assertTrue(wrappers["stdin"].closed)
            self.assertTrue(wrappers["stdout"].closed)
            self.assert_pid_gone(monitor.pid)
        finally:
            self._force_reap(holder, monitor)

    def test_timeout_expired_sentinel_argv_sanitized(self):
        # Q-E regression 4: subprocess.TimeoutExpired with
        # sentinel-bearing argv (and message) as a cleanup
        # secondary. Type noted; sentinel/argv/timeout rendering
        # absent from secondary notes.
        import subprocess as subprocess_module

        argv_sentinel = "SENTINEL_TIMEOUT_ARGV"
        flag_sentinel = "SENTINEL_TIMEOUT_FLAG"
        cmd = [argv_sentinel, f"--{flag_sentinel}"]
        te_exc = subprocess_module.TimeoutExpired(
            cmd=cmd, timeout=7, output=argv_sentinel)
        self.assertIn(argv_sentinel, str(te_exc))  # sanity: bearing
        self.assertEqual(trusted_session._safe_error_text(te_exc), "TimeoutExpired")
        monitor = _PrimaryMonitor()
        actions = FakeActions()
        holder = {}
        try:
            caught, result, log, wrappers = self._run_logging_scenario(
                monitor, actions, holder, monitor_finish_exc=te_exc)
            self.assertIsNone(result)
            self.assertIs(caught, monitor.primary)
            self.assertEqual(str(caught), "synthetic limit")
            notes = getattr(caught, "__notes__", [])
            joined = "\n".join(notes)
            self.assertIn("TimeoutExpired", joined)
            self.assertNotIn(argv_sentinel, joined)
            self.assertNotIn(flag_sentinel, joined)
            self.assertNotIn(str(te_exc), joined)
            self.assertNotIn(repr(te_exc), joined)
            self.assertNotIn(repr(cmd), joined)
            self.assertEqual(log, [
                ("actions_finish", "failed"),
                ("stop_tree", monitor.pid),
                ("stdin_close",),
                ("stdout_close",),
                ("child_wait", 2),
                ("monitor_finish", monitor.pid),
            ])
            self.assertTrue(wrappers["stdin"].closed)
            self.assertTrue(wrappers["stdout"].closed)
            self.assert_pid_gone(monitor.pid)
        finally:
            self._force_reap(holder, monitor)

    def test_normal_exit_runtime_cleanup_sentinel_detail_sanitized(self):
        # Q-E regression 5 / Q-E4: normal-exit RuntimeError(SENTINEL)
        # cleanup secondary. SamplingUnavailable remains raised,
        # synthesized detail is fixed label + RuntimeError type
        # only, sentinel absent from detail/notes; chaining to the
        # original cleanup instance is preserved.
        sentinel = "SENTINEL_NORMAL_CLEANUP_RUNTIME"
        inject = RuntimeError(sentinel)
        monitor = FakeMonitor()
        actions = FakeActions()
        holder = {}
        try:
            caught, result, log, wrappers = self._run_logging_scenario(
                monitor, actions, holder, stdin_close_exc=inject)
            self.assertIsNone(result)
            self.assertIs(type(caught), SamplingUnavailable)
            self.assertEqual(str(caught),
                             "Session cleanup is unconfirmed: RuntimeError")
            self.assertIn("cleanup is unconfirmed", str(caught))
            self.assertIn("RuntimeError", str(caught))
            self.assertNotIn(sentinel, str(caught))
            notes = getattr(caught, "__notes__", [])
            joined = "\n".join(notes)
            self.assertNotIn(sentinel, joined)
            # Chaining preserved: cause is the injected instance
            # itself (its own str is traceback content, not detail).
            self.assertIs(caught.__cause__, inject)
            self.assertEqual(str(caught.__cause__), sentinel)
            self.assertEqual(log, [
                ("actions_finish", "succeeded"),
                ("stop_tree", monitor.pid),
                ("stdin_close",),
                ("stdout_close",),
                ("child_wait", 2),
                ("monitor_finish", monitor.pid),
            ])
            self.assertTrue(wrappers["stdin"].closed)
            self.assertTrue(wrappers["stdout"].closed)
            self.assertEqual(monitor.finished, [monitor.pid])
            self.assert_pid_gone(monitor.pid)
        finally:
            self._force_reap(holder, monitor)

    @unittest.skipUnless(sys.platform in ("darwin", "linux"), "RSS backend unavailable")
    def test_real_watchdog_child_death_finishes_group(self):
        with ResourceWatchdog(group_limit_bytes=180 * MiB,
                              aggregate_limit_bytes=240 * MiB, interval=0.02) as monitor:
            with self.assertRaisesRegex(RuntimeError, "Session exited"):
                self.run_session(["import os; os._exit(3)"], monitor=monitor)
            self.assertEqual(monitor._groups, {})


if __name__ == "__main__":
    unittest.main()
