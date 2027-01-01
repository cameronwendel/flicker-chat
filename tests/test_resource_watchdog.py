"""Fixed synthetic processes only. RSS limits are sampled, not hard ceilings."""
import errno
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from flicker_chat import resource_watchdog as resource, sandbox

MiB = 1024 * 1024


@unittest.skipUnless(sys.platform in ("darwin", "linux"), "RSS backend unavailable")
class ResourceWatchdogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cwd = Path(temp.name)

    def run_python(self, monitor, code, timeout=5):
        return sandbox._run([sys.executable, "-I", "-S", "-B", "-c", code],
                            cwd=self.cwd, env={"PATH": "/usr/bin:/bin"},
                            timeout=timeout, output_limit=4096, monitor=monitor)

    def _kill_child(self, child):
        try:
            if child.poll() is None:
                child.kill()
        except Exception:
            pass
        try:
            child.wait(timeout=3)
            return
        except Exception:
            pass
        # Unconditional reap attempt independent of the Popen wait:
        # bounded WNOHANG polls handle already-reaped children.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                done, _status = os.waitpid(child.pid, os.WNOHANG)
            except (ChildProcessError, OSError):
                return
            if done == child.pid:
                return
            time.sleep(0.01)

    def _close_quietly(self, monitor):
        try:
            monitor.close()
        except Exception:
            pass

    def _wait_until(self, predicate, timeout=3, description="condition"):
        deadline = time.monotonic() + timeout
        while True:
            try:
                if predicate():
                    return
            except (OSError, ValueError):
                pass
            self.assertLess(time.monotonic(), deadline,
                            f"{description} never became true")
            time.sleep(0.02)

    def _spawn(self, fn):
        outcome = {}

        def runner():
            try:
                outcome["value"] = fn()
            except BaseException as exc:  # captured for main-thread assertion
                outcome["error"] = exc

        thread = threading.Thread(target=runner, daemon=True)
        thread.start()
        return thread, outcome

    def _leader_is_zombie(self, pid):
        try:
            data = Path(f"/proc/{pid}/stat").read_bytes()
        except OSError:
            return False
        try:
            return data.rsplit(b")", 1)[-1].split()[0] == b"Z"
        except (IndexError, ValueError):
            return False

    def _wait_zombie_only(self, pid):
        def ready():
            if sys.platform == "darwin":
                evidence = resource._macos_group_evidence(pid)
                return (evidence.complete and not evidence.errors
                        and evidence.sampled == 0 and evidence.gone >= 1)
            return self._leader_is_zombie(pid)

        self._wait_until(ready, description="leader never became zombie-only")

    def _wait_zombie_leader_live_descendant(self, pid, descendant_pid):
        def ready():
            if sys.platform == "darwin":
                evidence = resource._macos_group_evidence(pid)
                return (evidence.complete and not evidence.errors
                        and evidence.sampled >= 1 and evidence.gone >= 1)
            if not self._leader_is_zombie(pid):
                return False
            try:
                os.kill(descendant_pid, 0)
            except (ProcessLookupError, PermissionError):
                return False
            return True

        self._wait_until(ready, description="zombie-leader topology never formed")

    def _wait_pid_gone(self, pid):
        def gone():
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            return False

        self._wait_until(gone, description=f"pid {pid} never exited")

    def _wait_reason(self, monitor, pid, reason, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with monitor._lock:
                group = monitor._groups.get(pid)
                if group is not None and group.reason == reason:
                    return
            time.sleep(0.02)
        self.fail(f"group {pid} never reached reason {reason!r}")

    def _signal0_eperm(self, pgid):
        # Patch only the non-destructive signal-0 probe for one group;
        # real SIGKILL delivery is preserved for cleanup paths.
        real_killpg = os.killpg
        def fake(target, sig):
            if target == pgid and sig == 0:
                raise PermissionError(errno.EPERM, "Operation not permitted")
            return real_killpg(target, sig)
        return patch("os.killpg", side_effect=fake)

    def _evidence(self, evidence):
        # Deterministic injected Q7a evidence (macOS hook). Callers on
        # non-darwin hosts patch resource.sys.platform to "darwin".
        return patch.object(resource, "_macos_group_evidence", return_value=evidence)

    def _group_state(self, monitor, pid):
        with monitor._lock:
            group = monitor._groups.get(pid)
            return None if group is None else (
                group.reason, group.samples, group.peak,
                group.cleanup_unconfirmed, group.no_live_member_observed)

    def _group_markers(self, monitor, pid):
        with monitor._lock:
            group = monitor._groups.get(pid)
            return None if group is None else (
                group.kill_accepted, group.group_absent, group.kill_reserved)

    def _set_group_fields(self, monitor, pid, **fields):
        # Deterministic finish-branch setup for the Q8a non-macOS
        # tests: write receipt-mapping state directly so zero-sample /
        # sticky-reason / sticky-cleanup cases are isolated from
        # sampling and kill timing. Those tests use interval=5
        # monitors, so no background tick interleaves with the writes.
        with monitor._lock:
            group = monitor._groups[pid]
            for name, value in fields.items():
                setattr(group, name, value)

    def test_normal_and_descendant_rss(self):
        child = "import time; x=bytearray(32*1024**2); time.sleep(0.4)"
        code = ("import subprocess,sys; "
                f"subprocess.run([sys.executable,'-I','-S','-B','-c',{child!r}],check=True)")
        with resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                       interval=0.02) as monitor:
            result = self.run_python(monitor, code)
        receipt = result.resource_receipt
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(receipt.reason, "completed")
        self.assertGreater(receipt.samples, 0)
        self.assertGreater(receipt.peak_group_bytes, 32*MiB)

    def test_group_overrun_terminated(self):
        code = "import time; x=bytearray(64*1024**2); time.sleep(3)"
        with resource.ResourceWatchdog(group_limit_bytes=48*MiB, aggregate_limit_bytes=200*MiB,
                                       interval=0.02) as monitor:
            result = self.run_python(monitor, code)
        receipt = result.resource_receipt
        self.assertEqual(receipt.reason, "group_limit")
        self.assertGreater(receipt.peak_group_bytes, receipt.group_limit_bytes)
        self.assertNotEqual(result.exit_code, 0)
        self.assertFalse(result.timed_out)

    def test_overrun_kills_descendant_before_late_write(self):
        marker = self.cwd / "late"
        child = (f"import time; from pathlib import Path; x=bytearray(64*1024**2); "
                 f"time.sleep(0.7); Path({str(marker)!r}).write_text('late')")
        parent = ("import subprocess,sys,time; "
                  f"subprocess.Popen([sys.executable,'-I','-S','-B','-c',{child!r}]); time.sleep(3)")
        with resource.ResourceWatchdog(group_limit_bytes=48*MiB, aggregate_limit_bytes=200*MiB,
                                       interval=0.02) as monitor:
            result = self.run_python(monitor, parent)
        self.assertEqual(result.resource_receipt.reason, "group_limit")
        time.sleep(0.8)
        self.assertFalse(marker.exists())

    def test_aggregate_kills_concurrent_groups(self):
        code = "import time; x=bytearray(48*1024**2); time.sleep(3)"
        with resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=85*MiB,
                                       interval=0.02) as monitor:
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: self.run_python(monitor, code), range(2)))
        for result in results:
            self.assertEqual(result.resource_receipt.reason, "aggregate_limit")
            self.assertGreater(result.resource_receipt.peak_aggregate_bytes, 85*MiB)
            self.assertNotEqual(result.exit_code, 0)

    def test_macos_startup_probes_self_but_managed_samples_require_every_member(self):
        import ctypes

        class TaskInfo(ctypes.Structure):
            _fields_ = [("resident_size", ctypes.c_uint64)]

        pgid, own = os.getpgrp(), os.getpid()
        protected = own + 1

        def list_pids(kind, group, pids, size):
            pids[0], pids[1] = own + 1, own
            return 2 * ctypes.sizeof(ctypes.c_int)

        def task_info(pid, flavor, arg, info, size):
            if pid == protected:
                ctypes.set_errno(errno.EPERM)
                return 0
            return size

        api = (list_pids, task_info, TaskInfo)
        with patch.object(resource.sys, "platform", "darwin"), \
                patch.object(resource, "_macos_api", return_value=api), \
                patch.object(os, "getpgid", return_value=pgid):
            with resource.ResourceWatchdog(group_limit_bytes=MiB, aggregate_limit_bytes=MiB):
                with self.assertRaises(resource.SamplingUnavailable):
                    resource._samples((pgid,))
            protected = own
            with self.assertRaises(resource.SamplingUnavailable):
                with resource.ResourceWatchdog(group_limit_bytes=MiB, aggregate_limit_bytes=MiB):
                    self.fail("Started without a usable self sample")

    def test_sampling_failure_kills_registered_process(self):
        failed = threading.Event()
        sample = resource._samples
        def sample_or_fail(pgids=(), **kwargs):
            if failed.is_set():
                raise resource.SamplingUnavailable("synthetic failure")
            return sample(pgids, **kwargs)
        with patch.object(resource, "_samples", side_effect=sample_or_fail):
            with resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                           interval=0.02) as monitor:
                child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                          "import time; time.sleep(5)"], start_new_session=True)
                try:
                    monitor.attach(child.pid)
                    failed.set()
                    child.wait(timeout=3)
                    with self.assertRaises(resource.SamplingUnavailable):
                        monitor.check(child.pid)
                    receipt = monitor.finish(child.pid)
                    self.assertEqual(receipt.reason, "sampling_failed")
                finally:
                    if child.poll() is None:
                        child.kill()
                    child.wait()

    def test_close_terminates_attached_group(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            monitor.close()
            child.wait(timeout=3)
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertFalse(receipt.cleanup_unconfirmed)
            self.assertIsNone(receipt.cleanup_error)
            self.assertFalse(monitor._thread.is_alive())
        finally:
            self._close_quietly(monitor)
            self._kill_child(child)


    def test_double_finish_no_keyerror_leak(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.pgid, child.pid)
            if sys.platform == "darwin":
                # Q7a: finish() before any reap finds a live sampled
                # member in its fresh scan -- never "completed". It now
                # attempts the Q1b SIGKILL cleanup while still
                # registered; the real kill is accepted here, so no
                # cleanup_unconfirmed is recorded.
                self.assertEqual(receipt.reason, "sampling_failed")
                self.assertFalse(receipt.cleanup_unconfirmed)
                self.assertIsNone(receipt.cleanup_error)
                child.wait(timeout=3)  # finish()'s kill attempt landed
            with self.assertRaises(ValueError):
                monitor.finish(child.pid)
            with self.assertRaises(resource.SamplingUnavailable):
                monitor.check(child.pid)
        finally:
            self._close_quietly(monitor)
            self._kill_child(child)

    def test_double_close_then_finish(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            monitor.close()
            monitor.close()
            self.assertFalse(monitor._thread.is_alive())
            self.assertEqual(self._group_markers(monitor, child.pid),
                             (True, False, False))  # kill_accepted only
            child.wait(timeout=3)
            self.assertEqual(monitor.finish(child.pid).reason, "watchdog_closed")
        finally:
            # Unconditional, independent teardown: child kill+reap must
            # run even if monitor.close() raises (close assertions above
            # are not weakened to hide the original incident).
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_attach_after_close_refused_and_child_untouched(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        monitor.close()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            with self.assertRaises(resource.SamplingUnavailable):
                monitor.attach(child.pid)
            self.assertIsNone(child.poll())
        finally:
            self._close_quietly(monitor)
            self._kill_child(child)

    def test_double_start_refused(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        try:
            with self.assertRaises(RuntimeError):
                monitor.start()
        finally:
            self._close_quietly(monitor)

    def test_close_permission_error_live_leader_unconfirmed(self):
        # Decision ii: a live leader whose killpg raises PermissionError
        # (patched; topology real) must fail closed as unconfirmed, never
        # silently survive as watchdog_closed success.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            with patch("os.killpg", side_effect=PermissionError("synthetic denied")):
                with self.assertRaises(resource.SamplingUnavailable) as caught:
                    monitor.close()
            self.assertIsInstance(caught.exception.__cause__, PermissionError)
            self.assertFalse(monitor._thread.is_alive())
            self.assertIsNone(child.poll())  # signal never accepted: still alive
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("PermissionError", receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_close_permission_error_zombie_leader_live_descendant(self):
        pidfile = self.cwd / "descendant.pid"
        descendant = "import time; time.sleep(5)"
        leader_code = (
            "import subprocess,sys; "
            f"p=subprocess.Popen([sys.executable,'-I','-S','-B','-c',{descendant!r}]); "
            f"from pathlib import Path; Path({str(pidfile)!r}).write_text(str(p.pid))")
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", leader_code],
                                 start_new_session=True)
        descendant_pid = None
        try:
            monitor.attach(child.pid)
            deadline = time.monotonic() + 3
            while not pidfile.exists():
                self.assertLess(time.monotonic(), deadline, "descendant never started")
                time.sleep(0.02)
            descendant_pid = int(pidfile.read_text())
            # Bounded observable-state sync (no sleep-for-correctness):
            # leader zombie (gone) + descendant live, without poll/wait.
            self._wait_zombie_leader_live_descendant(child.pid, descendant_pid)
            with patch("os.killpg", side_effect=PermissionError("synthetic zombie group")):
                with self.assertRaises(resource.SamplingUnavailable) as caught:
                    monitor.close()
            self.assertIsInstance(caught.exception.__cause__, PermissionError)
            # The descendant survived close()'s failed kill (asserted
            # before finish: finish() now attempts its own Q1b kill
            # on the live-member scan, which is covered separately).
            os.kill(descendant_pid, 0)
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("PermissionError", receipt.cleanup_error)
            # Q9b: the later macOS finish scan finding the live
            # descendant must not call it clean -- sticky
            # watchdog_closed/unconfirmed survive, and finish's own
            # real Q1b kill then lands on the descendant.
            self.assertNotEqual(receipt.reason, "completed")
            if sys.platform == "darwin":
                self._wait_pid_gone(descendant_pid)
        finally:
            if descendant_pid:
                try:
                    os.kill(descendant_pid, 9)
                except (ProcessLookupError, PermissionError):
                    pass
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_close_permission_error_zombie_only_group(self):
        # Long interval: no thread sample races the zombie transition
        # (a thread probe of a zombie group would set sampling_failed as
        # the primary reason instead of watchdog_closed; both are
        # fail-closed unconfirmed, but this test pins watchdog_closed).
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(0.3)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            self._wait_zombie_only(child.pid)  # no poll(); leader stays zombie
            with patch("os.killpg", side_effect=PermissionError("synthetic zombie group")):
                with self.assertRaises(resource.SamplingUnavailable):
                    monitor.close()
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("PermissionError", receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_close_process_lookup_is_confirmed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            with patch("os.killpg", side_effect=ProcessLookupError("gone")):
                monitor.close()  # must not raise
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertFalse(receipt.cleanup_unconfirmed)
            self.assertIsNone(receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_close_other_oserror_unconfirmed(self):
        import errno as errno_module
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            with patch("os.killpg", side_effect=OSError(errno_module.EIO, "synthetic io")):
                with self.assertRaises(resource.SamplingUnavailable) as caught:
                    monitor.close()
            self.assertEqual(caught.exception.__cause__.errno, errno_module.EIO)
            receipt = monitor.finish(child.pid)
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("OSError", receipt.cleanup_error)
            self.assertIn(f"errno={errno_module.EIO}", receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_close_multiple_groups_attempts_every_group(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        first = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        second = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                   "import time; time.sleep(5)"], start_new_session=True)
        real_killpg = os.killpg
        def selective(pgid, sig):
            if pgid == first.pid:
                raise PermissionError("synthetic selective denial")
            return real_killpg(pgid, sig)
        try:
            monitor.attach(first.pid)
            monitor.attach(second.pid)
            with patch("os.killpg", side_effect=selective):
                with self.assertRaises(resource.SamplingUnavailable):
                    monitor.close()
            # Second group was still attempted (and killed) after the first failed.
            second.wait(timeout=3)
            self.assertIsNone(first.poll())
            first_receipt = monitor.finish(first.pid)
            second_receipt = monitor.finish(second.pid)
            self.assertTrue(first_receipt.cleanup_unconfirmed)
            self.assertEqual(first_receipt.reason, "watchdog_closed")
            self.assertFalse(second_receipt.cleanup_unconfirmed)
            self.assertEqual(second_receipt.reason, "watchdog_closed")
        finally:
            self._kill_child(first)
            self._kill_child(second)
            self._close_quietly(monitor)

    def test_group_limit_failed_kill_unconfirmed_check_sampling(self):
        code = "import time; x=bytearray(64*1024**2); time.sleep(3)"
        monitor = resource.ResourceWatchdog(group_limit_bytes=48*MiB, aggregate_limit_bytes=200*MiB,
                                            interval=0.02)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", code],
                                 start_new_session=True)
        try:
            monitor.attach(child.pid)
            with patch("os.killpg", side_effect=PermissionError("synthetic denied")):
                self._wait_reason(monitor, child.pid, "group_limit")
                with self.assertRaises(resource.SamplingUnavailable):
                    monitor.check(child.pid)
            self.assertIsNone(child.poll())
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "group_limit")
            self.assertGreater(receipt.peak_group_bytes, receipt.group_limit_bytes)
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("PermissionError", receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_group_limit_successful_kill_check_exceeded(self):
        code = "import time; x=bytearray(64*1024**2); time.sleep(3)"
        monitor = resource.ResourceWatchdog(group_limit_bytes=48*MiB, aggregate_limit_bytes=200*MiB,
                                            interval=0.02)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", code],
                                 start_new_session=True)
        try:
            monitor.attach(child.pid)
            self._wait_reason(monitor, child.pid, "group_limit")
            with self.assertRaises(resource.ResourceExceeded):
                monitor.check(child.pid)
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "group_limit")
            self.assertFalse(receipt.cleanup_unconfirmed)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_aggregate_limit_failed_kill_unconfirmed(self):
        code = "import time; x=bytearray(48*1024**2); time.sleep(3)"
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=85*MiB,
                                            interval=0.02)
        monitor.start()
        children = [subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", code],
                                     start_new_session=True) for _ in range(2)]
        try:
            for child in children:
                monitor.attach(child.pid)
            with patch("os.killpg", side_effect=PermissionError("synthetic denied")):
                for child in children:
                    self._wait_reason(monitor, child.pid, "aggregate_limit")
                    with self.assertRaises(resource.SamplingUnavailable):
                        monitor.check(child.pid)
            for child in children:
                self.assertIsNone(child.poll())
                receipt = monitor.finish(child.pid)
                self.assertEqual(receipt.reason, "aggregate_limit")
                self.assertTrue(receipt.cleanup_unconfirmed)
                self.assertIn("PermissionError", receipt.cleanup_error)
        finally:
            for child in children:
                self._kill_child(child)
            self._close_quietly(monitor)

    def test_sampling_failure_preserved_with_failed_kill(self):
        failed = threading.Event()
        sample = resource._samples
        def sample_or_fail(pgids=()):
            if failed.is_set():
                raise resource.SamplingUnavailable("synthetic failure")
            return sample(pgids)
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=0.02)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            with patch.object(resource, "_samples", side_effect=sample_or_fail):
                monitor.attach(child.pid)
                with patch("os.killpg", side_effect=PermissionError("synthetic denied")):
                    failed.set()
                    deadline = time.monotonic() + 3
                    while monitor._thread.is_alive():
                        self.assertLess(time.monotonic(), deadline, "watchdog thread never stopped")
                        time.sleep(0.02)
                    with self.assertRaises(resource.SamplingUnavailable) as caught_check:
                        monitor.check(child.pid)
                    self.assertIn("synthetic failure", str(caught_check.exception.__cause__))
                    self.assertIsNone(child.poll())  # kill failed; child survived
                    receipt = monitor.finish(child.pid)
                    self.assertEqual(receipt.reason, "sampling_failed")
                    self.assertTrue(receipt.cleanup_unconfirmed)
                    self.assertIn("PermissionError", receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_attach_sampling_failure_primary_preserved_cleanup_noted(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=0.02)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            with patch.object(resource, "_samples",
                              side_effect=RuntimeError("synthetic primary sampling boom")):
                with patch("os.killpg", side_effect=PermissionError("synthetic denied")):
                    with self.assertRaises(resource.SamplingUnavailable) as caught:
                        monitor.attach(child.pid)
            self.assertIsInstance(caught.exception.__cause__, RuntimeError)
            self.assertIn("synthetic primary", str(caught.exception.__cause__))
            notes = getattr(caught.exception, "__notes__", [])
            self.assertTrue(any("PermissionError" in note for note in notes), notes)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_exit_body_resource_exceeded_preserved_cleanup_noted(self):
        # F1: body ResourceExceeded + PermissionError killpg/close-
        # unconfirmed => ResourceExceeded survives with a pgid/type/
        # errno note; close() still stops the thread and attempts the
        # kill, and finish() remains callable afterwards.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            with patch("os.killpg", side_effect=PermissionError(13, "synthetic denied")):
                with self.assertRaises(resource.ResourceExceeded) as caught:
                    with monitor:
                        monitor.attach(child.pid)
                        raise resource.ResourceExceeded("synthetic limit exceeded")
            self.assertEqual(str(caught.exception), "synthetic limit exceeded")
            notes = getattr(caught.exception, "__notes__", [])
            self.assertTrue(any("PermissionError" in note for note in notes), notes)
            self.assertTrue(any("errno=13" in note for note in notes), notes)
            self.assertTrue(any(f"pgid {child.pid}" in note for note in notes), notes)
            self.assertFalse(monitor._thread.is_alive())
            self.assertIsNone(child.poll())  # kill attempted, never accepted
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("PermissionError", receipt.cleanup_error)
            self.assertIn("errno=13", receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_exit_body_value_error_preserved_failed_close(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            with patch("os.killpg", side_effect=PermissionError(13, "synthetic denied")):
                with self.assertRaises(ValueError) as caught:
                    with monitor:
                        monitor.attach(child.pid)
                        raise ValueError("synthetic body value error")
            self.assertEqual(str(caught.exception), "synthetic body value error")
            notes = getattr(caught.exception, "__notes__", [])
            self.assertTrue(any("PermissionError" in note for note in notes), notes)
            self.assertTrue(any(f"pgid {child.pid}" in note for note in notes), notes)
            self.assertFalse(monitor._thread.is_alive())
            self.assertIsNone(child.poll())
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertTrue(receipt.cleanup_unconfirmed)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_exit_body_keyboard_interrupt_preserved_failed_close(self):
        # Body BaseException (KeyboardInterrupt-class) is primary too:
        # an ordinary cleanup Exception from close() is only noted.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            with patch("os.killpg", side_effect=PermissionError(13, "synthetic denied")):
                with self.assertRaises(KeyboardInterrupt) as caught:
                    with monitor:
                        monitor.attach(child.pid)
                        raise KeyboardInterrupt("synthetic interrupt")
            self.assertEqual(str(caught.exception), "synthetic interrupt")
            notes = getattr(caught.exception, "__notes__", [])
            self.assertTrue(any("PermissionError" in note for note in notes), notes)
            self.assertTrue(any(f"pgid {child.pid}" in note for note in notes), notes)
            self.assertFalse(monitor._thread.is_alive())
            self.assertIsNone(child.poll())
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertTrue(receipt.cleanup_unconfirmed)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_exit_normal_body_failed_close_propagates_sampling(self):
        # No body exception: cleanup SamplingUnavailable propagates
        # exactly as Q1b requires (cause is the killpg failure).
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            with patch("os.killpg", side_effect=PermissionError(13, "synthetic denied")):
                with self.assertRaises(resource.SamplingUnavailable) as caught:
                    with monitor:
                        monitor.attach(child.pid)
            self.assertIsInstance(caught.exception.__cause__, PermissionError)
            self.assertEqual(caught.exception.__cause__.errno, 13)
            self.assertFalse(monitor._thread.is_alive())
            self.assertIsNone(child.poll())  # kill attempted, never accepted
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("PermissionError", receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_exit_normal_body_clean_close_no_exception(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            with monitor:
                monitor.attach(child.pid)
            self.assertFalse(monitor._thread.is_alive())
            child.wait(timeout=3)  # close() killed the attached group
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertFalse(receipt.cleanup_unconfirmed)
            self.assertIsNone(receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    # --- Q7a: signal-0 EPERM fresh-scan deferral (injected evidence) ---

    def test_signal0_eperm_fresh_empty_defers_group_kept_attached(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _reason, samples_before, _peak, _unconf, _empty = self._group_state(monitor, child.pid)
            self.assertGreaterEqual(samples_before, 1)
            empty = resource._GroupEvidence(True, None, 0, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(child.pid), self._evidence(empty):
                monitor._sample_once()  # defer: no raise, no _failure, no kill
            reason, samples, _peak, unconfirmed, no_live = self._group_state(monitor, child.pid)
            self.assertIsNone(reason)
            self.assertEqual(samples, samples_before)
            self.assertFalse(unconfirmed)
            self.assertTrue(no_live)
            self.assertFalse(monitor._failed)
            self.assertIsNone(child.poll())  # never killed on the deferred tick
            self._kill_child(child)  # owner reap
            receipt = monitor.finish(child.pid)  # real scan: empty -> completed
            if sys.platform == "darwin":
                self.assertEqual(receipt.reason, "completed")
                self.assertFalse(receipt.cleanup_unconfirmed)
                self.assertGreaterEqual(receipt.samples, 1)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_signal0_eperm_all_esrch_then_later_tick_enforces_limit(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=48*MiB, aggregate_limit_bytes=200*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            all_gone = resource._GroupEvidence(True, None, 0, 2, ())
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(child.pid), self._evidence(all_gone):
                monitor._sample_once()
            reason, samples, _peak, _unconf, no_live = self._group_state(monitor, child.pid)
            self.assertIsNone(reason)  # deferred, group kept attached
            self.assertEqual(samples, samples_before)
            self.assertTrue(no_live)
            # A live member on a LATER tick is sampled and limit-enforced.
            with patch.object(resource, "_samples", return_value={child.pid: 64*MiB}):
                monitor._sample_once()
            reason, samples, peak, _unconf, no_live = self._group_state(monitor, child.pid)
            self.assertEqual(reason, "group_limit")
            self.assertEqual(samples, samples_before + 1)
            self.assertGreaterEqual(peak, 64*MiB)
            self.assertFalse(no_live)
            if sys.platform == "darwin":
                receipt = monitor.finish(child.pid)
                self.assertEqual(receipt.reason, "group_limit")  # sticky
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_signal0_eperm_fresh_mixed_gone_live_accounts_rss(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            mixed = resource._GroupEvidence(True, 32*MiB, 1, 1, ())
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(child.pid), self._evidence(mixed):
                monitor._sample_once()
            reason, samples, peak, _unconf, no_live = self._group_state(monitor, child.pid)
            self.assertIsNone(reason)
            self.assertEqual(samples, samples_before + 1)
            self.assertGreaterEqual(peak, 32*MiB)
            self.assertFalse(no_live)
            self.assertIsNone(child.poll())
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_signal0_eperm_fresh_inspection_error_fails_closed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            bad = resource._GroupEvidence(True, None, 0, 1, (OSError(errno.EIO, "synthetic inspection"),))
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(child.pid), self._evidence(bad):
                with self.assertRaises(resource.SamplingUnavailable) as caught:
                    monitor._sample_once()
            self.assertEqual(getattr(caught.exception.__cause__, "errno", None), errno.EIO)
            self.assertIsNotNone(self._group_state(monitor, child.pid))
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_signal0_eperm_truncated_scan_sampling_failed_in_thread(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=0.02)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            truncated = resource._GroupEvidence(
                False, None, 0, 0, (resource.SamplingUnavailable("synthetic truncated scan"),))
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(child.pid), self._evidence(truncated):
                deadline = time.monotonic() + 3
                while monitor._thread.is_alive():
                    self.assertLess(time.monotonic(), deadline, "watchdog thread never stopped")
                    time.sleep(0.02)
                with self.assertRaises(resource.SamplingUnavailable):
                    monitor.check(child.pid)
            if sys.platform == "darwin":
                # _failure's real SIGKILL landed; prior reason is sticky.
                receipt = monitor.finish(child.pid)
                self.assertEqual(receipt.reason, "sampling_failed")
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_signal0_success_no_sample_rescans_then_defers_or_accounts(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            live = resource._GroupEvidence(True, 16*MiB, 1, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._evidence(live):
                monitor._sample_once()  # real signal-0 succeeds; fresh scan accounts RSS
            _reason, samples, peak, _unconf, no_live = self._group_state(monitor, child.pid)
            self.assertEqual(samples, samples_before + 1)
            self.assertGreaterEqual(peak, 16*MiB)
            self.assertFalse(no_live)
            empty = resource._GroupEvidence(True, None, 0, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._evidence(empty):
                monitor._sample_once()  # re-scan empty: defer, not clean completion
            reason, samples_after, _peak, _unconf, no_live = self._group_state(monitor, child.pid)
            self.assertIsNone(reason)
            self.assertEqual(samples_after, samples)
            self.assertTrue(no_live)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_signal0_success_no_sample_incomplete_fails_closed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            bad = resource._GroupEvidence(False, None, 0, 0, (OSError(errno.EIO, "synthetic scan"),))
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._evidence(bad):
                with self.assertRaises(resource.SamplingUnavailable) as caught:
                    monitor._sample_once()  # real signal-0 succeeds, re-scan fails closed
            self.assertEqual(getattr(caught.exception.__cause__, "errno", None), errno.EIO)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_linux_signal0_eperm_retained_fail_closed(self):
        # Linux: signal-0 EPERM propagates (no fresh-scan deferral, no
        # invented zombie handling); the evidence hook is not consulted.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            with patch.object(resource.sys, "platform", "linux"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(child.pid), \
                    patch.object(resource, "_macos_group_evidence") as evidence_hook:
                with self.assertRaises(PermissionError):
                    monitor._sample_once()
            evidence_hook.assert_not_called()
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_signal0_permission_error_non_eperm_fails_closed(self):
        # Only errno == EPERM exactly may defer on macOS. A
        # PermissionError with errno None or another errno propagates
        # fail-closed; the fresh-scan hook is never consulted.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            real_killpg = os.killpg
            for name, probe_exc in (
                    ("errno_none", PermissionError("synthetic no errno")),
                    ("errno_eacces", PermissionError(errno.EACCES, "synthetic denied"))):
                def fake(target, sig, _exc=probe_exc):
                    if target == child.pid and sig == 0:
                        raise _exc
                    return real_killpg(target, sig)
                with self.subTest(name=name), \
                        patch.object(resource.sys, "platform", "darwin"), \
                        patch.object(resource, "_samples", return_value={}), \
                        patch("os.killpg", side_effect=fake), \
                        patch.object(resource, "_macos_group_evidence") as evidence_hook:
                    with self.assertRaises(PermissionError):
                        monitor._sample_once()
                evidence_hook.assert_not_called()
            self.assertIsNotNone(self._group_state(monitor, child.pid))
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_finish_scan_blocks_duplicate_attach_old_receipt_unaffected(self):
        # While finish()'s scan is in progress the group stays
        # registered: duplicate attach is refused, check() still sees
        # the group, and a reused-pgid group attached only after the
        # terminal pop never contributes to the old receipt.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        scan_started = threading.Event()
        release_scan = threading.Event()
        outcome = {}
        try:
            monitor.attach(child.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            empty = resource._GroupEvidence(True, None, 0, 0, ())
            def blocking_evidence(_pgid):
                scan_started.set()
                release_scan.wait(timeout=5)
                return empty
            def do_finish():
                try:
                    outcome["receipt"] = monitor.finish(child.pid)
                except BaseException as exc:  # captured for main-thread assertion
                    outcome["error"] = exc
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_macos_group_evidence",
                                 side_effect=blocking_evidence):
                thread = threading.Thread(target=do_finish, daemon=True)
                thread.start()
                try:
                    self.assertTrue(scan_started.wait(timeout=5), "finish scan never started")
                    with self.assertRaises(ValueError):
                        monitor.attach(child.pid)  # still registered: refused
                    self.assertIsNotNone(self._group_state(monitor, child.pid))
                    monitor.check(child.pid)  # registered, not half-detached
                finally:
                    release_scan.set()
                    thread.join(timeout=5)
                self.assertFalse(thread.is_alive())
            self.assertNotIn("error", outcome, outcome.get("error"))
            receipt = outcome["receipt"]
            self.assertEqual(receipt.reason, "completed")
            self.assertEqual(receipt.samples, samples_before)
            self.assertFalse(receipt.cleanup_unconfirmed)
            # The same pgid attaches again only after the terminal
            # pop (the child is still alive); the new group's samples
            # never appear on the old receipt.
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples",
                                 return_value={child.pid: 8*MiB}), \
                    self._evidence(empty):
                monitor.attach(child.pid)
                self._kill_child(child)  # owner reap for the second lifecycle
                second = monitor.finish(child.pid)
            self.assertEqual(second.reason, "completed")
            self.assertGreaterEqual(second.samples, 1)
            self.assertEqual(receipt.samples, samples_before)  # old receipt unaffected
            self.assertEqual(receipt.pgid, child.pid)
            self.assertEqual(second.pgid, child.pid)
        finally:
            release_scan.set()
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_finish_scan_live_member_not_completed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            live = resource._GroupEvidence(True, 8*MiB, 1, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), self._evidence(live):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "sampling_failed")
            self.assertFalse(receipt.cleanup_unconfirmed)  # real kill accepted
            self.assertIsNone(receipt.cleanup_error)
            self.assertEqual(receipt.samples, samples_before + 1)
            # finish() attempted the Q1b kill while registered: the
            # sleeping child actually dies (no test-finally kill needed).
            child.wait(timeout=3)
            self.assertIsNotNone(child.poll())
            with self.assertRaises(ValueError):
                monitor.finish(child.pid)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_finish_scan_live_over_limit_kill_failure_unconfirmed(self):
        # Sampled-live at finish over the group limit: trigger reason
        # is group_limit; a patched-to-fail kill records sticky
        # cleanup_unconfirmed/cleanup_error on the receipt.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            live = resource._GroupEvidence(True, 200*MiB, 1, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), self._evidence(live), \
                    patch("os.killpg", side_effect=PermissionError(13, "synthetic denied")):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "group_limit")
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("PermissionError", receipt.cleanup_error)
            self.assertIn("errno=13", receipt.cleanup_error)
            self.assertEqual(receipt.samples, samples_before + 1)
            self.assertIsNone(child.poll())  # kill never landed
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_finish_scan_live_without_rss_attempts_kill(self):
        # Sampled member without RSS is still a live member at finish:
        # kill is attempted, reason is sampling_failed, and no RSS
        # sample is accounted.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            live_no_rss = resource._GroupEvidence(True, None, 1, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), self._evidence(live_no_rss):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "sampling_failed")
            self.assertEqual(receipt.samples, samples_before)
            self.assertFalse(receipt.cleanup_unconfirmed)
            child.wait(timeout=3)  # finish()'s kill attempt landed
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_finish_scan_failure_not_completed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            bad = resource._GroupEvidence(True, None, 0, 0, (OSError(errno.EIO, "synthetic finish scan"),))
            with patch.object(resource.sys, "platform", "darwin"), self._evidence(bad):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "sampling_failed")
            self.assertFalse(receipt.cleanup_unconfirmed)  # real kill accepted
            self.assertIsNone(receipt.cleanup_error)
            # Failed scan at finish attempts the Q1b kill: child dies.
            child.wait(timeout=3)
            self.assertIsNotNone(child.poll())
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_finish_scan_failure_kill_failure_unconfirmed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            bad = resource._GroupEvidence(False, None, 0, 0,
                                          (resource.SamplingUnavailable("synthetic truncated"),))
            with patch.object(resource.sys, "platform", "darwin"), self._evidence(bad), \
                    patch("os.killpg", side_effect=PermissionError(13, "synthetic denied")):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "sampling_failed")
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("PermissionError", receipt.cleanup_error)
            self.assertIn("errno=13", receipt.cleanup_error)
            self.assertIsNone(child.poll())  # kill never landed
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_finish_scan_exception_not_completed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_macos_group_evidence",
                                 side_effect=resource.SamplingUnavailable("synthetic scan boom")):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "sampling_failed")
            self.assertFalse(receipt.cleanup_unconfirmed)  # real kill accepted
            self.assertIsNone(receipt.cleanup_error)
            child.wait(timeout=3)  # finish()'s kill attempt landed
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_attach_empty_observation_finish_unobserved_never_completed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            empty = resource._GroupEvidence(True, None, 0, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(child.pid), self._evidence(empty):
                monitor.attach(child.pid)  # deferred first tick: no successful observation
            _reason, samples, _peak, _unconf, no_live = self._group_state(monitor, child.pid)
            self.assertEqual(samples, 0)
            self.assertTrue(no_live)
            all_gone = resource._GroupEvidence(True, None, 0, 3, ())
            with patch.object(resource.sys, "platform", "darwin"), self._evidence(all_gone):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "unobserved")
            self.assertFalse(receipt.cleanup_unconfirmed)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_attach_incomplete_scan_refused(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            truncated = resource._GroupEvidence(
                False, None, 0, 0, (resource.SamplingUnavailable("synthetic truncated"),))
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(child.pid), self._evidence(truncated):
                with self.assertRaises(resource.SamplingUnavailable):
                    monitor.attach(child.pid)
            self.assertIsNone(self._group_state(monitor, child.pid))
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_finish_all_gone_scan_never_clears_sticky_kill_failure(self):
        code = "import time; x=bytearray(64*1024**2); time.sleep(3)"
        monitor = resource.ResourceWatchdog(group_limit_bytes=48*MiB, aggregate_limit_bytes=200*MiB,
                                            interval=0.02)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", code],
                                 start_new_session=True)
        try:
            monitor.attach(child.pid)
            with patch("os.killpg", side_effect=PermissionError(13, "synthetic denied")):
                self._wait_reason(monitor, child.pid, "group_limit")
            empty = resource._GroupEvidence(True, None, 0, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), self._evidence(empty):
                receipt = monitor.finish(child.pid)
            # Sticky: trigger reason, flag, and first kill diagnostic survive
            # even though the finish scan is complete/all-gone.
            self.assertEqual(receipt.reason, "group_limit")
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertIn("PermissionError", receipt.cleanup_error)
            self.assertIn("errno=13", receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_non_macos_finish_clean_completed_detaches_group(self):
        # Q8a (option i): on the non-darwin branch, a group with at
        # least one prior successful sample, no prior failure reason,
        # and cleanup_unconfirmed=False finishes "completed" after
        # the owner terminated/reaped the child, and is detached.
        # The platform patch is scoped to finish() only; attach and
        # its sampling ran under the host platform.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            reason, samples, _peak, unconfirmed, _no_live = self._group_state(monitor, child.pid)
            self.assertIsNone(reason)
            self.assertGreaterEqual(samples, 1)
            self.assertFalse(unconfirmed)
            self._kill_child(child)  # owner terminated/reaped the child
            with patch.object(resource.sys, "platform", "linux"):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.pgid, child.pid)
            self.assertEqual(receipt.reason, "completed")
            self.assertEqual(receipt.samples, samples)
            self.assertFalse(receipt.cleanup_unconfirmed)
            self.assertIsNone(receipt.cleanup_error)
            self.assertIsNone(self._group_state(monitor, child.pid))
            with patch.object(resource.sys, "platform", "linux"):
                with self.assertRaises(ValueError):
                    monitor.finish(child.pid)  # double finish on this branch
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_non_macos_finish_zero_samples_unobserved(self):
        # Q8a: no prior sample and no prior reason on the non-darwin
        # branch yields "unobserved", never "completed".
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            self._set_group_fields(monitor, child.pid, reason=None, samples=0,
                                   cleanup_unconfirmed=False, cleanup_error=None)
            self._kill_child(child)  # owner terminated/reaped the child
            with patch.object(resource.sys, "platform", "linux"):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "unobserved")
            self.assertEqual(receipt.samples, 0)
            self.assertFalse(receipt.cleanup_unconfirmed)
            self.assertIsNone(self._group_state(monitor, child.pid))
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_non_macos_finish_sticky_prior_reason_not_completed(self):
        # Q8a: a sticky prior failure reason remains unchanged on
        # the non-darwin branch and is not upgraded to "completed",
        # even with a prior successful sample.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _reason, samples, _peak, _unconfirmed, _no_live = self._group_state(monitor, child.pid)
            self.assertGreaterEqual(samples, 1)
            self._set_group_fields(monitor, child.pid, reason="group_limit")
            self._kill_child(child)  # owner terminated/reaped the child
            with patch.object(resource.sys, "platform", "linux"):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "group_limit")
            self.assertNotEqual(receipt.reason, "completed")
            self.assertEqual(receipt.samples, samples)
            self.assertIsNone(self._group_state(monitor, child.pid))
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_non_macos_finish_sticky_cleanup_unconfirmed_not_completed(self):
        # Q8a: sticky cleanup_unconfirmed (and cleanup_error) remain
        # on the non-darwin receipt and are never upgraded to
        # "completed" -- here with samples >= 1 and no prior reason,
        # the state the legacy mapping would have called
        # "completed". The minimal guard yields "unobserved",
        # mirroring macOS complete-empty handling; no scan/kill is
        # added by that guard (proved on the clean path below).
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _reason, samples, _peak, _unconfirmed, _no_live = self._group_state(monitor, child.pid)
            self.assertGreaterEqual(samples, 1)
            error_text = "PermissionError: errno=13 synthetic denied"
            self._set_group_fields(monitor, child.pid, reason=None,
                                   cleanup_unconfirmed=True, cleanup_error=error_text)
            self._kill_child(child)  # owner terminated/reaped the child
            with patch.object(resource.sys, "platform", "linux"):
                receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "unobserved")
            self.assertNotEqual(receipt.reason, "completed")
            self.assertTrue(receipt.cleanup_unconfirmed)
            self.assertEqual(receipt.cleanup_error, error_text)
            self.assertEqual(receipt.samples, samples)
            self.assertIsNone(self._group_state(monitor, child.pid))
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_non_macos_finish_unknown_wrong_type_pgid_value_error(self):
        # Q8a: unknown / wrong-type pgids on the non-darwin branch
        # raise the existing ValueError contract without leaking a
        # raw KeyError (or TypeError for unhashable values).
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        try:
            with patch.object(resource.sys, "platform", "linux"):
                for pgid in (424242, -1, 0, "424242", None, ["x"], True):
                    with self.subTest(pgid=repr(pgid)), self.assertRaises(ValueError):
                        monitor.finish(pgid)
        finally:
            self._close_quietly(monitor)

    def test_non_macos_finish_clean_pop_no_scan_no_kill(self):
        # Q8a clean pop: non-darwin finish() performs NO fresh
        # evidence/scan and NO kill attempt. Every scan/kill
        # primitive is patched to a mock for the duration of
        # finish() only (attach/reap already ran for real), and
        # each must record zero calls while the receipt is still
        # "completed" and the group is detached. This clean-path
        # assertion is distinct from macOS finish, which does scan
        # and attempt a kill while registered on live/failed scans.
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            reason, samples, _peak, unconfirmed, _no_live = self._group_state(monitor, child.pid)
            self.assertIsNone(reason)
            self.assertGreaterEqual(samples, 1)
            self.assertFalse(unconfirmed)
            self._kill_child(child)  # owner terminated/reaped the child
            with patch.object(resource.sys, "platform", "linux"), \
                    patch.object(resource, "_fresh_group_evidence") as fresh_evidence, \
                    patch.object(resource, "_macos_group_evidence") as macos_evidence, \
                    patch.object(resource, "_samples") as samples_mock, \
                    patch.object(resource.ResourceWatchdog, "_validate_finish_scan") as validate_scan, \
                    patch.object(resource.ResourceWatchdog, "_attempt_kill") as attempt_kill, \
                    patch.object(resource, "_kill") as kill_mock, \
                    patch("os.killpg") as killpg_mock:
                receipt = monitor.finish(child.pid)
            fresh_evidence.assert_not_called()
            macos_evidence.assert_not_called()
            samples_mock.assert_not_called()
            validate_scan.assert_not_called()
            attempt_kill.assert_not_called()
            kill_mock.assert_not_called()
            killpg_mock.assert_not_called()
            self.assertEqual(receipt.reason, "completed")
            self.assertEqual(receipt.samples, samples)
            self.assertIsNone(self._group_state(monitor, child.pid))
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    @unittest.skipUnless(sys.platform == "darwin", "real macOS zombie topology")
    def test_real_unreaped_zombie_only_defers_then_finish_completed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(0.3)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            self.assertGreaterEqual(samples_before, 1)
            # Synchronize on the leader becoming an unreaped zombie WITHOUT
            # poll()/wait() (either would reap it): structured evidence
            # shows sampled==0 with ESRCH-gone outcomes instead.
            deadline = time.monotonic() + 3
            while True:
                evidence = resource._macos_group_evidence(child.pid)
                if evidence.complete and not evidence.errors \
                        and evidence.sampled == 0 and evidence.gone >= 1:
                    break
                self.assertLess(time.monotonic(), deadline, "leader never became zombie-only")
                time.sleep(0.02)
            for _ in range(3):
                monitor._sample_once()  # real {} + real signal-0 EPERM + real fresh scan
                reason, samples, _peak, unconfirmed, no_live = self._group_state(monitor, child.pid)
                self.assertIsNone(reason)
                self.assertEqual(samples, samples_before)
                self.assertFalse(unconfirmed)  # no kill attempted for signal-0 EPERM
                self.assertTrue(no_live)
                self.assertFalse(monitor._failed)
            child.wait(timeout=3)  # owner reap, only now
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "completed")
            self.assertFalse(receipt.cleanup_unconfirmed)
            self.assertIsNone(receipt.cleanup_error)
            self.assertGreaterEqual(receipt.samples, 1)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    @unittest.skipUnless(sys.platform == "darwin", "real macOS zombie-leader topology")
    def test_real_zombie_leader_live_descendant_keeps_sampling(self):
        pidfile = self.cwd / "descendant.pid"
        descendant = "import time; time.sleep(5)"
        leader_code = (
            "import subprocess,sys; "
            f"p=subprocess.Popen([sys.executable,'-I','-S','-B','-c',{descendant!r}]); "
            f"from pathlib import Path; Path({str(pidfile)!r}).write_text(str(p.pid))")
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", leader_code],
                                 start_new_session=True)
        descendant_pid = None
        try:
            monitor.attach(child.pid)
            deadline = time.monotonic() + 3
            while not pidfile.exists():
                self.assertLess(time.monotonic(), deadline, "descendant never started")
                time.sleep(0.02)
            descendant_pid = int(pidfile.read_text())
            # Synchronize without poll()/wait(): leader zombie (gone),
            # descendant live and sampled in the same group.
            deadline = time.monotonic() + 3
            while True:
                evidence = resource._macos_group_evidence(child.pid)
                if evidence.complete and not evidence.errors \
                        and evidence.sampled >= 1 and evidence.gone >= 1:
                    break
                self.assertLess(time.monotonic(), deadline, "zombie-leader topology never formed")
                time.sleep(0.02)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            for _ in range(3):
                monitor._sample_once()
            reason, samples, peak, _unconf, no_live = self._group_state(monitor, child.pid)
            self.assertIsNone(reason)  # group not classified as ended
            self.assertGreater(samples, samples_before)
            self.assertGreater(peak, 0)
            self.assertFalse(no_live)
            self.assertFalse(monitor._failed)
            os.kill(descendant_pid, 0)  # descendant still live and supervised
        finally:
            if descendant_pid:
                try:
                    os.kill(descendant_pid, 9)
                except (ProcessLookupError, PermissionError):
                    pass
            self._kill_child(child)
            self._close_quietly(monitor)

    # --- Q9a: scan lock scope (barrier-synchronized) ---

    def test_q9a_barrier_scan_lock_not_held_concurrent_lifecycle(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        first = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        second = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                   "import time; time.sleep(5)"], start_new_session=True)
        scan_started = threading.Event()
        release_scan = threading.Event()
        lock_held = []
        threads = []
        empty = resource._GroupEvidence(True, None, 0, 0, ())

        def blocking_evidence(_pgid):
            scan_started.set()
            release_scan.wait(timeout=5)
            lock_held.append(monitor._lock.locked())
            return empty

        try:
            monitor.attach(first.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, first.pid)
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(first.pid), \
                    patch.object(resource, "_macos_group_evidence",
                                 side_effect=blocking_evidence):
                sample_thread, sample_outcome = self._spawn(monitor._sample_once)
                threads.append(sample_thread)
                self.assertTrue(scan_started.wait(timeout=3), "scan never started")
                # _lock is free during the blocked evidence scan.
                lock_thread, lock_outcome = self._spawn(
                    lambda: monitor._lock.acquire(timeout=2))
                threads.append(lock_thread)
                lock_thread.join(timeout=3)
                self.assertFalse(lock_thread.is_alive())
                self.assertTrue(lock_outcome.get("value"))
                monitor._lock.release()
                # check() reports last committed healthy state promptly.
                check_thread, check_outcome = self._spawn(
                    lambda: monitor.check(first.pid))
                threads.append(check_thread)
                check_thread.join(timeout=2)
                self.assertFalse(check_thread.is_alive(), "check blocked on scan")
                self.assertNotIn("error", check_outcome, check_outcome.get("error"))
                # Different-PGID attach registers during the blocked
                # scan (its own sampling then waits for _sampling).
                attach_thread, attach_outcome = self._spawn(
                    lambda: monitor.attach(second.pid))
                threads.append(attach_thread)

                def _second_registered():
                    with monitor._lock:
                        return second.pid in monitor._groups

                self._wait_until(_second_registered, timeout=2,
                                 description="second group never registered")
                self.assertFalse(release_scan.is_set())
                # Same-PGID attach rejects promptly while registered.
                same_thread, same_outcome = self._spawn(
                    lambda: monitor.attach(first.pid))
                threads.append(same_thread)
                same_thread.join(timeout=2)
                self.assertFalse(same_thread.is_alive(), "same-pgid attach blocked")
                self.assertIsInstance(same_outcome.get("error"), ValueError)
                # finish() waits safely for _sampling, then completes.
                finish_thread, finish_outcome = self._spawn(
                    lambda: monitor.finish(first.pid))
                threads.append(finish_thread)
                finish_thread.join(timeout=0.25)
                self.assertTrue(finish_thread.is_alive(),
                                "finish crossed the in-progress scan")
                release_scan.set()
                for thread in (sample_thread, attach_thread, finish_thread):
                    thread.join(timeout=5)
                    self.assertFalse(thread.is_alive())
            self.assertNotIn("error", sample_outcome, sample_outcome.get("error"))
            self.assertNotIn("error", attach_outcome, attach_outcome.get("error"))
            self.assertNotIn("error", finish_outcome, finish_outcome.get("error"))
            self.assertTrue(lock_held)
            self.assertTrue(all(held is False for held in lock_held), lock_held)
            receipt = finish_outcome["value"]
            self.assertEqual(receipt.reason, "completed")
            self.assertEqual(receipt.samples, samples_before)
            self.assertIn(second.pid, monitor._groups)
        finally:
            release_scan.set()
            for thread in threads:
                thread.join(timeout=5)
            self._kill_child(first)
            self._kill_child(second)
            self._close_quietly(monitor)

    def test_q9a_barrier_check_uses_last_committed_state(self):
        for scenario in ("healthy", "limit", "failure", "no_sample"):
            with self.subTest(scenario=scenario):
                monitor = resource.ResourceWatchdog(
                    group_limit_bytes=48*MiB, aggregate_limit_bytes=240*MiB, interval=5)
                monitor.start()
                child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                          "import time; time.sleep(5)"],
                                         start_new_session=True)
                started = threading.Event()
                release = threading.Event()
                threads = []
                try:
                    if scenario == "no_sample":
                        empty = resource._GroupEvidence(True, None, 0, 0, ())
                        with patch.object(resource.sys, "platform", "darwin"), \
                                patch.object(resource, "_samples", return_value={}), \
                                self._signal0_eperm(child.pid), self._evidence(empty):
                            monitor.attach(child.pid)  # deferred: zero samples
                        self.assertEqual(self._group_state(monitor, child.pid)[1], 0)
                    else:
                        monitor.attach(child.pid)
                    if scenario == "limit":
                        with patch.object(resource, "_samples",
                                          return_value={child.pid: 64*MiB}):
                            monitor._sample_once()
                        self.assertEqual(
                            self._group_state(monitor, child.pid)[0], "group_limit")
                    elif scenario == "failure":
                        monitor._failure(resource.SamplingUnavailable(
                            "synthetic committed failure"))
                    self.assertGreaterEqual(
                        self._group_state(monitor, child.pid)[1] or 0, 0)

                    def blocking_samples(_pgids=()):
                        started.set()
                        release.wait(timeout=5)
                        return {child.pid: 1024}

                    with patch.object(resource, "_samples",
                                      side_effect=blocking_samples):
                        sample_thread, _so = self._spawn(monitor._sample_once)
                        threads.append(sample_thread)
                        self.assertTrue(started.wait(timeout=3))
                        check_thread, check_outcome = self._spawn(
                            lambda: monitor.check(child.pid))
                        threads.append(check_thread)
                        check_thread.join(timeout=2)
                        completed = not check_thread.is_alive()
                        release.set()
                        sample_thread.join(timeout=5)
                        check_thread.join(timeout=5)
                    self.assertTrue(completed, "check blocked on in-progress scan")
                    error = check_outcome.get("error")
                    if scenario == "healthy":
                        self.assertIsNone(error, error)
                    elif scenario == "limit":
                        self.assertIsInstance(error, resource.ResourceExceeded)
                    else:
                        self.assertIsInstance(error, resource.SamplingUnavailable)
                        if scenario == "failure":
                            self.assertIn("synthetic committed failure",
                                          str(error.__cause__))
                finally:
                    release.set()
                    for thread in threads:
                        thread.join(timeout=5)
                    self._kill_child(child)
                    self._close_quietly(monitor)

    def test_q9a_close_latch_prompt_during_barrier_scan(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        other = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        started = threading.Event()
        release = threading.Event()
        threads = []
        try:
            monitor.attach(child.pid)

            def blocking_samples(_pgids=()):
                started.set()
                release.wait(timeout=5)
                return {child.pid: 1024}

            with patch.object(resource, "_samples", side_effect=blocking_samples):
                sample_thread, _so = self._spawn(monitor._sample_once)
                threads.append(sample_thread)
                self.assertTrue(started.wait(timeout=3))
                close_thread, close_outcome = self._spawn(monitor.close)
                threads.append(close_thread)

                def _latched():
                    with monitor._lock:
                        return monitor._closed

                self._wait_until(_latched, timeout=2,
                                 description="close latch never set promptly")
                # Latch promptly makes attach/check fail (committed state).
                check_thread, check_outcome = self._spawn(
                    lambda: monitor.check(child.pid))
                threads.append(check_thread)
                check_thread.join(timeout=2)
                self.assertFalse(check_thread.is_alive())
                self.assertIsInstance(check_outcome.get("error"),
                                      resource.SamplingUnavailable)
                attach_thread, attach_outcome = self._spawn(
                    lambda: monitor.attach(other.pid))
                threads.append(attach_thread)
                attach_thread.join(timeout=2)
                self.assertFalse(attach_thread.is_alive())
                self.assertIsInstance(attach_outcome.get("error"),
                                      resource.SamplingUnavailable)
                with monitor._lock:
                    self.assertNotIn(other.pid, monitor._groups)
                close_thread.join(timeout=0.25)
                self.assertTrue(close_thread.is_alive(),
                                "close crossed the in-progress scan")
                release.set()
                sample_thread.join(timeout=5)
                close_thread.join(timeout=5)
                self.assertFalse(sample_thread.is_alive())
                self.assertFalse(close_thread.is_alive())
            self.assertNotIn("error", close_outcome, close_outcome.get("error"))
            self.assertFalse(monitor._thread.is_alive())
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
        finally:
            release.set()
            for thread in threads:
                thread.join(timeout=5)
            self._kill_child(child)
            self._kill_child(other)
            self._close_quietly(monitor)

    def test_q9a_stale_scan_result_dropped_on_replacement(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=48*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        started = threading.Event()
        release = threading.Event()
        kill_calls = []
        real_killpg = os.killpg

        def fake_killpg(pgid, sig):
            if pgid == child.pid and sig == 0:
                raise PermissionError(errno.EPERM, "Operation not permitted")
            if sig == signal.SIGKILL:
                kill_calls.append(pgid)
            return real_killpg(pgid, sig)

        def blocking_evidence(_pgid):
            started.set()
            release.wait(timeout=5)
            return resource._GroupEvidence(True, 64*MiB, 1, 0, ())

        try:
            monitor.attach(child.pid)
            with monitor._lock:
                old_group = monitor._groups[child.pid]
            before = (old_group.samples, old_group.peak,
                      old_group.aggregate_peak, old_group.reason,
                      old_group.cleanup_unconfirmed)
            replacement = resource._Group(monitor.group_limit)
            replacement.samples = 7
            replacement.peak = 123
            replacement.aggregate_peak = 456
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    patch("os.killpg", side_effect=fake_killpg), \
                    patch.object(resource, "_macos_group_evidence",
                                 side_effect=blocking_evidence):
                sample_thread, outcome = self._spawn(monitor._sample_once)
                self.assertTrue(started.wait(timeout=3))
                # Simulate removal/replacement while the result is
                # pending (direct registry swap bypasses the public
                # finish path, which would wait for _sampling):
                # identity revalidation must drop the stale result.
                with monitor._lock:
                    monitor._groups[child.pid] = replacement
                release.set()
                sample_thread.join(timeout=5)
                self.assertFalse(sample_thread.is_alive())
            self.assertNotIn("error", outcome, outcome.get("error"))
            after = (old_group.samples, old_group.peak,
                     old_group.aggregate_peak, old_group.reason,
                     old_group.cleanup_unconfirmed)
            self.assertEqual(before, after)  # stale: no mutation of old
            self.assertEqual((replacement.samples, replacement.peak,
                              replacement.aggregate_peak, replacement.reason),
                             (7, 123, 456, None))  # ...or of replacement
            self.assertEqual(kill_calls, [])  # stale never signals
            with monitor._lock:
                self.assertIs(monitor._groups[child.pid], replacement)
        finally:
            release.set()
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_q9a_reservation_blocks_replacement_during_finish_kill(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        first = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        second = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                   "import time; time.sleep(5)"], start_new_session=True)
        kill_started = threading.Event()
        kill_release = threading.Event()
        threads = []
        real_killpg = os.killpg

        def blocking_killpg(pgid, sig):
            if pgid == first.pid and sig == signal.SIGKILL:
                kill_started.set()
                kill_release.wait(timeout=5)
            return real_killpg(pgid, sig)

        try:
            monitor.attach(first.pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, first.pid)
            live = resource._GroupEvidence(True, 8*MiB, 1, 0, ())
            # The second attach samples while the macOS finish path is
            # forced. Supply its RSS too, so Linux never calls libproc.
            with patch.object(resource.sys, "platform", "darwin"), \
                    self._evidence(live), \
                    patch.object(resource, "_samples", return_value={second.pid: 8*MiB}), \
                    patch("os.killpg", side_effect=blocking_killpg):
                finish_thread, finish_outcome = self._spawn(
                    lambda: monitor.finish(first.pid))
                threads.append(finish_thread)
                self.assertTrue(kill_started.wait(timeout=3),
                                "finish kill never started")

                def _reserved():
                    markers = self._group_markers(monitor, first.pid)
                    return markers is not None and markers[2]

                self._wait_until(_reserved, timeout=2,
                                 description="group never reserved")
                # Same-PGID attach rejects; different-PGID registers.
                same_thread, same_outcome = self._spawn(
                    lambda: monitor.attach(first.pid))
                threads.append(same_thread)
                same_thread.join(timeout=2)
                self.assertFalse(same_thread.is_alive())
                self.assertIsInstance(same_outcome.get("error"), ValueError)
                attach_thread, attach_outcome = self._spawn(
                    lambda: monitor.attach(second.pid))
                threads.append(attach_thread)

                def _second_registered():
                    with monitor._lock:
                        return second.pid in monitor._groups

                self._wait_until(_second_registered, timeout=2,
                                 description="second group never registered")
                # A second finish cannot cross validation-to-kill either.
                finish2_thread, finish2_outcome = self._spawn(
                    lambda: monitor.finish(first.pid))
                threads.append(finish2_thread)
                finish2_thread.join(timeout=0.25)
                self.assertTrue(finish2_thread.is_alive())
                kill_release.set()
                for thread in (finish_thread, attach_thread, finish2_thread):
                    thread.join(timeout=5)
                    self.assertFalse(thread.is_alive())
            self.assertNotIn("error", finish_outcome, finish_outcome.get("error"))
            receipt = finish_outcome["value"]
            self.assertEqual(receipt.reason, "sampling_failed")
            self.assertEqual(receipt.samples, samples_before + 1)
            self.assertIsInstance(finish2_outcome.get("error"), ValueError)
            self.assertNotIn("error", attach_outcome, attach_outcome.get("error"))
            self.assertEqual(self._group_markers(monitor, first.pid), None)
        finally:
            kill_release.set()
            for thread in threads:
                thread.join(timeout=5)
            self._kill_child(first)
            self._kill_child(second)
            self._close_quietly(monitor)

    def test_q9a_scan_failure_releases_locks_and_stays_observable(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        started = threading.Event()
        release = threading.Event()

        def failing_evidence(_pgid):
            started.set()
            release.wait(timeout=5)
            raise resource.SamplingUnavailable("synthetic scan boom")

        try:
            monitor.attach(child.pid)
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    self._signal0_eperm(child.pid), \
                    patch.object(resource, "_macos_group_evidence",
                                 side_effect=failing_evidence):
                thread, outcome = self._spawn(monitor._sample_once)
                self.assertTrue(started.wait(timeout=3))
                release.set()
                thread.join(timeout=5)
                self.assertFalse(thread.is_alive())
            self.assertIsInstance(outcome.get("error"), resource.SamplingUnavailable)
            # No stuck synchronization: both locks are acquirable.
            self.assertTrue(monitor._sampling.acquire(timeout=2))
            monitor._sampling.release()
            self.assertTrue(monitor._lock.acquire(timeout=2))
            monitor._lock.release()
            # Worker-style failure commit stays observable via check/finish.
            monitor._failure(outcome["error"])
            with self.assertRaises(resource.SamplingUnavailable) as caught:
                monitor.check(child.pid)
            # _failure_exc is the _sample_once wrapper; its cause is the
            # injected scan failure (fresh-scan wrapping preserves chain).
            self.assertIn("synthetic scan boom",
                          str(caught.exception.__cause__.__cause__))
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "sampling_failed")
        finally:
            release.set()
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_q9a_aggregate_limit_after_deferred_tick(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=85*MiB,
                                            interval=5)
        monitor.start()
        children = [subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                      "import time; time.sleep(5)"],
                                     start_new_session=True) for _ in range(2)]
        real_killpg = os.killpg
        pgids = {child.pid for child in children}

        def eperm_probe(pgid, sig):
            if pgid in pgids and sig == 0:
                raise PermissionError(errno.EPERM, "Operation not permitted")
            return real_killpg(pgid, sig)

        try:
            for child in children:
                monitor.attach(child.pid)
            before = {child.pid: self._group_state(monitor, child.pid)[1]
                      for child in children}
            empty = resource._GroupEvidence(True, None, 0, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), \
                    patch.object(resource, "_samples", return_value={}), \
                    patch("os.killpg", side_effect=eperm_probe), \
                    self._evidence(empty):
                monitor._sample_once()  # deferred tick: no reasons, no samples
            for child in children:
                reason, samples, _p, _u, no_live = self._group_state(monitor, child.pid)
                self.assertIsNone(reason)
                self.assertEqual(samples, before[child.pid])
                self.assertTrue(no_live)
            with patch.object(resource, "_samples",
                              return_value={child.pid: 48*MiB for child in children}):
                monitor._sample_once()  # later tick enforces aggregate
            for child in children:
                reason, samples, peak, unconfirmed, _e = self._group_state(
                    monitor, child.pid)
                self.assertEqual(reason, "aggregate_limit")
                self.assertEqual(samples, before[child.pid] + 1)
                self.assertGreaterEqual(peak, 48*MiB)
                self.assertFalse(unconfirmed)
                child.wait(timeout=3)
        finally:
            for child in children:
                self._kill_child(child)
            self._close_quietly(monitor)

    # --- Q9b: repeated-close kill idempotence per group object ---

    @unittest.skipUnless(sys.platform == "darwin", "real macOS zombie topology")
    def test_q9b_double_close_zombie_only_no_resignal_after_accepted_kill(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        kill_calls = []
        real_killpg = os.killpg

        def counting_killpg(pgid, sig):
            if sig == signal.SIGKILL:
                kill_calls.append(pgid)
            return real_killpg(pgid, sig)

        try:
            monitor.attach(child.pid)
            monitor.close()  # first accepted SIGKILL (child still live)
            self.assertEqual(self._group_markers(monitor, child.pid),
                             (True, False, False))
            # Synchronize to a real unreaped zombie-only group WITHOUT
            # poll()/wait() on the child (either would reap it): a
            # re-signal here would raise EPERM on macOS (the incident).
            self._wait_zombie_only(child.pid)
            with patch("os.killpg", side_effect=counting_killpg), \
                    patch.object(resource, "_samples") as samples_mock, \
                    patch.object(resource, "_macos_group_evidence") as evidence_mock:
                monitor.close()  # 2nd: no-op success, zero new syscalls
                monitor.close()  # 3rd: same
            samples_mock.assert_not_called()
            evidence_mock.assert_not_called()
            self.assertEqual(kill_calls, [])
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertFalse(receipt.cleanup_unconfirmed)
            self.assertIsNone(receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    @unittest.skipUnless(sys.platform == "darwin", "real macOS zombie-leader topology")
    def test_q9b_zombie_leader_live_descendant_accepted_only_finish_not_clean(self):
        pidfile = self.cwd / "descendant.pid"
        descendant = "import time; time.sleep(5)"
        leader_code = (
            "import subprocess,sys; "
            f"p=subprocess.Popen([sys.executable,'-I','-S','-B','-c',{descendant!r}]); "
            f"from pathlib import Path; Path({str(pidfile)!r}).write_text(str(p.pid))")
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", leader_code],
                                 start_new_session=True)
        descendant_pid = None
        accepted_calls = []
        real_killpg = os.killpg

        def fake_accept(pgid, sig):
            if pgid == child.pid and sig == signal.SIGKILL:
                accepted_calls.append(pgid)
                return None  # signal "accepted" but never delivered
            return real_killpg(pgid, sig)

        try:
            monitor.attach(child.pid)
            self._wait_until(lambda: pidfile.exists(), timeout=3,
                             description="descendant never started")
            descendant_pid = int(pidfile.read_text())
            self._wait_zombie_leader_live_descendant(child.pid, descendant_pid)
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            with patch("os.killpg", side_effect=fake_accept):
                monitor.close()  # clean: accepted is only acceptance
            self.assertEqual(accepted_calls, [child.pid])
            self.assertEqual(self._group_markers(monitor, child.pid),
                             (True, False, False))
            os.kill(descendant_pid, 0)  # still live: acceptance != death
            receipt = monitor.finish(child.pid)  # real scan + real kill
            self.assertEqual(receipt.reason, "watchdog_closed")  # not clean
            self.assertNotEqual(receipt.reason, "completed")
            self.assertFalse(receipt.cleanup_unconfirmed)
            self.assertEqual(receipt.samples, samples_before + 1)
            self._wait_pid_gone(descendant_pid)
        finally:
            if descendant_pid:
                try:
                    os.kill(descendant_pid, 9)
                except (ProcessLookupError, PermissionError):
                    pass
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_q9b_unconfirmed_close_idempotent_finish_then_third_close(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        denied = PermissionError(13, "synthetic denied")
        kill_calls = []

        def denying(pgid, sig):
            kill_calls.append((pgid, sig))
            raise denied

        try:
            monitor.attach(child.pid)
            with patch("os.killpg", side_effect=denying):
                with self.assertRaises(resource.SamplingUnavailable) as first:
                    monitor.close()
                self.assertIs(first.exception.__cause__, denied)
                self.assertEqual(kill_calls, [(child.pid, signal.SIGKILL)])
                self.assertEqual(self._group_markers(monitor, child.pid),
                                 (False, False, False))
                # Later close: zero new kill syscalls, still raises.
                with self.assertRaises(resource.SamplingUnavailable) as second:
                    monitor.close()
                self.assertIs(second.exception.__cause__, denied)
                self.assertEqual(len(kill_calls), 1)
                receipt = monitor.finish(child.pid)
                self.assertEqual(receipt.reason, "watchdog_closed")
                self.assertTrue(receipt.cleanup_unconfirmed)
                self.assertIn("PermissionError", receipt.cleanup_error)
                self.assertIn("errno=13", receipt.cleanup_error)
                kill_calls.clear()
                # Third close after finish popped the group: still
                # raises from the retained first error, no syscall.
                with self.assertRaises(resource.SamplingUnavailable) as third:
                    monitor.close()
                self.assertIs(third.exception.__cause__, denied)
                self.assertEqual(kill_calls, [])
            self.assertIsNone(child.poll())  # every kill was denied
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_q9b_reaped_process_lookup_absent_repeated_close_clean(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        kill_calls = []
        real_killpg = os.killpg

        def counting(pgid, sig):
            if sig == signal.SIGKILL:
                kill_calls.append(pgid)
            return real_killpg(pgid, sig)

        try:
            monitor.attach(child.pid)
            self._kill_child(child)  # owner terminated + reaped
            with patch("os.killpg", side_effect=counting):
                monitor.close()  # ProcessLookupError -> absent, clean
                self.assertEqual(kill_calls, [child.pid])
                self.assertEqual(self._group_markers(monitor, child.pid),
                                 (False, True, False))  # absent, not accepted
                kill_calls.clear()
                monitor.close()  # clean, no signal
                monitor.close()
                self.assertEqual(kill_calls, [])
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertFalse(receipt.cleanup_unconfirmed)
            self.assertIsNone(receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_q9b_finish_then_close_clean_no_signal(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        kill_calls = []
        real_killpg = os.killpg

        def counting(pgid, sig):
            if sig == signal.SIGKILL:
                kill_calls.append(pgid)
            return real_killpg(pgid, sig)

        try:
            monitor.attach(child.pid)
            self._kill_child(child)  # owner terminated + reaped
            receipt = monitor.finish(child.pid)
            if sys.platform == "darwin":
                self.assertEqual(receipt.reason, "completed")
            with patch("os.killpg", side_effect=counting):
                monitor.close()
                monitor.close()
            self.assertEqual(kill_calls, [])
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_q9b_explicit_close_then_exit_noop(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            with monitor:
                monitor.attach(child.pid)
                monitor.close()  # explicit clean close inside the body
            # __exit__'s second close is a no-op success.
            self.assertFalse(monitor._thread.is_alive())
            child.wait(timeout=3)
            receipt = monitor.finish(child.pid)
            self.assertEqual(receipt.reason, "watchdog_closed")
            self.assertFalse(receipt.cleanup_unconfirmed)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_q9b_explicit_close_then_exit_body_preserved_unconfirmed(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        denied = PermissionError(13, "synthetic denied")
        try:
            with patch("os.killpg", side_effect=denied):
                with self.assertRaises(ValueError) as caught:
                    with monitor:
                        monitor.attach(child.pid)
                        with self.assertRaises(resource.SamplingUnavailable):
                            monitor.close()  # explicit first close fails
                        raise ValueError("synthetic body failure")
                # Exit's repeated close raises the retained unconfirmed
                # outcome, noted on the preserved body primary (F1).
                self.assertEqual(str(caught.exception), "synthetic body failure")
                notes = getattr(caught.exception, "__notes__", [])
                self.assertTrue(any("PermissionError" in note for note in notes), notes)
                self.assertTrue(any("errno=13" in note for note in notes), notes)
                receipt = monitor.finish(child.pid)
                self.assertEqual(receipt.reason, "watchdog_closed")
                self.assertTrue(receipt.cleanup_unconfirmed)
                self.assertIn("errno=13", receipt.cleanup_error)
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_q9b_reused_pgid_new_object_independent_markers(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB,
                                            interval=5)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c",
                                  "import time; time.sleep(5)"], start_new_session=True)
        try:
            monitor.attach(child.pid)
            with monitor._lock:
                old_group = monitor._groups[child.pid]
            _r, samples_before, _p, _u, _e = self._group_state(monitor, child.pid)
            self._set_group_fields(monitor, child.pid, reason=None,
                                   samples=samples_before, kill_accepted=True,
                                   group_absent=False, kill_reserved=False,
                                   cleanup_unconfirmed=False, cleanup_error=None)
            empty = resource._GroupEvidence(True, None, 0, 0, ())
            with patch.object(resource.sys, "platform", "darwin"), self._evidence(empty):
                receipt = monitor.finish(child.pid)  # pops the old object
            self.assertEqual(receipt.reason, "completed")
            monitor.attach(child.pid)  # same pgid, new lifecycle object
            with monitor._lock:
                new_group = monitor._groups[child.pid]
            self.assertIsNot(new_group, old_group)
            self.assertEqual((old_group.kill_accepted, old_group.group_absent),
                             (True, False))
            self.assertEqual((new_group.kill_accepted, new_group.group_absent,
                              new_group.kill_reserved), (False, False, False))
        finally:
            self._kill_child(child)
            self._close_quietly(monitor)

    def test_escaped_group_survives_close_documented_limitation(self):
        # Documented open limitation: a descendant that starts its own
        # session/group escapes sampled supervision and close() cannot
        # kill it. The test kills it itself after proving the escape.
        marker = self.cwd / "late"
        pidfile = self.cwd / "escaped.pid"
        escaped_code = (
            f"import os,time; from pathlib import Path; "
            f"Path({str(pidfile)!r}).write_text(str(os.getpid())); "
            f"time.sleep(1.2); Path({str(marker)!r}).write_text('late')")
        leader_code = (
            "import subprocess,sys,time; "
            f"subprocess.Popen([sys.executable,'-I','-S','-B','-c',{escaped_code!r}],"
            "start_new_session=True); time.sleep(5)")
        monitor = resource.ResourceWatchdog(group_limit_bytes=180*MiB, aggregate_limit_bytes=240*MiB)
        monitor.start()
        child = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", leader_code],
                                 start_new_session=True)
        escaped_pid = None
        try:
            monitor.attach(child.pid)
            deadline = time.monotonic() + 3
            while not pidfile.exists():
                self.assertLess(time.monotonic(), deadline, "escaped child never started")
                time.sleep(0.02)
            escaped_pid = int(pidfile.read_text())
            monitor.close()
            child.wait(timeout=3)
            self.assertNotEqual(child.returncode, 0)
            os.kill(escaped_pid, 0)
            deadline = time.monotonic() + 3
            while not marker.exists():
                self.assertLess(time.monotonic(), deadline, "escaped child never wrote marker")
                time.sleep(0.02)
            self.assertEqual(marker.read_text(), "late")
        finally:
            self._close_quietly(monitor)
            self._kill_child(child)
            if escaped_pid:
                try:
                    os.kill(escaped_pid, 9)
                except (ProcessLookupError, PermissionError):
                    pass


class WatchdogAdmissionTests(unittest.TestCase):
    def test_failed_preflight_blocks_launch(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=MiB, aggregate_limit_bytes=MiB)
        with (patch.object(resource, "_samples", side_effect=OSError),
              patch.object(sandbox.subprocess, "Popen") as launch):
            with self.assertRaises(resource.SamplingUnavailable):
                monitor.start()
            with self.assertRaises(resource.SamplingUnavailable):
                sandbox._run(["never"], cwd="/", env={}, timeout=1, output_limit=100, monitor=monitor)
            launch.assert_not_called()

    def test_invalid_limits(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resource.ResourceWatchdog(group_limit_bytes=value, aggregate_limit_bytes=MiB)

    def test_finish_unknown_pgid_no_keyerror_leak(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=MiB, aggregate_limit_bytes=MiB)
        for pgid in (424242, -1, 0, "424242", None, ["x"]):
            with self.subTest(pgid=pgid), self.assertRaises(ValueError):
                monitor.finish(pgid)
        with self.assertRaises(resource.SamplingUnavailable):
            monitor.check(424242)

    def test_receipt_cleanup_defaults_backward_compatible(self):
        receipt = resource.ResourceReceipt(123, 1, 2, 3, 4, "completed", 5)
        self.assertFalse(receipt.cleanup_unconfirmed)
        self.assertIsNone(receipt.cleanup_error)

    def test_double_close_before_start_is_terminal(self):
        monitor = resource.ResourceWatchdog(group_limit_bytes=MiB, aggregate_limit_bytes=MiB)
        monitor.close()
        monitor.close()
        with self.assertRaises(RuntimeError):
            monitor.start()


if __name__ == "__main__":
    unittest.main()
