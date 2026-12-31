"""POSIX supervision of fixed, synthetic Python diagnostics only."""

import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

from flicker_chat import sandbox


@unittest.skipUnless(os.name == "posix", "POSIX process groups required")
class NativeSupervisionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_script(self, script, **kwargs):
        options = dict(cwd=self.root, env={"PATH": "/usr/bin:/bin"}, timeout=4,
                       output_limit=4096)
        options.update(kwargs)
        return sandbox._run([sys.executable, "-I", "-S", "-B", "-c", script], **options)

    def test_normal_exit_and_stdin(self):
        with tempfile.TemporaryFile() as source:
            source.write(b"synthetic input")
            source.seek(0)
            result = self.run_script("import sys; print(sys.stdin.read()); print('err', file=sys.stderr)",
                                     stdin=source)
        self.assertEqual(0, result.exit_code)
        self.assertEqual("synthetic input\n", result.stdout.head)
        self.assertEqual("err\n", result.stderr.head)
        self.assertTrue(result.stdout.complete and result.stderr.complete)
        self.assertGreater(result.elapsed_seconds, 0)
        self.assertFalse(result.cancelled or result.timed_out or result.output_limited)

    def test_cancel_even_after_both_pipes_close(self):
        started = time.monotonic()
        result = self.run_script("import os,time; os.close(1); os.close(2); time.sleep(10)",
                                 cancel=lambda: time.monotonic() - started > 0.15)
        self.assertTrue(result.cancelled)
        self.assertFalse(result.timed_out)
        self.assertLess(result.elapsed_seconds, 3)
        self.assertIsNotNone(result.exit_code)

    def test_timeout_even_after_both_pipes_close(self):
        result = self.run_script("import os,time; os.close(1); os.close(2); time.sleep(10)", timeout=0.2)
        self.assertTrue(result.timed_out)
        self.assertFalse(result.cancelled)
        self.assertGreaterEqual(result.elapsed_seconds, 0.2)
        self.assertLess(result.elapsed_seconds, 3)

    def test_output_flood_is_bounded_and_incomplete(self):
        result = self.run_script("import os; os.write(1,b'x'*1000000); os.write(2,b'y'*1000000)",
                                 output_limit=1000)
        self.assertTrue(result.output_limited)
        self.assertFalse(result.stdout.complete)
        self.assertLessEqual(result.stdout.bytes_seen + result.stderr.bytes_seen, 1001)
        self.assertLessEqual(len(result.stdout.head), 2048)

    def test_parent_exit_kills_descendant_holding_pipes(self):
        ready = self.root / "ready"
        late = self.root / "late"
        child = ("from pathlib import Path; import time; "
                 f"Path({str(ready)!r}).write_text('ready'); "
                 f"time.sleep(0.8); Path({str(late)!r}).write_text('escaped')")
        script = ("import subprocess,sys,time; from pathlib import Path; "
                  f"subprocess.Popen([sys.executable,'-I','-S','-B','-c',{child!r}]); "
                  f"ready=Path({str(ready)!r}); "
                  "deadline=time.monotonic()+2\n"
                  "while not ready.exists() and time.monotonic()<deadline: time.sleep(.01)\n"
                  "print('parent finished', flush=True)")
        result = self.run_script(script)
        self.assertTrue(ready.exists())
        self.assertEqual(0, result.exit_code)
        self.assertFalse(result.timed_out)
        self.assertLess(result.elapsed_seconds, 3)
        time.sleep(0.9)
        self.assertFalse(late.exists())

    def test_cancel_callback_exception_still_cleans_up(self):
        def fail():
            raise RuntimeError("synthetic cancellation failure")
        with self.assertRaisesRegex(RuntimeError, "synthetic cancellation"):
            self.run_script("import time; time.sleep(10)", cancel=fail)
