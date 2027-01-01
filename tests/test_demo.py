"""The terminal demo uses real recall and never opens the normal archive."""

import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from flicker_chat import __main__ as app, ledger, memory


class NorthPointDemoTests(unittest.TestCase):
    def test_demo_recalls_the_replacement_offline_in_a_fresh_archive_each_time(self):
        connect = memory.connect

        def in_memory_only(path):
            self.assertEqual(path, ":memory:")
            return connect(path)

        outputs = []
        with patch.object(sys, "argv", ["flicker_chat", "--demo"]), \
                patch.object(memory, "connect", side_effect=in_memory_only), \
                patch("socket.socket", side_effect=AssertionError("unexpected network access")):
            for _ in range(2):
                with redirect_stdout(io.StringIO()) as output:
                    app.main()
                outputs.append(output.getvalue())
        self.assertEqual(outputs[0], outputs[1])
        before, after = outputs[0].split("3. After three unrelated notes")
        self.assertIn("east pier", before)
        self.assertIn("west steps", after)
        self.assertNotIn("east pier", after)
        self.assertIn("from turn 5 to turn 13", after)

    def test_demo_cannot_report_success_without_a_correction(self):
        with patch.object(sys, "argv", ["flicker_chat", "--demo"]), \
                patch.object(ledger, "supersede"), redirect_stdout(io.StringIO()) as output:
            with self.assertRaisesRegex(RuntimeError, "correction link"):
                app.main()
        self.assertNotIn("Demo complete", output.getvalue())

    def test_demo_rejects_archive_model_and_agent_options_before_startup(self):
        with patch.object(memory, "connect", side_effect=AssertionError("unexpected archive access")):
            for args in (["--db", "existing.sqlite3"], ["--model", "example"], ["--agent-mode"]):
                with self.subTest(args=args), patch.object(sys, "argv", ["flicker_chat", "--demo", *args]), \
                        redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as result:
                    app.main()
                self.assertEqual(result.exception.code, 2)
                self.assertIn("Use --demo alone", error.getvalue())
