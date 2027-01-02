"""Synthetic provider continuation checks, without network or user data."""

import unittest
from unittest.mock import patch

from case_studies.hermes_diverse_v2 import import_continuation


class ImportContinuationChecks(unittest.TestCase):
    def test_synthetic_provider_formats_and_selected_message_boundary(self):
        with patch("socket.socket", side_effect=AssertionError("unexpected network")):
            for provider in ("Claude", "ChatGPT", "Open WebUI"):
                with self.subTest(provider=provider):
                    result = import_continuation.run_case(provider)
                    self.assertTrue(result["quarantined"])
                    self.assertTrue(result["selected_message_in_prompt"])
                    self.assertTrue(result["unselected_message_excluded"])
                    self.assertTrue(result["hosted_blocked"])
                    self.assertTrue(result["restriction_after_deletion"])

    def test_unsupported_provider_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            import_continuation.provider_fixture("Other")

    def test_long_conversation_remains_quarantined_and_attaches_one_message(self):
        with patch("socket.socket", side_effect=AssertionError("unexpected network")):
            for provider in ("Claude", "ChatGPT", "Open WebUI"):
                with self.subTest(provider=provider):
                    result = import_continuation.run_long_case(provider)
                    self.assertEqual(result["imported_messages"], 398)
                    self.assertTrue(result["selected_message_in_prompt"])
                    self.assertTrue(result["unselected_message_excluded"])
                    self.assertTrue(result["local_only"])


if __name__ == "__main__":
    unittest.main()
