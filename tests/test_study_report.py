"""Check the saved synthetic report served by the case study viewer."""

import unittest

from flicker_chat.__main__ import study_report
from case_studies.__main__ import replay, load_cases
from flicker_chat.budget import Budget


class ReportTests(unittest.TestCase):
    def test_each_saved_prompt_has_a_fixture_and_answers_or_rejection(self):
        report = study_report()
        self.assertEqual(24, len(report["cases"]))
        fixtures = {case["id"]: case for case in load_cases()}
        for saved in report["cases"]:
            self.assertEqual(fixtures[saved["id"]]["query"], saved["question"])
            self.assertEqual(len(saved["required"]), len(saved["source_notes"]))
            for run in saved["runs"].values():
                if saved["expected_rejection"]:
                    self.assertTrue(run["expected_rejection"])
                else:
                    self.assertTrue(run["generation"]["answer"])

    def test_misleading_overlaps(self):
        for case in load_cases():
            if case["category"] == "misleading-overlap":
                row = replay(case, Budget(32768))["runs"]["tiered"]
                self.assertEqual([], row["forbidden_packed"], case["id"])
                self.assertEqual([], row["required_missed"], case["id"])
