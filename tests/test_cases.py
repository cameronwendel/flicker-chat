import unittest
from collections import Counter
from unittest.mock import patch

from case_studies.__main__ import load_cases, replay, summary
from flicker_chat.budget import Budget


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases()
        cls.results = {case["id"]: replay(case, Budget()) for case in cls.cases}

    def test_fixture_coverage_and_invariants(self):
        categories = Counter(case["category"] for case in self.cases)
        self.assertEqual({
            "pronoun": 4, "correction": 4, "commitment": 4,
            "topic-return": 4, "misleading-overlap": 4, "isolation": 4,
        }, categories)
        self.assertEqual(len(self.cases), len(self.results))
        self.assertEqual(1001, self.results["commitment-high-volume"]["exchanges"])
        for mode in ("recent", "tiered"):
            scores = summary(list(self.results.values()), mode)
            self.assertEqual(1, scores["expected_rejections"])
            for field in ("budget_overruns", "scope_leaks", "unexpected_rejections", "missed_rejections"):
                self.assertEqual(0, scores[field], field)

    def test_recent_control_and_correction(self):
        recent = self.results["pronoun-recent-boat"]["runs"]
        self.assertEqual(["boat"], recent["recent"]["required_packed"])
        restart = self.results["topic-return-restart"]
        self.assertTrue(restart["reopened"])
        self.assertEqual(["source"], restart["runs"]["recent"]["required_missed"])
        self.assertEqual(["source"], restart["runs"]["tiered"]["required_packed"])
        correction = self.results["correction-old-wording"]["runs"]["tiered"]
        self.assertEqual(["new"], correction["required_packed"])
        self.assertEqual([], correction["forbidden_packed"])

    def test_optional_local_generation(self):
        case = next(case for case in self.cases if case["id"] == "pronoun-recent-boat")
        with patch("case_studies.__main__.providers.generate", return_value=("Merganser", 58)) as generate:
            result = replay(case, Budget(max_output=128), model="test-model", port=8888)
        self.assertEqual(2, generate.call_count)
        for request in generate.call_args_list:
            self.assertEqual(("local", "test-model"), request.args[:2])
            self.assertEqual(8888, request.kwargs["port"])
            self.assertEqual(128, request.kwargs["max_output"])
            self.assertTrue(request.args[2][-1]["content"].endswith(case["query"]))
        for run in result["runs"].values():
            self.assertEqual(58, run["generation"]["provider_input_tokens"])
            self.assertTrue(run["generation"]["string_check"]["passed"])
