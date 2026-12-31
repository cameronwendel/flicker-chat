import unittest
from unittest.mock import patch
from case_studies import answer_eval


class AnswerEvalTests(unittest.TestCase):
    def test_mock_does_not_call_provider_and_reports_grounding(self):
        with patch('flicker_chat.providers.generate', side_effect=AssertionError('unexpected model call')):
            result = answer_eval.run()
        self.assertEqual(24, len(result['cases']))
        self.assertTrue(all(row['grade']['review_required'] for row in result['cases']))
        self.assertTrue(all(row['grade']['answer_status'] == 'abstention_phrase_present' for row in [row for row, case in zip(result['cases'], answer_eval.CASES) if not case['expected']]))

    def test_unsupported_citations_and_missing_answer(self):
        case = answer_eval.CASES[0]
        result = answer_eval.grade(case, 'It is in the red box, Turn 9.', {'evidence': [{'seq': 1}]})
        self.assertEqual([9], result['unsupported_citations'])
        self.assertEqual(['blue locker'], result['expected_terms_missing'])
        self.assertEqual('needs_review', result['answer_status'])

    def test_citation_to_omitted_expected_source_is_not_grounded(self):
        result = answer_eval.grade(answer_eval.CASES[0], 'blue locker (Turn 1)', {'evidence': [{'seq': 3}]})
        self.assertFalse(result['expected_source_was_supplied'])
        self.assertFalse(result['cites_expected_source'])
        self.assertEqual([1], result['unsupported_citations'])

    def test_abstention_is_signal_not_a_verdict(self):
        result = answer_eval.grade(answer_eval.CASES[-1], "I don't know, maybe 123.", {'evidence': []})
        self.assertTrue(result['abstention_phrase'])
        self.assertTrue(result['review_required'])
