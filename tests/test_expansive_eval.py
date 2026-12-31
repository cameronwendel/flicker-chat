"""Exercise actual ingestion, evidence and split scoring with a fake encoder."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from case_studies import expansive_eval


class ExpansiveEvaluationTest(unittest.TestCase):
    def test_calibration_and_answer_span(self):
        turns = [dict(date=f'2025-01-{i:02}T12:00:00Z', user=f'the gate is blue {i}',
                      assistant='Noted.', label=f'x{i}', replaces=None) for i in range(1, 7)]
        questions = [dict(thread='a', query='which gate', expected_label='x1', expected_answer='blue',
                          kind='answerable', split='calibration'),
                     dict(thread='a', query='unrelated', expected_label=None, kind='unanswerable', split='calibration'),
                     dict(thread='a', query='which gate', expected_label='x1', expected_answer='blue',
                          kind='answerable', split='holdout'),
                     dict(thread='a', query='unrelated', expected_label=None, kind='unanswerable', split='holdout')]
        corpus = dict(threads=[dict(name='a', turns=turns)], questions=questions)
        real_build = expansive_eval.memory.build
        scoring_budgets = []

        def observe_build(*args, **kwargs):
            if isinstance(kwargs.get('vector_hits'), list):
                scoring_budgets.append(kwargs.get('budget'))
            return real_build(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'out.json'
            args = ['test', '--model', 'fixture', '--profile', 'plain', '--threshold', '0.3', '--output', str(output)]
            with patch.object(expansive_eval, 'generate', return_value=corpus), \
                 patch('flicker_chat.semantic._embed', side_effect=lambda m, p, x: [(1.0, 0.0) for _ in x]), \
                 patch.object(expansive_eval.memory, 'build', side_effect=observe_build), \
                 patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                expansive_eval.main()
            report = json.loads(output.read_text())
        self.assertEqual(0.3, report['threshold'])
        self.assertEqual(2, report['evaluation_version'])
        self.assertEqual(dict(context=32768, max_output=512, target=0,
                              limit=3276, unit='estimated tokens'), report['scoring_budget'])
        self.assertEqual(4, len(scoring_budgets))
        self.assertTrue(all(b is not None and b.public() == report['scoring_budget']
                            for b in scoring_budgets))
        self.assertLess(scoring_budgets[0].count(b'a' * 300), 300)
        self.assertEqual(3, report['vector_count'])
        self.assertEqual(1, report['metrics']['holdout:fixed:total']['answer_in_packed_span'])
        self.assertFalse(report['calibration_feasible'])
        self.assertIsNone(report['calibrated_threshold'])
        self.assertEqual(1, report['calibration_negative_count'])


if __name__ == '__main__':
    unittest.main()
