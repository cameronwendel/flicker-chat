"""Integrity checks for the synthetic year-long evaluation fixture."""
import unittest
from datetime import datetime
from case_studies.year_corpus import generate

class YearCorpusTests(unittest.TestCase):
    def test_dates_labels_and_question_references(self):
        corpus = generate()
        self.assertEqual(corpus, generate())
        threads = {thread['name']: thread for thread in corpus['threads']}
        self.assertGreaterEqual(len(threads['year-long mixed conversation']['turns']), 300)
        self.assertGreaterEqual(len(corpus['questions']), 100)
        for thread in threads.values():
            labels = set()
            dates = []
            for turn in thread['turns']:
                self.assertNotIn(turn['label'], labels)
                if turn['replaces']:
                    self.assertIn(turn['replaces'], labels)
                labels.add(turn['label'])
                dates.append(datetime.fromisoformat(turn['date'].replace('Z', '+00:00')))
            self.assertEqual(dates, sorted(dates))
            if thread['name'] == 'year-long mixed conversation':
                self.assertEqual('2025-01-01', dates[0].date().isoformat())
            self.assertEqual('2025-12-31', dates[-1].date().isoformat())
        for question in corpus['questions']:
            self.assertIn(question['thread'], threads)
            if question['expected_label'] is not None:
                self.assertIn(question['expected_label'], {t['label'] for t in threads[question['thread']]['turns']})
            else:
                self.assertEqual('unanswerable', question['kind'])
