import unittest
from collections import Counter
from case_studies.expansive_corpus import generate

class ExpansiveCorpusTests(unittest.TestCase):
    def test_ground_truth_and_temporal_integrity(self):
        data = generate()
        self.assertEqual(data, generate())
        self.assertEqual(3840, sum(len(t['turns']) for t in data['threads']))
        self.assertEqual(1056, len(data['questions']))
        counts = Counter(q['split'] for q in data['questions'])
        self.assertEqual(counts['calibration'], counts['holdout'])
        index = {}
        for thread in data['threads']:
            turns = thread['turns']
            self.assertEqual(sorted(t['date'] for t in turns), [t['date'] for t in turns])
            seen = set()
            for turn in turns:
                self.assertNotIn(turn['label'], seen)
                if turn['replaces']:
                    self.assertIn(turn['replaces'], seen)
                seen.add(turn['label'])
                index[(thread['name'],turn['label'])] = turn
        for q in data['questions']:
            if q['expected_label']:
                turn = index[(q['thread'],q['expected_label'])]
                self.assertIn(q['expected_answer'], turn['user'] + turn['assistant'])
            else:
                self.assertIsNone(q['expected_answer'])

if __name__ == '__main__': unittest.main()
