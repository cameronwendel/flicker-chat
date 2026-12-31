"""Structural and ground-truth checks for the Hermes-generated evaluation corpus."""
import unittest
from collections import defaultdict
from datetime import datetime, timezone

from case_studies.hermes_corpus import generate


class HermesCorpusTest(unittest.TestCase):
    def test_schema_chronology_ground_truth_and_split_isolation(self):
        corpus = generate()
        self.assertEqual(corpus, generate(), 'Corpus must be reproducible')
        self.assertTrue(corpus['threads'])
        self.assertTrue(corpus['questions'])
        threads = {}
        for thread in corpus['threads']:
            name = thread['name']
            self.assertTrue(name and isinstance(name, str))
            self.assertNotIn(name, threads)
            threads[name] = thread
            turns = thread['turns']
            self.assertGreaterEqual(len(turns), 4)
            seen, dates = {}, []
            for i, turn in enumerate(turns):
                for field in ('label', 'date', 'user', 'assistant'):
                    self.assertIsInstance(turn[field], str)
                self.assertTrue(turn['label'] and turn['user'].strip())
                self.assertLessEqual(len(turn['user']), 10000)
                self.assertLessEqual(len(turn['assistant']), 10000)
                self.assertNotIn(turn['label'], seen)
                value = datetime.fromisoformat(turn['date'].replace('Z', '+00:00'))
                self.assertIsNotNone(value.tzinfo)
                dates.append(value.astimezone(timezone.utc))
                if turn.get('replaces') is not None:
                    self.assertIn(turn['replaces'], seen, 'Correction must follow its source')
                seen[turn['label']] = i
            self.assertEqual(dates, sorted(dates), name)
        splits = defaultdict(set)
        families = defaultdict(set)
        prompts = defaultdict(set)
        for q in corpus['questions']:
            thread = threads[q['thread']]
            split = q['split']
            self.assertIn(split, ('calibration', 'holdout'))
            splits[split].add(q['thread'])
            if thread.get('family'):
                families[split].add(thread['family'])
            query = q['query']
            self.assertIsInstance(query, str)
            self.assertTrue(query.strip())
            self.assertLessEqual(len(query), 3000)
            prompts[split].add(' '.join(query.casefold().split()))
            label, answer = q.get('expected_label'), q.get('expected_answer')
            if label is None:
                self.assertIsNone(answer)
                self.assertIn(q['kind'], ('unanswerable', 'ambiguous'))
                continue
            self.assertTrue(isinstance(answer, str) and answer.strip())
            matching = [(i, turn) for i, turn in enumerate(thread['turns']) if turn['label'] == label]
            self.assertEqual(len(matching), 1, q['query'])
            i, source = matching[0]
            self.assertLess(i, len(thread['turns']) - 3, 'Expected source must be cooled')
            self.assertIn(answer.casefold(), (source['user'] + '\n' + source['assistant']).casefold(), q['query'])
            self.assertNotIn(answer.casefold(), query.casefold(), 'Answer appears in its question')
            for other in thread['turns']:
                if other['label'] != label:
                    self.assertNotIn(answer.casefold(), (other['user'] + '\n' + other['assistant']).casefold(), 'Answer repeated outside source')
            if q['kind'] != 'retained_fact':
                self.assertFalse(any(turn.get('replaces') == label for turn in thread['turns'][i + 1:]), 'Gold source is superseded')
        self.assertTrue(splits['calibration'])
        self.assertTrue(splits['holdout'])
        self.assertFalse(splits['calibration'] & splits['holdout'])
        self.assertFalse(families['calibration'] & families['holdout'])
        self.assertFalse(prompts['calibration'] & prompts['holdout'], 'Identical question leaked across splits')


if __name__ == '__main__':
    unittest.main()
