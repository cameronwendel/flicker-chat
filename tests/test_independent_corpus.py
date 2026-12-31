import unittest
from case_studies.independent_corpus import generate

class IndependentCorpusTest(unittest.TestCase):
    def test_labels_truth_and_cold_sources(self):
        corpus=generate()
        self.assertEqual(corpus,generate())
        threads={t['name']:t for t in corpus['threads']}
        self.assertGreaterEqual(len(corpus['questions']),80)
        self.assertEqual(len(corpus['questions']),len({q['query'] for q in corpus['questions']}))
        calibration={q['thread'] for q in corpus['questions'] if q['split']=='calibration'}
        holdout={q['thread'] for q in corpus['questions'] if q['split']=='holdout'}
        self.assertFalse(calibration & holdout)
        for q in corpus['questions']:
            turns=threads[q['thread']]['turns']
            if q['expected_label'] is None:
                self.assertIsNone(q['expected_answer'])
                continue
            matches=[(i,t) for i,t in enumerate(turns) if t['label']==q['expected_label']]
            self.assertEqual(1,len(matches))
            i,turn=matches[0]
            self.assertLess(i,len(turns)-3)
            self.assertIn(q['expected_answer'].casefold(),(turn['user']+' '+turn['assistant']).casefold())
