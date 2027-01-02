"""Content preferences cannot bypass normal routing admission."""
import unittest
from flicker_chat import memory, routing
from tests.test_routing import choices


class AdaptivePreferencesTest(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(':memory:')
        memory.install(self.db)
        self.pool = routing.configure(choices('adaptive')).pool

    def tearDown(self):
        self.db.close()

    def preference(self):
        names = (*routing.SHAPES, 'general')
        result = [dict(strengths={name: 0 for name in names}, outcomes={name: 0 for name in names}) for _ in self.pool.routes]
        result[1]['strengths']['code'] = 2
        return result

    def test_signal_only_within_comparable_headroom(self):
        flags = routing.shape(self.db, None, 'Debug this python code')
        self.assertIn('code', flags)
        scores = routing.preference_scores(self.pool, self.preference(), flags)
        self.assertEqual(1, self.pool.view(scores)['next_index'])
        self.pool.routes[1].usage.used = 100
        self.assertEqual(1, self.pool.view(scores)['next_index'])
        self.assertEqual(0, self.pool.view([(0, 0), (0, 0)])['next_index'])
        self.pool.routes[1].usage.used = 101
        self.assertEqual(0, self.pool.view(scores)['next_index'])
        with self.assertRaisesRegex(ValueError, 'destination changed'):
            self.pool.claim(1, 'revision', scores)
        self.assertIsNone(self.pool.active)

    def test_bad_preferences_rejected_and_default_unchanged(self):
        self.assertEqual(0, self.pool.view()['next_index'])
        bad = self.preference()
        bad[0]['outcomes']['code'] = 11
        with self.assertRaises(ValueError):
            routing.preference_scores(self.pool, bad, ['code'])
        self.assertEqual(['general'], routing.shape(self.db, None, 'Hello'))

    def test_outcomes_and_recent_correction(self):
        key = memory.create(self.db)
        for text in ("First", "Second"):
            memory.append(self.db, key, text, "OK", memory.build(self.db, key, text), "model")
        from flicker_chat import ledger
        ledger.supersede(self.db, key, 1, 2)
        self.assertEqual(["math", "correction"], routing.shape(self.db, key, "2 + 3"))
        prefs = self.preference()
        prefs[1]["outcomes"]["correction"] = 1
        scores = routing.preference_scores(self.pool, prefs, ["correction"])
        self.assertEqual(1, self.pool.view(scores)["next_index"])
        prefs[0]["strengths"]["correction"] = 1
        scores = routing.preference_scores(self.pool, prefs, ["correction"])
        self.assertEqual(0, self.pool.view(scores)["next_index"])

    def test_nonadaptive_selection_ignores_preferences(self):
        self.pool.mode = 'round_robin'
        scores = routing.preference_scores(self.pool, self.preference(), ['code'])
        self.assertEqual(0, self.pool.view(scores)['next_index'])


if __name__ == '__main__':
    unittest.main()
