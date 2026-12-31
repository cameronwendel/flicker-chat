import sqlite3
import unittest

from flicker_chat import recall


class RecallTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        recall.install(self.db)

    def add(self, turn, user, assistant="", thread="A"):
        recall.index_turn(self.db, thread, turn, user, assistant)

    def search(self, query, **options):
        return recall.search(self.db, "A", query, **options)

    def test_precise_and_one_hop_only(self):
        self.add(1, "The lighthouse access code is Ember-47.")
        self.add(2, "Lighthouse keeper lives at Clover Bay.")
        self.add(3, "Clover Bay has a ferry.")
        self.add(4, "The school access code is 518.")
        active, related = self.search("What was the lighthouse access code?")
        self.assertEqual([1], [r["turn_id"] for r in active])
        self.assertEqual([2], [r["turn_id"] for r in related])
        self.assertEqual(["lighthouse"], related[0]["terms"])
        self.assertIn("Ember-47", active[0]["question"])

    def test_speakers_and_user_evidence(self):
        self.add(1, "My locker number is 42.")
        self.add(2, "What is my locker number?", "Your locker number is 100.")
        self.add(3, "Guess.", "Your locker number is 999.")
        active, _ = self.search("locker number")
        self.assertEqual([1, 2, 3], [r["turn_id"] for r in active])
        self.assertEqual("User: My locker number is 42.", active[0]["summary"])
        self.assertIn("Assistant: Your locker number is 999.", active[2]["summary"])

    def test_identifier_and_clipping(self):
        self.add(1, "Vault?", "padding " * 100 + "Found Ember-47 in vault." + " padding" * 100)
        self.add(2, "Vault Ember-48.")
        active, _ = self.search('vault "EMBER-47" OR *')
        self.assertEqual([1], [r["turn_id"] for r in active])
        self.assertIn("Ember-47", active[0]["answer"])
        self.assertLess(len(active[0]["answer"]), 250)
        self.assertEqual(([], []), self.search("vault Ember-49"))

    def test_recency_and_rarity(self):
        self.add(1, "Opal migration")
        for i in range(2, 100):
            self.add(i, "Run migration now")
        active, _ = self.search("migration", limit=2)
        self.assertEqual([99, 98], [r["turn_id"] for r in active])
        active, _ = self.search("Opal deployment now", limit=1)
        self.assertEqual(1, active[0]["turn_id"])

    def test_foreign_term_frequencies_cannot_change_the_shortlist(self):
        self.add(1, "orchid ferry " + "long " * 20)
        for i in range(2, 85):
            self.add(i, "ferry")
        before = self.search("orchid ferry")
        self.assertEqual([1], [hit["turn_id"] for hit in before[0]])
        for i in range(200):
            self.add(i, "orchid", thread="B")
        self.assertEqual(before, self.search("orchid ferry"))

    def test_repeated_topic_is_browsable_but_not_evidence_of_an_unknown_detail(self):
        for i in range(1, 14):
            self.add(i, f"Case AX-905, meeting date {i}. The monitors were delivered.")
        for query in ("What was the inspection date for AX-905?",
                      "Which chairs were delivered for AX-905?",
                      "Why was AX-905 canceled?"):
            with self.subTest(query=query):
                active, related = self.search(query)
                self.assertEqual([], active)
                self.assertTrue(related)
        for query in ("AX-905", "What was the meeting date for AX-905?"):
            self.assertEqual(13, self.search(query)[0][0]["turn_id"])

    def test_missing_detail_can_match_an_inflection_without_relaxing_identifier(self):
        for i in range(1, 14):
            self.add(i, f"AX-905 progress note {i}")
        self.add(14, "AX-905 " + "filler " * 120 + "Repairs failed because of frost.")
        self.add(15, "AX-906 repair failed because of heat.")
        active, _ = self.search("Why did the AX-905 repair fail?")
        self.assertEqual([14], [row["turn_id"] for row in active])
        self.assertIn("frost", active[0]["question"])
        self.assertIn("repairs", active[0]["terms"])
        self.assertEqual(([], []), self.search("Why did the AX-907 repair fail?"))

    def test_inflections_in_short_conversations_preserve_identifier_and_scope(self):
        self.add(1, "AX-905 repairs failed because of frost.")
        self.add(2, "AX-906 repair failed because of heat.")
        self.add(3, "AX-907 repairs failed because of rain.", thread="other")
        active, _ = self.search("Why did the AX-905 repair fail?")
        self.assertEqual([1], [row["turn_id"] for row in active])
        self.assertIn("frost", active[0]["question"])
        self.assertEqual(([], []), self.search("Why did AX-907 repair fail?"))

    def test_inflected_single_term_can_find_a_source(self):
        self.add(1, "Preparations took longer than expected.")
        self.assertEqual([1], [row["turn_id"] for row in self.search("preparation")[0]])

    def test_japanese_substring_cues_and_thread_isolation(self):
        self.add(1, "会議の場所は東京駅です。")
        self.add(2, "会議の場所は京都駅です。", thread="other")
        active, _ = self.search("東京駅の場所は？")
        self.assertEqual([1], [row["turn_id"] for row in active])
        self.assertNotIn(2, [r["turn_id"] for r in self.search("京都駅")[0]])

    def test_japanese_index_migrates_existing_rows(self):
        self.add(1, "会議の場所は東京駅です。")
        self.db.execute("UPDATE recall SET user_terms='会議の場所は東京駅です'")
        self.db.execute("DELETE FROM recall_meta")
        recall.install(self.db)
        self.assertEqual([1], [r["turn_id"] for r in self.search("東京駅")[0]])
        recall.install(self.db)
        self.assertEqual(1, self.db.execute("SELECT count(*) FROM recall").fetchone()[0])

    def test_japanese_cues_do_not_relax_identifier(self):
        self.add(1, "案件 AX-905 の会議場所は東京駅です。")
        self.add(2, "案件 AX-906 の会議場所は京都駅です。")
        self.assertEqual([1], [r["turn_id"] for r in self.search("AX-905の会議場所")[0]])
        self.assertEqual(([], []), self.search("AX-907 の会議場所"))

    def test_thread_isolation_replacement_forget_and_rollback(self):
        other = 'a" OR *'
        self.add(1, "Orchid violet", thread=other)
        self.add(1, "Orchid violet")
        self.add(1, "Orchid lily")
        self.assertEqual(([], []), self.search("violet"))
        active, related = self.search("Orchid")
        self.assertEqual(1, len(active))
        self.assertEqual([], related)
        self.db.commit()
        recall.forget(self.db, "A")
        self.assertEqual(([], []), self.search("Orchid"))
        self.assertTrue(recall.search(self.db, other, "violet")[0])
        self.db.rollback()
        self.assertTrue(self.search("lily")[0])

    def test_no_evidence(self):
        self.add(1, "The access code for the gallery is 98.")
        for query in ("", "???", "what did I say?", "museum access code"):
            self.assertEqual(([], []), self.search(query))
        self.assertEqual(([], []), self.search("gallery", limit=0))
