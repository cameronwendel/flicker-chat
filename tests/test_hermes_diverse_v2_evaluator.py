import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from flicker_chat.budget import Budget

from case_studies.hermes_diverse_v2 import evaluator as ev


def fixture():
    messages = []
    texts = [
        ("user", "The antenna is on the red roof."),
        ("assistant", "I'll remember the roof."),
        ("user", "Correction: use the blue roof."),
        ("assistant", "The blue roof is current."),
        ("user", "Pack the battery."),
        ("assistant", "The battery is packed."),
        ("user", "Bring the map."),
        ("assistant", "The map is ready."),
        ("user", "Check the weather."),
        ("assistant", "Weather checked."),
    ]
    for i, (role, text) in enumerate(texts):
        messages.append(dict(id=f"m{i}", role=role, text=text, timestamp=f"2025-01-01T00:{i:02d}:00Z", filler=False))
    text = messages[2]["text"]
    span = dict(message_id="m2", quote="blue roof", start=text.index("blue roof"), end=text.index("blue roof")+9)
    return [dict(id="thread", domain="equipment planning", scenario_family="equipment", split="dev",
                 origin="fictional authored", messages=messages,
                 corrections=[dict(older_id="m0", newer_id="m2", mode="explicit")],
                 probes=[dict(id="p1", query="Where is the antenna?", kind="correction",
                              expected_answer="blue roof", source_spans=[span], surface_expected=True, notes="test")])]


class ValidatorTests(unittest.TestCase):
    def test_good_fixture(self):
        errors, counts = ev.check_corpus(fixture())
        self.assertEqual(errors, [])
        self.assertEqual(counts["messages"], 10)

    def test_reports_unmet_corpus_targets(self):
        errors, counts = ev.check_corpus(fixture())
        self.assertFalse(errors)
        missing = ev.completeness(counts)
        self.assertTrue(any("40–60" in item for item in missing))
        self.assertTrue(any("holdout" in item for item in missing))
        self.assertTrue(any("filler" in item for item in missing))

    def test_rejects_empty_corpus(self):
        self.assertTrue(ev.check_corpus([])[0])

    def test_source_fingerprint_includes_dependent_modules_and_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "memory.py").write_text("memory", encoding="utf-8")
            (root / "knowledge.py").write_text("before", encoding="utf-8")
            before = ev.production_source_hashes(root)
            self.assertEqual(set(before), {"flicker_chat/memory.py", "flicker_chat/knowledge.py"})
            (root / "knowledge.py").write_text("after", encoding="utf-8")
            after = ev.production_source_hashes(root)
            self.assertNotEqual(before["flicker_chat/knowledge.py"], after["flicker_chat/knowledge.py"])
            self.assertEqual(before["flicker_chat/memory.py"], after["flicker_chat/memory.py"])

    def test_rejects_broken_links_and_labels(self):
        variants = [
            lambda t: t[0]["probes"][0].update(source_spans=[dict(message_id="m2", quote="wrong", start=0, end=5)]),
            lambda t: t[0]["corrections"][0].update(older_id="missing"),
            lambda t: t[0]["messages"][0].update(timestamp="2025-01-01T00:20:00Z"),
            lambda t: t[0]["messages"][0].update(timestamp=None),
            lambda t: t[0]["probes"][0].update(expected_answer=123),
            lambda t: t[0]["messages"][1].update(id="m0"),
            lambda t: t[0]["probes"][0].update(source_spans=[]),
            lambda t: t[0]["probes"][0].update(surface_expected="false"),
            lambda t: t[0]["probes"][0].update(acceptable_span_sets=[[]]),
            lambda t: t[0]["probes"][0].update(acceptable_span_sets=[[True]]),
            lambda t: t[0]["probes"][0].update(acceptable_span_sets=[[3]]),
        ]
        for change in variants:
            data = fixture()
            change(data)
            with self.subTest(change=change):
                self.assertTrue(ev.check_corpus(data)[0])

    def test_rejects_family_split_overlap(self):
        data = fixture()
        second = copy.deepcopy(data[0])
        second["id"] = "second"
        second["split"] = "holdout"
        for msg in second["messages"]:
            msg["id"] = "2" + msg["id"]
        second["corrections"][0].update(older_id="2m0", newer_id="2m2")
        second["probes"][0].update(id="p2", source_spans=[{**second["probes"][0]["source_spans"][0], "message_id": "2m2"}])
        data.append(second)
        self.assertTrue(any("both" in e for e in ev.check_corpus(data)[0]))


class ProductionReplayTests(unittest.TestCase):
    def test_actual_evidence_matches_offsets_and_ledger(self):
        result = ev.evaluate(fixture(), Budget())[0]
        self.assertEqual(result["span_status"], "all_supplied", result)
        self.assertTrue(any(e["seq"] == 2 and e["role"] == "user" for e in result["evidence"]))
        self.assertFalse(any(e["seq"] == 1 for e in result["evidence"]))
        self.assertLessEqual(result["used"], result["limit"])

    def test_explicit_link_applies_when_replacement_is_appended(self):
        data = fixture()
        actual = ev.ledger.supersede
        observed = []

        def capture(db, key, older, newer):
            observed.append(db.execute("SELECT count(*) FROM turns WHERE thread=?", (key,)).fetchone()[0])
            return actual(db, key, older, newer)

        with patch.object(ev.ledger, "supersede", side_effect=capture):
            ev.evaluate(data, Budget())
        self.assertEqual(observed, [2])

    def test_implicit_update_never_becomes_a_ledger_link(self):
        data = fixture()
        data[0]["corrections"][0]["mode"] = "implicit"
        with patch.object(ev.ledger, "supersede", side_effect=AssertionError("invented ledger correction")):
            ev.evaluate(data, Budget())

    def test_explicit_whole_exchange_suppresses_unaffected_old_fact(self):
        data = fixture()
        old = data[0]["messages"][0]
        old["text"] = "The antenna is on the red roof. The equipment label is AR-42."
        quoted = "AR-42"
        start = old["text"].index(quoted)
        data[0]["probes"].append(dict(
            id="surviving_fact", query="What is the equipment label AR-42?", kind="exact",
            expected_answer=quoted, source_spans=[dict(message_id="m0", quote=quoted, start=start, end=start+len(quoted))],
            surface_expected=True, notes="The replacement changes the roof only."))
        result = {item["probe_id"]: item for item in ev.evaluate(data, Budget())}["surviving_fact"]
        self.assertEqual(result["span_status"], "missing_or_clipped")
        self.assertFalse(result["observed_acceptable_set_supplied"])
        self.assertTrue(all(item["seq"] != 1 for item in result["evidence"]))

    def test_nonliteral_answer_is_flagged_for_semantic_review(self):
        data = fixture()
        data[0]["probes"][0]["expected_answer"] = "a green roof"
        errors, counts = ev.check_corpus(data)
        self.assertFalse(errors)
        self.assertEqual(counts["answer_not_literal_in_sources_needs_review"], 1)

    def test_reference_requires_same_turn_and_bounds(self):
        lookup = {"m2": (2, "user")}
        ref = {"thread":"a", "seq":2,"role":"user","start":1,"end":5}
        self.assertFalse(ev.evidence_covers({"message_id":"m2","start":0,"end":4}, [ref], lookup, "a"))
        self.assertFalse(ev.evidence_covers({"message_id":"m2","start":1,"end":4}, [ref], lookup, "b"))
        self.assertTrue(ev.evidence_covers({"message_id":"m2","start":1,"end":4}, [ref], lookup, "a"))

    def test_unreviewed_spans_are_observed_but_not_scored(self):
        t = fixture()
        t[0]["probes"][0]["surface_expected"] = None
        record = ev.evaluate(t, Budget())[0]
        self.assertEqual(record["span_status"], "unscored_unreviewed")
        self.assertTrue(record["observed_acceptable_set_supplied"])
        self.assertEqual(len(record["visible_recent_window"]), 6)

    def test_alternative_span_sets_require_the_correct_turn_and_complete_span(self):
        data = fixture()
        probe = data[0]["probes"][0]
        probe["source_spans"].append(dict(message_id="m8", quote="weather", start=10, end=17))
        probe["acceptable_span_sets"] = [[0], [1]]
        self.assertFalse(ev.check_corpus(data)[0])
        lookup = {"m2": (2, "user"), "m8": (5, "user")}
        alt = {"thread":"key", "seq":5, "role":"user", "start":10, "end":17}
        self.assertTrue(ev.sources_supplied(probe, [alt], lookup, "key"))
        self.assertFalse(ev.sources_supplied(probe, [{**alt, "seq":2}], lookup, "key"))
        self.assertFalse(ev.sources_supplied(probe, [{**alt, "end":16}], lookup, "key"))
        del probe["acceptable_span_sets"]
        self.assertFalse(ev.sources_supplied(probe, [alt], lookup, "key"))

    def test_absence_and_ambiguity_are_not_graded(self):
        t = fixture()
        t[0]["probes"].append(dict(id="absent", query="Where is the train?", kind="absent",
                                   expected_answer=None, source_spans=[], surface_expected=False, notes=""))
        t[0]["probes"].append(dict(id="amb", query="Which roof?", kind="ambiguous",
                                   expected_answer=None, source_spans=[], surface_expected=None, notes=""))
        results = {r["probe_id"]: r for r in ev.evaluate(t, Budget())}
        self.assertEqual(results["absent"]["span_status"], "unscored_absence")
        self.assertEqual(results["amb"]["span_status"], "unscored_ambiguous")
        self.assertIsNone(results["absent"]["answer_accuracy"])


if __name__ == "__main__":
    unittest.main()
