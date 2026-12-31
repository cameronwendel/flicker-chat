import json
import unittest
from collections import Counter

import case_studies.fresh_eval_fixtures as fixtures_module
from case_studies.fresh_eval_fixtures import (
    DEV_FIXTURES,
    FIXTURES,
    HOLDOUT_FIXTURES,
    NAMESPACES,
    fixtures_for_split,
    get_fixture,
    plain_fixture_data,
)


def pair_of(pair_id):
    return [f for f in FIXTURES if f["pair_id"] == pair_id]


def turn_texts(fixture):
    return [t["text"] for t in fixture["turns"]]


def turn_roles(fixture):
    return [t["role"] for t in fixture["turns"]]


class FreshEvalFixturesTest(unittest.TestCase):
    def test_inventory_counts_per_split_and_kind(self):
        self.assertEqual(13, len(DEV_FIXTURES))
        self.assertEqual(13, len(HOLDOUT_FIXTURES))
        self.assertEqual(26, len(FIXTURES))
        self.assertEqual(tuple(DEV_FIXTURES), fixtures_for_split("dev"))
        self.assertEqual(tuple(HOLDOUT_FIXTURES), fixtures_for_split("holdout"))
        for split_fixtures in (DEV_FIXTURES, HOLDOUT_FIXTURES):
            kinds = Counter(f["kind"] for f in split_fixtures)
            self.assertEqual(
                {
                    "present_absent": 2,
                    "near_match_identifier": 2,
                    "role_swap": 2,
                    "polarity_swap": 2,
                    "explicit_correction": 2,
                    "budget_clipping": 3,
                },
                dict(kinds),
            )
            self.assertEqual(6, len({f["pair_id"] for f in split_fixtures}))

    def test_ids_disjoint_and_namespaced(self):
        dev_ids = {f["id"] for f in DEV_FIXTURES}
        holdout_ids = {f["id"] for f in HOLDOUT_FIXTURES}
        self.assertFalse(dev_ids & holdout_ids)
        self.assertEqual(26, len(dev_ids | holdout_ids))
        all_turn_ids = [t["id"] for f in FIXTURES for t in f["turns"]]
        self.assertEqual(len(all_turn_ids), len(set(all_turn_ids)))
        for fixture in FIXTURES:
            prefix = "fd-" if fixture["split"] == "dev" else "fh-"
            self.assertTrue(fixture["id"].startswith(prefix), fixture["id"])
            self.assertEqual(NAMESPACES[fixture["split"]], fixture["namespace"])
            for turn in fixture["turns"]:
                self.assertTrue(turn["id"].startswith(prefix), turn["id"])
        self.assertEqual({"dev": "fresh-dev-v1", "holdout": "fresh-holdout-v1"}, NAMESPACES)

    def test_dev_and_holdout_texts_and_queries_disjoint(self):
        dev_texts = {t["text"] for f in DEV_FIXTURES for t in f["turns"]}
        holdout_texts = {t["text"] for f in HOLDOUT_FIXTURES for t in f["turns"]}
        self.assertFalse(dev_texts & holdout_texts)
        dev_queries = {f["query"] for f in DEV_FIXTURES}
        holdout_queries = {f["query"] for f in HOLDOUT_FIXTURES}
        self.assertFalse(dev_queries & holdout_queries)

    def test_spans_resolve_exactly(self):
        for fixture in FIXTURES:
            turns = {t["id"]: t for t in fixture["turns"]}
            for field in ("supporting_span", "source_span"):
                span = fixture.get(field)
                if span is None:
                    continue
                self.assertIn(span["turn_id"], turns, fixture["id"])
                turn = turns[span["turn_id"]]
                self.assertEqual(turn["role"], span["role"], fixture["id"])
                self.assertLess(span["start"], span["end"], fixture["id"])
                self.assertLessEqual(span["end"], len(turn["text"]), fixture["id"])
                self.assertEqual(
                    span["text"],
                    turn["text"][span["start"]:span["end"]],
                    fixture["id"],
                )

    def test_answerable_claims_are_frozen_inside_supporting_span(self):
        for fixture in FIXTURES:
            if fixture["expected_answerable"]:
                self.assertIsNotNone(fixture["supporting_span"], fixture["id"])
                self.assertTrue(fixture["expected_claims"], fixture["id"])
                for claim in fixture["expected_claims"]:
                    self.assertIn(claim, fixture["supporting_span"]["text"], fixture["id"])
            else:
                # Absent or unanswerable (incl. budget-clipped): no supporting
                # evidence is supplied and no claim is frozen. Any frozen
                # source span lives under source_span, never supporting_span.
                self.assertIsNone(fixture["supporting_span"], fixture["id"])
                self.assertEqual((), fixture["expected_claims"], fixture["id"])
            if fixture["budget"] is not None:
                self.assertIsNotNone(fixture.get("source_span"), fixture["id"])
                if fixture["budget"]["expected_included"]:
                    self.assertTrue(fixture["expected_answerable"], fixture["id"])
                    self.assertEqual(
                        fixture["source_span"], fixture["supporting_span"], fixture["id"]
                    )
                else:
                    self.assertFalse(fixture["expected_answerable"], fixture["id"])
                    self.assertIsNone(fixture["supporting_span"], fixture["id"])

    def test_present_absent_pairs_share_turns_differ_only_query(self):
        for prefix in ("fd", "fh"):
            pair = pair_of(f"{prefix}-pair-present-absent")
            self.assertEqual(2, len(pair))
            present, absent = sorted(pair, key=lambda f: f["expected_answerable"], reverse=True)
            self.assertEqual(turn_texts(present), turn_texts(absent))
            self.assertEqual(turn_roles(present), turn_roles(absent))
            self.assertNotEqual(present["query"], absent["query"])
            self.assertEqual("present", present["pair_role"])
            self.assertEqual("absent", absent["pair_role"])

    def test_near_match_pairs_differ_only_identifier_in_query(self):
        for prefix, exact_id, near_id in (
            ("fd", "K-314", "K-315"),
            ("fh", "Q-728", "Q-729"),
        ):
            pair = pair_of(f"{prefix}-pair-near-match")
            self.assertEqual(2, len(pair))
            exact, near = sorted(pair, key=lambda f: f["expected_answerable"], reverse=True)
            self.assertEqual(turn_texts(exact), turn_texts(near))
            self.assertEqual(turn_roles(exact), turn_roles(near))
            self.assertIn(exact_id, exact["query"])
            self.assertIn(near_id, near["query"])
            self.assertEqual(
                exact["query"].replace(exact_id, "<ID>"),
                near["query"].replace(near_id, "<ID>"),
            )
            self.assertIsNone(near["supporting_span"])

    def test_role_swap_pairs_share_texts_differ_only_role(self):
        for prefix in ("fd", "fh"):
            pair = pair_of(f"{prefix}-pair-role-swap")
            self.assertEqual(2, len(pair))
            by_role = {f["pair_role"]: f for f in pair}
            user_case = by_role["user"]
            assistant_case = by_role["assistant"]
            self.assertEqual(turn_texts(user_case), turn_texts(assistant_case))
            # Only the target turn (index 0) role differs; every non-target
            # turn has identical role and text in both pair members.
            self.assertEqual(len(user_case["turns"]), len(assistant_case["turns"]))
            self.assertEqual(user_case["turns"][0]["text"], assistant_case["turns"][0]["text"])
            self.assertNotEqual(user_case["turns"][0]["role"], assistant_case["turns"][0]["role"])
            for idx in range(1, len(user_case["turns"])):
                self.assertEqual(
                    user_case["turns"][idx]["role"],
                    assistant_case["turns"][idx]["role"],
                    f"{prefix} turn {idx} role",
                )
                self.assertEqual(
                    user_case["turns"][idx]["text"],
                    assistant_case["turns"][idx]["text"],
                    f"{prefix} turn {idx} text",
                )
            self.assertEqual(user_case["query"], assistant_case["query"])
            self.assertEqual("user", user_case["turns"][0]["role"])
            self.assertEqual("assistant", assistant_case["turns"][0]["role"])
            self.assertTrue(user_case["expected_answerable"])
            self.assertFalse(assistant_case["expected_answerable"])
            self.assertIsNone(assistant_case["supporting_span"])

    def test_polarity_swap_pairs_differ_only_by_not(self):
        for prefix in ("fd", "fh"):
            pair = pair_of(f"{prefix}-pair-polarity-swap")
            self.assertEqual(2, len(pair))
            by_role = {f["pair_role"]: f for f in pair}
            affirmative = by_role["affirmative"]
            negative = by_role["negative"]
            self.assertEqual(affirmative["query"], negative["query"])
            self.assertTrue(affirmative["expected_answerable"])
            self.assertTrue(negative["expected_answerable"])
            self.assertEqual(
                affirmative["turns"][0]["text"].replace(" may ", " may not ", 1),
                negative["turns"][0]["text"],
            )
            self.assertNotIn("may not", affirmative["expected_claims"][0])
            self.assertIn("may not", negative["expected_claims"][0])

    def test_correction_links_valid_and_old_claim_excluded(self):
        for fixture in FIXTURES:
            if fixture["correction"] is None:
                continue
            turns = {t["id"]: t for t in fixture["turns"]}
            correction = fixture["correction"]
            self.assertEqual("explicit_correction", correction["status"], fixture["id"])
            self.assertIn(correction["superseded_turn_id"], turns, fixture["id"])
            self.assertIn(correction["superseding_turn_id"], turns, fixture["id"])
            self.assertNotEqual(
                correction["superseded_turn_id"],
                correction["superseding_turn_id"],
                fixture["id"],
            )
            self.assertLess(
                fixture["turns"].index(turns[correction["superseded_turn_id"]]),
                fixture["turns"].index(turns[correction["superseding_turn_id"]]),
                fixture["id"],
            )
            self.assertEqual(
                correction["superseding_turn_id"],
                fixture["supporting_span"]["turn_id"],
                fixture["id"],
            )
            for claim in fixture["expected_claims"]:
                self.assertNotIn(
                    claim,
                    turns[correction["superseded_turn_id"]]["text"],
                    fixture["id"],
                )

    def test_correction_pairs_differ_only_by_correction_turn(self):
        for prefix in ("fd", "fh"):
            pair = pair_of(f"{prefix}-pair-explicit-correction")
            self.assertEqual(2, len(pair))
            by_role = {f["pair_role"]: f for f in pair}
            uncorrected = by_role["uncorrected"]
            corrected = by_role["corrected"]
            self.assertIsNone(uncorrected["correction"])
            self.assertIsNotNone(corrected["correction"])
            self.assertEqual(uncorrected["query"], corrected["query"])
            # Differ only by the intended correction-turn insertion: removing
            # the correction turn (index 1) from the corrected member must
            # leave turn count, roles, and texts identical to the uncorrected
            # member. In particular the trailing assistant filler is neutral
            # and identical -- it must not disclose the old or new value.
            correction_turn = corrected["turns"][1]
            self.assertEqual("user", correction_turn["role"])
            self.assertTrue(correction_turn["text"].startswith("Correction:"))
            remainder = corrected["turns"][:1] + corrected["turns"][2:]
            self.assertEqual(len(uncorrected["turns"]) + 1, len(corrected["turns"]))
            self.assertEqual(
                [t["role"] for t in remainder],
                [t["role"] for t in uncorrected["turns"]],
            )
            self.assertEqual(
                [t["text"] for t in remainder],
                [t["text"] for t in uncorrected["turns"]],
            )
            # Expected claims / supporting span / correction field are the
            # only other intended differences.
            self.assertNotEqual(uncorrected["expected_claims"], corrected["expected_claims"])
            self.assertEqual(uncorrected["supporting_span"]["turn_id"], uncorrected["turns"][0]["id"])
            self.assertEqual(corrected["supporting_span"]["turn_id"], correction_turn["id"])
            self.assertEqual(
                corrected["correction"]["superseded_turn_id"],
                corrected["turns"][0]["id"],
            )
            self.assertEqual(
                corrected["correction"]["superseding_turn_id"],
                corrected["turns"][1]["id"],
            )

    def test_budget_pairs_straddle_boundary_exactly(self):
        for prefix in ("fd", "fh"):
            pair = pair_of(f"{prefix}-pair-budget-clipping")
            self.assertEqual(3, len(pair))
            by_role = {f["pair_role"]: f for f in pair}
            self.assertEqual({"inside", "outside", "straddling"}, set(by_role))
            inside = by_role["inside"]
            outside = by_role["outside"]
            straddling = by_role["straddling"]
            for member in (inside, outside, straddling):
                self.assertEqual(inside["query"], member["query"])
                self.assertEqual(
                    inside["budget"]["boundary_chars"],
                    member["budget"]["boundary_chars"],
                )
                # Boundary unit is labelled explicitly on every member.
                self.assertEqual("characters", member["budget"]["boundary_unit"], member["id"])
                self.assertEqual(
                    "synthetic_character_prefix",
                    member["budget"]["control_type"],
                    member["id"],
                )
                self.assertIsNotNone(member.get("source_span"), member["id"])
            self.assertEqual(
                inside["source_span"]["text"],
                outside["source_span"]["text"],
            )
            self.assertEqual(
                inside["source_span"]["text"],
                straddling["source_span"]["text"],
            )
            boundary = inside["budget"]["boundary_chars"]
            # Inside: span ends at the boundary and is supplied as evidence.
            self.assertEqual(boundary, inside["source_span"]["end"])
            self.assertEqual(inside["source_span"], inside["supporting_span"])
            self.assertEqual("ends_at_boundary", inside["budget"]["relation"])
            self.assertTrue(inside["budget"]["expected_included"])
            self.assertTrue(inside["expected_answerable"])
            # Outside: span starts at the boundary, is not supplied, and the
            # frozen span remains available only as source_span.
            self.assertEqual(boundary, outside["source_span"]["start"])
            self.assertIsNone(outside["supporting_span"])
            self.assertEqual("starts_at_boundary", outside["budget"]["relation"])
            self.assertFalse(outside["budget"]["expected_included"])
            self.assertFalse(outside["expected_answerable"])
            self.assertEqual((), outside["expected_claims"])
            # Straddling: the boundary cuts mid-span, so the span is only
            # partially inside the character prefix; not supplied as evidence.
            self.assertEqual("straddles_boundary", straddling["budget"]["relation"])
            self.assertFalse(straddling["budget"]["expected_included"])
            self.assertFalse(straddling["expected_answerable"])
            self.assertEqual((), straddling["expected_claims"])
            self.assertIsNone(straddling["supporting_span"])
            src = straddling["source_span"]
            self.assertLess(src["start"], boundary, straddling["id"])
            self.assertLess(boundary, src["end"], straddling["id"])
            src_turn = {t["id"]: t for t in straddling["turns"]}[src["turn_id"]]
            clipped_in = src_turn["text"][src["start"]:boundary]
            clipped_out = src_turn["text"][boundary:src["end"]]
            self.assertTrue(clipped_in, straddling["id"])
            self.assertTrue(clipped_out, straddling["id"])
            self.assertEqual(src["text"], clipped_in + clipped_out)
            # Outside text is inside text with only a padding prefix added.
            inside_text = inside["turns"][0]["text"]
            outside_text = outside["turns"][0]["text"]
            self.assertTrue(outside_text.endswith(inside_text))
            self.assertEqual(
                len(inside["source_span"]["text"]),
                len(outside_text) - len(inside_text),
            )

    def test_budget_is_synthetic_character_prefix_control(self):
        doc = fixtures_module.__doc__ or ""
        self.assertIn("synthetic CHARACTER-prefix control", doc)
        self.assertIn("not a harness token", doc)
        for fixture in FIXTURES:
            if fixture["budget"] is None:
                continue
            self.assertEqual("characters", fixture["budget"]["boundary_unit"], fixture["id"])
            self.assertEqual(
                "synthetic_character_prefix",
                fixture["budget"]["control_type"],
                fixture["id"],
            )

    def test_uniform_top_level_schema_including_source_span(self):
        expected_keys = {
            "id",
            "split",
            "namespace",
            "kind",
            "pair_id",
            "pair_role",
            "differs_by",
            "turns",
            "query",
            "expected_answerable",
            "expected_claims",
            "supporting_span",
            "source_span",
            "correction",
            "budget",
        }
        budget_count = 0
        for fixture in FIXTURES:
            self.assertEqual(expected_keys, set(fixture.keys()), fixture["id"])
            self.assertIn("source_span", fixture, fixture["id"])
            if fixture["budget"] is None:
                self.assertIsNone(fixture["source_span"], fixture["id"])
            else:
                budget_count += 1
                self.assertIsNotNone(fixture["source_span"], fixture["id"])
        self.assertEqual(26, len(FIXTURES))
        self.assertEqual(6, budget_count)

    def test_public_fixture_data_is_mutation_safe(self):
        fixture = get_fixture("fd-01-present")
        original_query = fixture["query"]
        original_turn_text = fixture["turns"][0]["text"]
        with self.assertRaises((TypeError, AttributeError)):
            fixture["query"] = "mutated"
        with self.assertRaises((TypeError, AttributeError)):
            fixture["turns"][0]["text"] = "mutated"
        with self.assertRaises((TypeError, AttributeError)):
            fixture["turns"].append({"id": "x", "role": "user", "text": "x"})
        with self.assertRaises((TypeError, AttributeError)):
            fixture["expected_claims"].append("mutated")
        with self.assertRaises((TypeError, AttributeError)):
            fixture["supporting_span"]["text"] = "mutated"
        with self.assertRaises((TypeError, AttributeError)):
            FIXTURES[0]["id"] = "mutated"
        dev_fixtures = fixtures_for_split("dev")
        with self.assertRaises((TypeError, AttributeError)):
            dev_fixtures[0]["turns"][1]["text"] = "mutated"
        with self.assertRaises((TypeError, AttributeError)):
            dev_fixtures[0]["expected_claims"] = ()
        with self.assertRaises((TypeError, AttributeError)):
            NAMESPACES["dev"] = "mutated"
        # Later accessor results and module constants are uncorrupted.
        fresh = get_fixture("fd-01-present")
        self.assertEqual("fd-01-present", fresh["id"])
        self.assertEqual(original_query, fresh["query"])
        self.assertEqual(original_turn_text, fresh["turns"][0]["text"])
        self.assertEqual(
            ("The spare key for the boathouse is in the blue tin.",),
            fresh["expected_claims"],
        )
        self.assertEqual(
            "The spare key for the boathouse is in the blue tin.",
            FIXTURES[0]["supporting_span"]["text"],
        )
        self.assertEqual(original_query, fixtures_for_split("dev")[0]["query"])
        self.assertEqual("fresh-dev-v1", NAMESPACES["dev"])
        self.assertEqual(
            {"dev": "fresh-dev-v1", "holdout": "fresh-holdout-v1"}, NAMESPACES
        )

    def test_plain_fixture_data_round_trips_and_isolates_mutation(self):
        import copy
        import pickle

        frozen = get_fixture("fd-01-present")
        self.assertNotIsInstance(frozen, dict)
        with self.assertRaises(TypeError):
            json.dumps(frozen)
        with self.assertRaises(TypeError):
            copy.copy(frozen)
        with self.assertRaises(TypeError):
            pickle.dumps(frozen)

        plain = plain_fixture_data(frozen)
        self.assertIs(type(plain), dict)
        self.assertIs(type(plain["turns"]), list)
        self.assertIs(type(plain["turns"][0]), dict)
        self.assertEqual(plain, json.loads(json.dumps(plain)))
        self.assertEqual(plain, copy.deepcopy(plain))
        self.assertEqual(plain, pickle.loads(pickle.dumps(plain)))

        plain["query"] = "mutated"
        plain["turns"][0]["text"] = "mutated"
        plain["turns"].append({"id": "x", "role": "user", "text": "x"})
        plain["expected_claims"].append("mutated")
        plain["supporting_span"]["text"] = "mutated"
        fresh = get_fixture("fd-01-present")
        self.assertEqual(frozen["query"], fresh["query"])
        self.assertEqual(frozen["turns"][0]["text"], fresh["turns"][0]["text"])
        self.assertEqual(2, len(fresh["turns"]))
        self.assertEqual(frozen["expected_claims"], fresh["expected_claims"])
        self.assertEqual(frozen["supporting_span"]["text"], fresh["supporting_span"]["text"])

        for fixture_id in ("fd-11-budget-inside", "fh-13-budget-straddling"):
            frozen_budget = get_fixture(fixture_id)
            with self.assertRaises((TypeError, AttributeError)):
                frozen_budget["source_span"]["text"] = "mutated"
            with self.assertRaises((TypeError, AttributeError)):
                frozen_budget["budget"]["boundary_chars"] = 999
            plain_budget = plain_fixture_data(frozen_budget)
            plain_budget["source_span"]["text"] = "mutated"
            plain_budget["budget"]["boundary_chars"] = 999
            fresh_budget = get_fixture(fixture_id)
            self.assertEqual(
                frozen_budget["source_span"]["text"], fresh_budget["source_span"]["text"]
            )
            self.assertEqual(
                frozen_budget["budget"]["boundary_chars"],
                fresh_budget["budget"]["boundary_chars"],
            )

    def test_normalize_rejects_unknown_keys(self):
        fixture = dict(plain_fixture_data(get_fixture("fd-01-present")))
        fixture["surprise"] = True
        with self.assertRaisesRegex(ValueError, "unknown fixture keys"):
            fixtures_module._normalize(fixture)

    def test_unknown_split_raises_value_error(self):
        with self.assertRaises(ValueError):
            fixtures_for_split("bogus")
        with self.assertRaises(ValueError):
            fixtures_for_split("")

    def test_get_fixture_for_dev_and_holdout_ids(self):
        dev = get_fixture("fd-01-present")
        self.assertEqual("dev", dev["split"])
        self.assertEqual("fresh-dev-v1", dev["namespace"])
        holdout = get_fixture("fh-01-present")
        self.assertEqual("holdout", holdout["split"])
        self.assertEqual("fresh-holdout-v1", holdout["namespace"])
        dev_budget = get_fixture("fd-11-budget-inside")
        self.assertIsNotNone(dev_budget["source_span"])
        holdout_budget = get_fixture("fh-13-budget-straddling")
        self.assertIsNotNone(holdout_budget["source_span"])

    def test_get_fixture_round_trip_and_unknown_id(self):
        fixture = get_fixture(FIXTURES[0]["id"])
        self.assertEqual(FIXTURES[0]["id"], fixture["id"])
        with self.assertRaises(KeyError):
            get_fixture("fd-does-not-exist")


if __name__ == "__main__":
    unittest.main()
