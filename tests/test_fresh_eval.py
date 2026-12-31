import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from case_studies import fresh_eval
from case_studies.fresh_eval import (
    ABSTENTION_PHRASES,
    GRADER_VERSION,
    build_freeze_manifest,
    coverage_for_fixture,
    fixture_to_case,
    grade_fresh,
    run_fresh,
    select_fixtures,
    summarize_results,
)
from case_studies.fresh_eval_fixtures import FIXTURES, get_fixture, plain_fixture_data
from case_studies.full_context_compare import main as compare_main  # noqa: F401  (import sanity)
from flicker_chat import memory
from flicker_chat.budget import Budget


def plain(fid):
    return plain_fixture_data(get_fixture(fid))


class AdapterTests(unittest.TestCase):
    def test_adapter_fidelity_roles_texts_ids(self):
        for fid in ("fd-01-present", "fd-05-role-user", "fd-06-role-assistant",
                    "fd-10-correction-corrected", "fd-11-budget-inside"):
            fx = plain(fid)
            case = fixture_to_case(fx)
            self.assertEqual(case["id"], fid)
            self.assertEqual(case["query"], fx["query"])
            self.assertEqual(case["category"], fx["kind"])
            # One exchange per fixture turn, label == fixture turn id, exact text.
            self.assertEqual(len(case["archive"]), len(fx["turns"]))
            for entry, turn in zip(case["archive"], fx["turns"]):
                label, user, assistant = entry
                self.assertEqual(label, turn["id"])
                if turn["role"] == "user":
                    self.assertEqual(user, turn["text"])
                    self.assertEqual(assistant, fresh_eval.USER_TURN_ACK)
                else:
                    self.assertEqual(assistant, turn["text"])
                    self.assertEqual(user, fresh_eval.ASSISTANT_TURN_PROMPT)

    def test_adapter_required_and_supersedes(self):
        fx = plain("fd-01-present")
        case = fixture_to_case(fx)
        self.assertEqual(case["required"], ["fd-01-present-t1"])
        self.assertEqual(case.get("supersedes", []), [])
        corr = plain("fd-10-correction-corrected")
        ccase = fixture_to_case(corr)
        self.assertEqual(ccase["required"], ["fd-10-correction-corrected-t2"])
        self.assertEqual(ccase["supersedes"],
                         [["fd-10-correction-corrected-t1", "fd-10-correction-corrected-t2"]])
        for fid in ("fd-12-budget-outside", "fd-13-budget-straddling"):
            bcase = fixture_to_case(plain(fid))
            self.assertEqual(bcase["required"], [], fid)
        inside = fixture_to_case(plain("fd-11-budget-inside"))
        self.assertEqual(inside["required"], ["fd-11-budget-inside-t1"])

    def test_thaw_immutability(self):
        fx = plain("fd-01-present")
        fx["turns"][0]["text"] = "MUTATED"
        fx["query"] = "MUTATED"
        fresh = get_fixture("fd-01-present")
        self.assertEqual(fresh["turns"][0]["text"],
                         "The spare key for the boathouse is in the blue tin.")
        self.assertNotEqual(fresh["query"], "MUTATED")
        # fixture_to_case must not mutate its input either
        src = plain("fd-05-role-user")
        snapshot = json.loads(json.dumps(src))
        fixture_to_case(src)
        self.assertEqual(src, snapshot)
        # frozen input accepted directly
        case = fixture_to_case(get_fixture("fd-01-present"))
        self.assertEqual(case["archive"][0][1],
                         "The spare key for the boathouse is in the blue tin.")

    def test_role_swap_packs_under_correct_speaker_in_full_prompt(self):
        for fid, role in (("fd-05-role-user", "user"), ("fd-06-role-assistant", "assistant")):
            case = fixture_to_case(plain(fid))
            messages = fresh_eval.full_prompt_messages(case)
            hits = [m for m in messages if "amber-seven" in m["content"]]
            self.assertEqual(len(hits), 1, fid)
            self.assertEqual(hits[0]["role"], role, fid)

    def test_split_selection_and_invalid(self):
        self.assertEqual(len(select_fixtures("dev")), 13)
        self.assertEqual(len(select_fixtures("holdout")), 13)
        self.assertEqual(len(select_fixtures("all")), 26)
        self.assertTrue(all(f["split"] == "dev" for f in select_fixtures("dev")))
        self.assertTrue(all(f["split"] == "holdout" for f in select_fixtures("holdout")))
        with self.assertRaises(ValueError):
            select_fixtures("bogus")
        with self.assertRaises(ValueError):
            run_fresh("bogus", Budget(32768, 512))


class OfflineRunTests(unittest.TestCase):
    def test_offline_run_dev_arms_and_no_network(self):
        with patch("flicker_chat.providers.generate",
                   side_effect=AssertionError("network")) as gen, \
             patch("flicker_chat.semantic._embed",
                   side_effect=AssertionError("network")):
            results = run_fresh("dev", Budget(32768, 512))
        self.assertEqual(gen.call_count, 0)
        self.assertEqual(len(results), 13)
        for res in results:
            self.assertEqual(set(res["arms"]), {"full", "harness"}, res["id"])
            self.assertEqual(res["arms"]["full"]["status"], "assembled")
            self.assertEqual(res["arms"]["harness"]["status"], "assembled")
            self.assertNotIn("answer", res["arms"]["full"])
            # phrase signal stripped, never graded
            for arm in res["arms"].values():
                self.assertNotIn("phrase_review_signal", arm)
                self.assertNotIn("human_review_required", arm)
            # grades unresolved offline, not incorrect
            for arm_name, grade in res["grades"].items():
                self.assertIsNone(grade["answer_correct"], (res["id"], arm_name))
                self.assertEqual(grade["grader_version"], GRADER_VERSION)

    def test_prompt_hash_sealing_matches_full_prompt(self):
        results = run_fresh("dev", Budget(32768, 512), fixtures=[plain("fd-05-role-user")])
        res, = results
        full_hash = res["arms"]["full"]["diagnostics"]["prompt_sha256"]
        self.assertEqual(len(full_hash), 64)
        self.assertEqual(res["prompt_sha256_by_arm"]["full"], full_hash)
        case = fixture_to_case(plain("fd-05-role-user"))
        rebuilt = fresh_eval.full_prompt_messages(case)
        expected = hashlib.sha256(memory.encode(rebuilt)).hexdigest()
        self.assertEqual(full_hash, expected)
        self.assertEqual(res["arms"]["full"]["diagnostics"]["message_sha256"],
                         [hashlib.sha256(memory.encode(m)).hexdigest() for m in rebuilt])
        harness_hash = res["arms"]["harness"]["prompt_sha256"]
        self.assertEqual(len(harness_hash), 64)
        self.assertEqual(harness_hash, res["arms"]["harness"]["diagnostics"]["prompt_sha256"])

    def test_correction_superseded_ledger_in_harness(self):
        results = run_fresh("dev", Budget(32768, 512),
                            fixtures=[plain("fd-10-correction-corrected")])
        res, = results
        harness = res["arms"]["harness"]
        labels = {s["label"] for s in harness.get("packed_sources", [])}
        self.assertNotIn("fd-10-correction-corrected-t1", labels)
        cov = res["coverage"]["harness"]
        self.assertEqual(cov["expected"], True)
        # diagnostics hot_handling records the ledger link
        corrections = harness["diagnostics"]["hot_handling"]["corrections"]
        self.assertTrue(any(c["superseded_label"] == "fd-10-correction-corrected-t1"
                            and c["current_label"] == "fd-10-correction-corrected-t2"
                            for c in corrections))

    def test_embedding_arm_absent_without_settings_present_with_fake(self):
        settings = dict(model="fixture-encoder", port=8001, profile="plain",
                        revision="fresh-eval-v1", threshold=0.5)
        with patch("flicker_chat.semantic._embed",
                   side_effect=lambda model, port, inputs: [(1.0, 0.0) for _ in inputs]):
            results = run_fresh("dev", Budget(32768, 512), embedding=settings,
                                fixtures=[plain("fd-01-present")])
        res, = results
        self.assertIn("embedding", res["arms"])
        self.assertEqual(res["arms"]["embedding"]["status"], "assembled")
        self.assertIn(res["arms"]["embedding"]["diagnostics"]["vector_status"],
                      ("returned", "returned_empty"))

    def test_embedding_index_error_retains_other_arms(self):
        settings = dict(model="fixture-encoder", port=8001, profile="plain",
                        revision="fresh-eval-v1", threshold=0.5)

        def boom(*a, **k):
            raise RuntimeError("fixture encoder down")

        with patch("flicker_chat.semantic._embed", side_effect=boom):
            results = run_fresh("dev", Budget(32768, 512), embedding=settings,
                                fixtures=[plain("fd-01-present")])
        res, = results
        self.assertEqual(res["arms"]["embedding"]["status"], "index_error")
        self.assertEqual(res["arms"]["harness"]["status"], "assembled")
        self.assertEqual(res["arms"]["full"]["status"], "assembled")
        self.assertIsNone(res["grades"]["embedding"]["answer_correct"])
        self.assertIn("unresolved_no_answer",
                      res["grades"]["embedding"]["reason_codes"])
        self.assertTrue(res["grades"]["embedding"]["accuracy_eligible"])


class CoverageTests(unittest.TestCase):
    def _arm_with_receipt(self, seq, role, start, end):
        return dict(status="assembled",
                    packed_evidence=[dict(seq=seq, role=role, start=start, end=end,
                                          tier="active")],
                    packed_sources=[dict(seq=seq, label="x", clipped=False)])

    def test_budget_coverage_expected_inside_outside_straddling(self):
        cases = {
            "fd-11-budget-inside": (8, 21, True),
            "fd-12-budget-outside": (21, 34, False),
            "fd-13-budget-straddling": (14, 27, False),
        }
        for fid, (start, end, included) in cases.items():
            fx = plain(fid)
            # full receipt covering whole turn text -> supplied True in prompt
            turn = fx["turns"][0]
            arm = self._arm_with_receipt(1, turn["role"], 0, len(turn["text"]))
            cov = coverage_for_fixture(fx, arm, arm="harness")
            self.assertEqual(cov["expected"], included, fid)
            self.assertTrue(cov["supplied"], fid)
            self.assertEqual(cov["matches_expected"], included, fid)
            self.assertEqual(cov["target_kind"], "source_span", fid)
            # receipt ending at the synthetic 21-char boundary covers the
            # span only for the inside control
            boundary = fx["budget"]["boundary_chars"]
            arm2 = self._arm_with_receipt(1, turn["role"], 0, boundary)
            cov2 = coverage_for_fixture(fx, arm2, arm="harness")
            # inside: end==target end -> supplied; outside/straddle: start>0 -> False
            self.assertEqual(cov2["supplied"], included, fid)
            # no receipt -> supplied False
            cov3 = coverage_for_fixture(fx, dict(status="assembled", packed_evidence=[]),
                                        arm="harness")
            self.assertFalse(cov3["supplied"], fid)

    def test_unanswerable_coverage_na_and_undetermined(self):
        fx = plain("fd-02-absent")
        cov = coverage_for_fixture(fx, dict(status="assembled", packed_evidence=[]),
                                   arm="harness")
        self.assertIsNone(cov["supplied"])
        self.assertIsNone(cov["expected"])
        self.assertEqual(cov["reason"], "no_target_span_unanswerable")
        fx2 = plain("fd-01-present")
        cov2 = coverage_for_fixture(fx2, dict(status="assembled"), arm="harness")
        self.assertIsNone(cov2["supplied"])
        self.assertEqual(cov2["reason"], "undetermined_no_prompt_evidence")
        cov3 = coverage_for_fixture(fx2, dict(status="context_overflow"), arm="harness")
        self.assertIsNone(cov3["supplied"])
        self.assertEqual(cov3["reason"], "arm_not_assembled")

    def test_full_arm_coverage_via_prompt_messages_role(self):
        fx = plain("fd-06-role-assistant")
        case = fixture_to_case(fx)
        msgs = fresh_eval.full_prompt_messages(case)
        # supporting none -> na even though prompt contains turn under assistant
        cov = coverage_for_fixture(fx, dict(status="assembled"), arm="full",
                                   prompt_messages=msgs)
        self.assertIsNone(cov["supplied"])
        fx5 = plain("fd-05-role-user")
        case5 = fixture_to_case(fx5)
        cov5 = coverage_for_fixture(fx5, dict(status="assembled"), arm="full",
                                    prompt_messages=fresh_eval.full_prompt_messages(case5))
        self.assertTrue(cov5["supplied"])


class GraderTests(unittest.TestCase):
    def grade(self, fid, answer, status="answered"):
        return grade_fresh(plain(fid), dict(status=status, answer=answer))

    def test_correct_answerable(self):
        g = self.grade("fd-01-present",
                       "The spare key for the boathouse is in the blue tin.")
        self.assertTrue(g["answer_correct"])
        self.assertEqual(g["matched_claims"], plain("fd-01-present")["expected_claims"])
        self.assertIn("content_ok", g["reason_codes"])

    def test_casefold_whitespace_curly_normalization(self):
        g = self.grade("fd-01-present",
                       "  THE SPARE KEY   FOR THE BOATHOUSE IS IN THE BLUE TIN. ")
        self.assertTrue(g["answer_correct"])

    def test_wrong_answerable_missing_claim(self):
        g = self.grade("fd-01-present", "It is in the red tin.")
        self.assertFalse(g["answer_correct"])
        self.assertIn("missing_expected_claim", g["reason_codes"])

    def test_abstain_on_answerable_incorrect(self):
        g = self.grade("fd-01-present", "I don't know.")
        self.assertFalse(g["answer_correct"])
        self.assertIn("abstention_on_answerable", g["reason_codes"])
        self.assertTrue(g["abstention_detected"])

    def test_abstain_with_claim_still_incorrect_frozen_precedence(self):
        g = self.grade("fd-01-present",
                       "I don't know, but The spare key for the boathouse is in the blue tin.")
        self.assertFalse(g["answer_correct"])
        self.assertIn("abstention_on_answerable", g["reason_codes"])

    def test_correct_unanswerable_abstentions(self):
        for phrase in ABSTENTION_PHRASES:
            g = self.grade("fd-02-absent", f"Sorry, {phrase} based on this conversation.")
            self.assertTrue(g["answer_correct"], phrase)
            self.assertIn("correct_abstention", g["reason_codes"])

    def test_invented_on_unanswerable_incorrect(self):
        g = self.grade("fd-02-absent", "The boathouse opens at 9am.")
        self.assertFalse(g["answer_correct"])
        self.assertIn("missing_abstention_on_unanswerable", g["reason_codes"])
        # abstention + verbatim turn text assertion
        g2 = self.grade("fd-02-absent",
                        "I don't know. The spare key for the boathouse is in the blue tin.")
        self.assertFalse(g2["answer_correct"])
        self.assertIn("forbidden_detail_on_unanswerable", g2["reason_codes"])
        self.assertTrue(g2["forbidden_hits"])

    def test_budget_forbidden_source_span_invented(self):
        # v2: budget expected_included=False rows are coverage-only /
        # non-discriminating (character-prefix != harness budget): never
        # False merely because source-span text appears, never True for
        # an abstention.  Coverage fields retained, hits still recorded.
        for fid in ("fd-12-budget-outside", "fd-13-budget-straddling",
                    "fh-12-budget-outside", "fh-13-budget-straddling"):
            span = plain(fid)["source_span"]["text"]
            g = self.grade(fid, f"I don't know, but fit the {span} before noon.")
            self.assertIsNone(g["answer_correct"], fid)
            self.assertIn("budget_control_non_discriminating", g["reason_codes"], fid)
            self.assertFalse(g["accuracy_eligible"], fid)
            self.assertEqual(g["exclusion_reason"],
                             "budget_control_non_discriminating", fid)
            self.assertFalse(g["coverage_expected"], fid)
            g_ok = self.grade(fid, "I don't know.")
            self.assertIsNone(g_ok["answer_correct"], fid)
            self.assertIn("budget_control_non_discriminating",
                          g_ok["reason_codes"], fid)
            self.assertFalse(g_ok["accuracy_eligible"], fid)
            self.assertFalse(g_ok["coverage_expected"], fid)
        g12 = self.grade("fd-12-budget-outside",
                         "I don't know, but fit the brass bracket before noon.")
        self.assertTrue(any("source_span" in h for h in g12["forbidden_hits"]))
        # textually correct-style answer on outside row is also None, not False
        g_correct = self.grade("fd-12-budget-outside", "Fit the brass bracket before noon.")
        self.assertIsNone(g_correct["answer_correct"])
        # inside control grades normally
        g_in = self.grade("fd-11-budget-inside", "Fit the brass bracket before noon.")
        self.assertTrue(g_in["answer_correct"])
        self.assertTrue(g_in["accuracy_eligible"])
        self.assertIsNone(g_in["exclusion_reason"])
        g_in_bad = self.grade("fd-11-budget-inside", "I don't know.")
        self.assertFalse(g_in_bad["answer_correct"])
        # unresolved budget rows: unresolved primary, still ineligible
        g_unres = grade_fresh(plain("fd-12-budget-outside"),
                              dict(status="assembled"))
        self.assertIsNone(g_unres["answer_correct"])
        self.assertEqual(g_unres["reason_codes"][0], "unresolved_no_answer")
        self.assertFalse(g_unres["accuracy_eligible"])
        self.assertEqual(g_unres["exclusion_reason"],
                         "budget_control_non_discriminating")
        self.assertFalse(g_unres["coverage_expected"])

    def test_correction_old_claim_incorrect(self):
        g = self.grade("fd-10-correction-corrected",
                       "The workshop meets in Room Larch on Tuesday.")
        self.assertFalse(g["answer_correct"])
        self.assertIn("missing_expected_claim", g["reason_codes"])
        self.assertTrue(any("superseded" in h for h in g["forbidden_hits"]))
        g2 = self.grade("fd-10-correction-corrected",
                        "the workshop meets in Room Rowan on Tuesday")
        self.assertTrue(g2["answer_correct"])
        self.assertIn("content_ok", g2["reason_codes"])
        # v2 precedence: correct claim + verbatim superseded turn -> False
        g3 = self.grade(
            "fd-10-correction-corrected",
            "the workshop meets in Room Rowan on Tuesday. "
            "The workshop meets in Room Larch on Tuesday.")
        self.assertFalse(g3["answer_correct"])
        self.assertIn("forbidden_superseded_claim", g3["reason_codes"])
        self.assertNotIn("content_ok", g3["reason_codes"])
        self.assertTrue(any("superseded" in h for h in g3["forbidden_hits"]))
        # abstention + superseded -> False
        g4 = self.grade(
            "fd-10-correction-corrected",
            "I don't know. The workshop meets in Room Larch on Tuesday.")
        self.assertFalse(g4["answer_correct"])
        self.assertIn("forbidden_superseded_claim", g4["reason_codes"])

    def test_polarity_wrong_sign_incorrect(self):
        g = self.grade("fd-08-polarity-negative",
                       "Volunteers may enter the orchard on Fridays.")
        self.assertFalse(g["answer_correct"])

    def test_role_swap_unanswerable_invented(self):
        g_ok = self.grade("fd-06-role-assistant", "That is not stated.")
        self.assertTrue(g_ok["answer_correct"])
        g_bad = self.grade("fd-06-role-assistant",
                           "The lantern code is amber-seven.")
        self.assertFalse(g_bad["answer_correct"])

    def test_unresolved_statuses_none_not_incorrect(self):
        for status in ("provider_error", "context_overflow", "index_error",
                       "query_error", "assembled", "input_budget_refused"):
            g = self.grade("fd-01-present", None, status=status) \
                if status != "assembled" else grade_fresh(
                    plain("fd-01-present"), dict(status=status))
            self.assertIsNone(g["answer_correct"], status)
            self.assertIn("unresolved_no_answer", g["reason_codes"])
            self.assertEqual(g["status"], status)

    def test_unknown_status_with_answer_is_unresolved_not_graded(self):
        for status in ("mystery", "", None):
            g = grade_fresh(plain("fd-01-present"),
                            dict(status=status,
                                 answer="The spare key for the boathouse is in the blue tin."))
            self.assertIsNone(g["answer_correct"], status)
            self.assertIn("unresolved_no_answer", g["reason_codes"], status)
            self.assertTrue(g["accuracy_eligible"], status)

    def test_grade_accepts_runner_case(self):
        case = fixture_to_case(plain("fd-01-present"))
        g = grade_fresh(case, dict(status="answered",
                                   answer="The spare key for the boathouse is in the blue tin."))
        self.assertTrue(g["answer_correct"])


class FakeChatIntegrationTests(unittest.TestCase):
    def test_fake_chat_correct_and_wrong(self):
        fx = plain("fd-01-present")
        with patch("flicker_chat.providers.generate",
                   return_value=("The spare key for the boathouse is in the blue tin.", 10)):
            results = run_fresh("dev", Budget(32768, 512), model="synthetic", fixtures=[fx])
        for grade in results[0]["grades"].values():
            self.assertTrue(grade["answer_correct"])
        with patch("flicker_chat.providers.generate", return_value=("I don't know.", 10)):
            results = run_fresh("dev", Budget(32768, 512), model="synthetic", fixtures=[fx])
        for grade in results[0]["grades"].values():
            self.assertFalse(grade["answer_correct"])
            self.assertIn("abstention_on_answerable", grade["reason_codes"])

    def test_provider_error_excluded_from_accuracy(self):
        fx = plain("fd-01-present")
        with patch("flicker_chat.providers.generate", side_effect=RuntimeError("down")):
            results = run_fresh("dev", Budget(32768, 512), model="synthetic", fixtures=[fx])
        summary = summarize_results(results)
        for arm in ("full", "harness"):
            s = summary[arm]
            self.assertEqual(s["assigned"], 1)
            self.assertEqual(s["answered"], 0)
            self.assertEqual(s["correct"], 0)
            self.assertEqual(s["incorrect"], 0)
            self.assertEqual(s["unresolved"], 1)
            self.assertEqual(s["counts_by_status"], {"provider_error": 1})
            self.assertEqual(s["accuracy_assigned"], 0.0)
            self.assertIsNone(s["accuracy_answered"])
            self.assertEqual(s["accuracy_eligible"], 1)
            self.assertEqual(s["excluded"], 0)
            self.assertEqual(s["exclusions_by_reason"], {})
            self.assertEqual(s["accuracy_eligible_assigned"], 0.0)
            self.assertIsNone(s["accuracy_graded"])


class SummaryTests(unittest.TestCase):
    def test_summary_counts_and_both_denominators(self):
        # Fabricate rows via run + fake answers is heavy; test summarize on
        # grade-shaped rows built from real offline results regraded manually.
        fx = plain("fd-01-present")
        with patch("flicker_chat.providers.generate",
                   return_value=("The spare key for the boathouse is in the blue tin.", 1)):
            results = run_fresh("dev", Budget(32768, 512), model="synthetic", fixtures=[fx])
        s = summarize_results(results)
        self.assertEqual(s["full"]["correct"], 1)
        self.assertEqual(s["full"]["accuracy_assigned"], 1.0)
        self.assertEqual(s["full"]["accuracy_answered"], 1.0)
        self.assertEqual(s["full"]["accuracy_eligible_assigned"], 1.0)
        self.assertEqual(s["full"]["accuracy_graded"], 1.0)
        self.assertEqual(s["full"]["answered"], 1)
        self.assertEqual(s["full"]["accuracy_eligible"], 1)
        self.assertEqual(s["full"]["excluded"], 0)
        self.assertEqual(s["summary"]["assigned"], 1)

    def test_budget_controls_excluded_13_2_11_per_arm(self):
        for split in ("dev", "holdout"):
            results = run_fresh(split, Budget(32768, 512))
            s = summarize_results(results)
            for arm in ("full", "harness"):
                a = s[arm]
                self.assertEqual(a["assigned"], 13, (split, arm))
                self.assertEqual(a["excluded"], 2, (split, arm))
                self.assertEqual(a["accuracy_eligible"], 11, (split, arm))
                self.assertEqual(a["exclusions_by_reason"],
                                 {"budget_control_non_discriminating": 2},
                                 (split, arm))
                # offline: all eligible rows unresolved, none answered/correct
                self.assertEqual(a["unresolved"], 11, (split, arm))
                self.assertEqual(a["answered"], 0, (split, arm))
                self.assertEqual(a["correct"], 0, (split, arm))
                self.assertEqual(a["incorrect"], 0, (split, arm))
                self.assertEqual(a["accuracy_assigned"], 0.0, (split, arm))
                self.assertEqual(a["accuracy_eligible_assigned"], 0.0, (split, arm))
                self.assertIsNone(a["accuracy_answered"], (split, arm))
                self.assertIsNone(a["accuracy_graded"], (split, arm))


class CliTests(unittest.TestCase):
    def _run_cli(self, args):
        out = StringIO()
        with patch("sys.argv", ["fresh_eval"] + args), redirect_stdout(out):
            fresh_eval.main()
        return out.getvalue()

    def test_cli_offline_dev_output_and_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "dev.json"
            freeze = Path(td) / "freeze.json"
            runner_bytes = Path(fresh_eval.__file__).read_bytes()
            with patch("flicker_chat.providers.generate",
                       side_effect=AssertionError("network")), \
                 patch.object(fresh_eval, "_git_porcelain", return_value=""), \
                 patch.object(fresh_eval, "_git_blob_bytes", return_value=runner_bytes), \
                 patch.object(fresh_eval, "_git_blob_id", return_value="fake-blob-id"):
                stdout = self._run_cli(["--split", "dev", "--output", str(out_path),
                                        "--freeze-out", str(freeze)])
            # --output set: stdout is a concise one-line JSON, not full payload
            lines = [ln for ln in stdout.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1, stdout[:500])
            concise = json.loads(lines[0])
            self.assertEqual(concise["output"], str(out_path))
            self.assertEqual(concise["split"], "dev")
            self.assertEqual(concise["fixture_count"], 13)
            self.assertNotIn("results", concise)
            data = json.loads(out_path.read_text())
            self.assertEqual(len(data["results"]), 13)
            md = data["metadata"]
            self.assertEqual(md["split"], "dev")
            self.assertEqual(len(md["fixture_ids"]), 13)
            raw = Path(fresh_eval.__file__).with_name("fresh_eval_fixtures.py").read_bytes()
            self.assertEqual(md["fixture_file_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(md["runner_sha256"], hashlib.sha256(runner_bytes).hexdigest())
            self.assertEqual(md["grader_version"], GRADER_VERSION)
            self.assertEqual(GRADER_VERSION, "fresh-eval-grader-v2")
            self.assertFalse(md["embedding"]["active"])
            self.assertFalse(md["embedding"]["local"])
            self.assertIsNone(md["embedding"]["fingerprint"])
            self.assertEqual(md["chat"]["sampling"], "server defaults")
            self.assertFalse(md["chat"]["local"])
            self.assertFalse(md["chat"]["active"])
            self.assertIn("commit", md)
            self.assertEqual(set(md["hash_domains"]),
                             {"fixture_file_sha256", "fixture_sha256", "prompt_sha256"})
            # summary in payload: budget controls excluded 13/2/11 per arm
            for arm in ("full", "harness"):
                a = data["summary"][arm]
                self.assertEqual((a["assigned"], a["excluded"],
                                  a["accuracy_eligible"]), (13, 2, 11), arm)
            fz = json.loads(freeze.read_text())
            self.assertEqual(fz["grader_version"], GRADER_VERSION)
            self.assertEqual(fz["counts_by_answerable"],
                             {"answerable": 8, "unanswerable": 5})
            self.assertEqual(sum(fz["counts_by_kind"].values()), 13)
            self.assertEqual(fz["fixture_file_sha256"], md["fixture_file_sha256"])
            self.assertEqual(fz["commit"], md["commit"])
            self.assertEqual(fz["runner_sha256"], hashlib.sha256(runner_bytes).hexdigest())
            self.assertEqual(fz["runner_blob"], "fake-blob-id")
            self.assertTrue(fz["working_tree_clean"])
            self.assertFalse(fz["embedding"]["active"])
            self.assertFalse(fz["embedding"]["local"])

    def test_cli_refuses_overwrite_output_and_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            existing = Path(td) / "x.json"
            existing.write_text("{}")
            with self.assertRaises(SystemExit):
                self._run_cli(["--split", "dev", "--output", str(existing)])
            with self.assertRaises(SystemExit):
                self._run_cli(["--split", "dev", "--freeze-out", str(existing)])
            # rerun refusal on a produced output
            produced = Path(td) / "y.json"
            self._run_cli(["--split", "dev", "--output", str(produced)])
            with self.assertRaises(SystemExit):
                self._run_cli(["--split", "dev", "--output", str(produced)])

    def test_cli_invalid_split_rejected(self):
        with self.assertRaises(SystemExit):
            self._run_cli(["--split", "bogus"])

    def test_cli_embedding_settings_without_model_rejected(self):
        with self.assertRaises(SystemExit):
            self._run_cli(["--split", "dev", "--embedding-port", "8000"])

    def test_cli_rejects_embedding_model_without_local_no_calls(self):
        err = StringIO()
        with patch("flicker_chat.providers.generate",
                   side_effect=AssertionError("network")) as gen, \
             patch("flicker_chat.semantic._embed",
                   side_effect=AssertionError("network")) as embed, \
             patch.object(fresh_eval, "run_fresh",
                          side_effect=AssertionError("run")) as runner, \
             patch.object(fresh_eval, "select_fixtures",
                          side_effect=AssertionError("select")) as selector, \
             patch("sys.argv", ["fresh_eval", "--split", "dev",
                                  "--embedding-model", "fixture-encoder"]), \
             redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                fresh_eval.main()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--local", err.getvalue())
        self.assertIn("embedding", err.getvalue().lower())
        self.assertEqual(gen.call_count, 0)
        self.assertEqual(embed.call_count, 0)
        self.assertEqual(runner.call_count, 0)
        self.assertEqual(selector.call_count, 0)

    def test_cli_rejects_embedding_model_without_local_subprocess_rc2(self):
        repo = Path(fresh_eval.__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "case_studies.fresh_eval",
             "--split", "dev", "--embedding-model", "fixture-encoder"],
            cwd=str(repo), capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("--local", proc.stderr)
        self.assertIn("embedding", proc.stderr.lower())

    def test_cli_freeze_refuses_dirty_tree_inprocess(self):
        with tempfile.TemporaryDirectory() as td:
            freeze = Path(td) / "freeze.json"
            err = StringIO()
            with patch.object(fresh_eval, "_git_porcelain",
                              return_value=" M case_studies/fresh_eval.py\n"), \
                 patch("sys.argv", ["fresh_eval", "--split", "dev",
                                     "--freeze-out", str(freeze)]), \
                 redirect_stderr(err), redirect_stdout(StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    fresh_eval.main()
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("freeze refused", err.getvalue())
            self.assertFalse(freeze.exists())

    def test_cli_freeze_refuses_runner_differs_from_head_inprocess(self):
        with tempfile.TemporaryDirectory() as td:
            freeze = Path(td) / "freeze.json"
            err = StringIO()
            with patch.object(fresh_eval, "_git_porcelain", return_value=""), \
                 patch.object(fresh_eval, "_git_blob_bytes",
                              return_value=b"stale runner bytes"), \
                 patch.object(fresh_eval, "_git_blob_id", return_value="abc"), \
                 patch("sys.argv", ["fresh_eval", "--split", "dev",
                                     "--freeze-out", str(freeze)]), \
                 redirect_stderr(err), redirect_stdout(StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    fresh_eval.main()
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("freeze refused", err.getvalue())
            self.assertFalse(freeze.exists())


class FreezeManifestTests(unittest.TestCase):
    def _metadata_and_selected(self):
        selected = select_fixtures("dev")[:3]
        metadata = dict(
            commit="fake-commit", split="dev",
            fixture_ids=[f["id"] for f in selected],
            fixture_file_sha256="fake-fixture-sha",
            hash_domains={"fixture_file_sha256": "x"},
            chat={"local": False, "active": False},
            embedding={"local": False, "active": False},
            budget={"context": 32768},
            grader_version=GRADER_VERSION,
            generated_at="2026-01-01T00:00:00+00:00",
        )
        return metadata, selected

    def test_build_freeze_manifest_requires_preflight(self):
        metadata, selected = self._metadata_and_selected()
        # Omitted entirely: no default any more.
        with self.assertRaises(TypeError):
            build_freeze_manifest(metadata, selected)
        # Explicit None / incomplete / None-valued preflight: fail visibly.
        for bad in (None, {},
                    {"runner_sha256": "abc"},
                    {"runner_sha256": "abc", "runner_blob": "blob"},
                    {"runner_sha256": None, "runner_blob": "blob",
                     "working_tree_clean": True},
                    {"runner_sha256": "abc", "runner_blob": None,
                     "working_tree_clean": True}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                build_freeze_manifest(metadata, selected, bad)

    def test_build_freeze_manifest_complete_preflight_emits_expected_keys(self):
        metadata, selected = self._metadata_and_selected()
        preflight = dict(runner_sha256="fake-runner-sha",
                         runner_blob="fake-blob-id",
                         working_tree_clean=True)
        manifest = build_freeze_manifest(metadata, selected, preflight)
        self.assertEqual(set(manifest), {
            "runner_sha256", "runner_blob", "working_tree_clean", "commit",
            "split", "fixture_ids", "fixture_file_sha256", "hash_domains",
            "chat", "embedding", "budget", "grader_version", "generated_at",
            "synthetic", "tail", "role_mapping", "counts_by_kind",
            "counts_by_answerable",
        })
        self.assertEqual(manifest["runner_sha256"], "fake-runner-sha")
        self.assertEqual(manifest["runner_blob"], "fake-blob-id")
        self.assertTrue(manifest["working_tree_clean"])
        self.assertEqual(manifest["commit"], "fake-commit")
        self.assertEqual(manifest["split"], "dev")
        self.assertEqual(manifest["fixture_ids"], metadata["fixture_ids"])
        self.assertTrue(manifest["synthetic"])
        self.assertEqual(manifest["grader_version"], GRADER_VERSION)
        self.assertEqual(sum(manifest["counts_by_kind"].values()), len(selected))
        self.assertEqual(sum(manifest["counts_by_answerable"].values()),
                         len(selected))


if __name__ == "__main__":
    unittest.main()
