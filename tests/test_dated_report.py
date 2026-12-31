"""Synthetic-fixture tests for case_studies.dated_report (no frozen dir)."""

import copy
import hashlib
import io
import json
import tempfile
import unicodedata
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from unittest.mock import patch

import case_studies.dated_report as dated_report_module
from case_studies.dated_report import (
    DatedReportError, _paired, build_report, canonical_sha256, load_report,
    main, prompt_sha256)

ARMS = ("full", "harness", "embedding")


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _canon(obj):
    return hashlib.sha256(
        unicodedata.normalize(
            "NFC", json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        ).encode()
    ).hexdigest()


def _messages(cid, arm):
    return [
        {"role": "system", "content": f"system prompt for {cid}:{arm}"},
        {"role": "user", "content": f"question for {cid}:{arm}"},
    ]


def _prompt_sha(messages):
    # Independent replication of the frozen producer domain:
    # sha256(memory.encode(messages)) with messages normalised via
    # memory.message(role, content) = {"role": ..., "content": ...}.
    normalized = [{"role": m["role"], "content": m["content"]}
                  for m in messages]
    encoded = json.dumps(normalized, ensure_ascii=False,
                         separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _case(cid, category, thread, correct_text="alpha beta"):
    sources = [
        {"seq": 1, "role": "user", "start": 0, "end": len(correct_text),
         "text": correct_text, "text_sha256": _sha(correct_text), "label": "fact",
         "status": "required"},
        {"seq": 2, "role": "assistant", "start": 0, "end": 5, "text": "noted",
         "text_sha256": _sha("noted"), "label": "ack", "status": "context_only"},
    ]
    arms = {}
    for arm in ARMS:
        arms[arm] = {
            "citations_requested": arm != "full",
            "prompt_sha256": _prompt_sha(_messages(cid, arm)),
            "supplied_turns": [1, 2],
            "packed_evidence": [
                {"seq": 1, "role": "user", "start": 0, "end": len(correct_text),
                 "source_hash": _sha(correct_text), "clipped": False}
            ] if arm != "full" else [],
        }
    return {
        "id": cid, "category": category, "answerability": "answerable",
        "split": "holdout", "thread": thread, "question": "q?",
        "required_answer": correct_text, "required_sources": ["Turn 1 user"],
        "sources": sources, "arms": arms, "forbidden_claims": [],
        "correction_links": [], "unavailable_claim": None, "source_timestamps": [],
    }


def _grade(correct, key_defect=False):
    return {
        "correct": correct, "unresolved": False,
        "dimensions": {"accuracy": "pass" if correct else "fail"},
        "flags": {"key_defect": "synthetic defect" if key_defect else None},
    }


def synthetic_inputs():
    """3 cases; c3/embedding is a provider failure (no locked grade)."""
    cases = [
        _case("alpha:1", "answerable", "alpha"),
        _case("alpha:2", "answerable", "alpha"),
        _case("beta:1", "unanswerable", "beta"),
    ]
    manifest = {
        "budget": {}, "cases": cases, "chat": {}, "commit": "x",
        "comparison_sha256": _sha("cmp"), "corpus": "c.py", "corpus_scope": "s",
        "corpus_sha256": _sha("corpus"), "embedding": {}, "normalization": "n",
        "scoring": {},
        "excluded": [{"id": "old:1", "split": "calibration",
                      "reason": "outside_selected_split"}],
    }
    # bid -> (case, arm) ; correctness by construction:
    # alpha:1 full T harness T emb F ; alpha:2 full F harness T emb T ; beta:1 full T harness F emb --
    plan = {
        "alpha:1/Response-1": ("alpha:1", "full", True),
        "alpha:1/Response-2": ("alpha:1", "harness", True),
        "alpha:1/Response-3": ("alpha:1", "embedding", False),
        "alpha:2/Response-1": ("alpha:2", "full", False),
        "alpha:2/Response-2": ("alpha:2", "harness", True),
        "alpha:2/Response-3": ("alpha:2", "embedding", True),
        "beta:1/Response-1": ("beta:1", "full", True),
        "beta:1/Response-2": ("beta:1", "harness", False),
        "beta:1/Response-3": ("beta:1", "embedding", None),  # provider_failure
    }
    assignments = {bid: {"case": c, "arm": a} for bid, (c, a, _) in plan.items()}
    arm_map = {"assignments": assignments, "seed": 1}
    responses = []
    locked = []
    provider = {"full": 100, "harness": 90, "embedding": 80}
    estimated = {"full": 500, "harness": 450, "embedding": 460}
    latency = {"full": 1.0, "harness": 2.0, "embedding": 3.0}
    for bid, (cid, arm, correct) in plan.items():
        status = "provider_failure" if correct is None else "answered"
        responses.append({
            "id": bid, "status": status, "answer": "a",
            "provider_input_tokens": provider[arm] + int(cid[-1]),
            "estimated_input_tokens": estimated[arm] + int(cid[-1]),
            "generation_seconds": latency[arm],
        })
        if correct is not None:
            defect = bid == "alpha:1/Response-1"
            locked.append({"id": bid, **_grade(correct, defect)})
    sensitivity = [
        {"id": "alpha:1/Response-1",
         **_grade(True, True)}  # same correct, dimensions differ below
    ]
    sensitivity[0]["dimensions"] = {"accuracy": "pass", "citation_support": "fail"}
    requests = [
        {"id": bid, "messages": _messages(cid, arm),
         "expected_sha256": _prompt_sha(_messages(cid, arm))}
        for bid, (cid, arm, _) in plan.items()
    ]
    operational = [
        {"case": cid, "arm": arm,
         "status": next(r["status"] for r in responses if r["id"] == bid)}
        for bid, (cid, arm, _) in plan.items()
    ]
    return {
        "manifest": manifest, "arm_map": arm_map, "responses": responses,
        "locked": locked, "sensitivity": sensitivity, "requests": requests,
        "operational": operational,
    }


def expected_primary():
    def counts(correct, incorrect=0, provider_failure=0):
        return {"correct": correct, "incorrect": incorrect,
                "harness_budget_refusal": 0, "context_overflow": 0,
                "provider_failure": provider_failure, "harness_error": 0,
                "missing_or_not_run": 0}
    return {
        "all_case_n": 3,
        "all_case": {"full": counts(2, 1), "harness": counts(2, 1),
                     "embedding": counts(1, 1, provider_failure=1)},
        "paired": [
            {"left": "full", "right": "harness", "n": 3, "left_correct": 2,
             "right_correct": 2, "both_correct": 1, "left_only": 1,
             "right_only": 1, "neither_correct": 0, "exact_mcnemar_p": 1.0,
             "excluded_from_pair": 0},
            {"left": "full", "right": "embedding", "n": 2, "left_correct": 1,
             "right_correct": 1, "both_correct": 0, "left_only": 1,
             "right_only": 1, "neither_correct": 0, "exact_mcnemar_p": 1.0,
             "excluded_from_pair": 1},
            {"left": "harness", "right": "embedding", "n": 2, "left_correct": 2,
             "right_correct": 1, "both_correct": 1, "left_only": 1,
             "right_only": 0, "neither_correct": 0, "exact_mcnemar_p": 1.0,
             "excluded_from_pair": 1},
        ],
    }


class DatedReportTests(unittest.TestCase):
    def setUp(self):
        self.inputs = synthetic_inputs()

    def build(self, **overrides):
        kwargs = copy.deepcopy(self.inputs)
        kwargs.update(overrides)
        return build_report(**kwargs)

    def test_derives_counts_paired_buckets_and_agreement(self):
        report = self.build()
        self.assertEqual(expected_primary(), report["primary"])
        self.assertEqual(
            {"full": 1, "harness": 2, "embedding": 1},
            {a: report["by_category"]["answerable"]["all_case"][a]["correct"]
             for a in ARMS})
        self.assertEqual(3, report["validation"]["cases"]["total"])
        self.assertEqual(8, report["validation"]["locked_coverage"]["locked"])
        self.assertEqual(9, report["validation"]["locked_coverage"]["arm_map_assignments"])
        self.assertEqual(1, report["validation"]["excluded"]["total"])
        self.assertEqual(1,
                         report["validation"]["excluded"]["by_split"]["calibration"])
        agree = report["agreement"]
        self.assertEqual(2, agree["fully_graded_cases"])
        self.assertEqual(0, agree["all_correct"])
        self.assertEqual(0, agree["all_miss"])
        self.assertEqual(2, agree["disagreements"])

    def _write_synthetic_dir(self, root, inputs):
        def write(name, obj):
            (root / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
        write("frozen-manifest.json", inputs["manifest"])
        write("sealed-arm-map.json", inputs["arm_map"])
        write("locked-blind-grades.json", inputs["locked"])
        write("sensitivity-grades.json", inputs["sensitivity"])
        write("sealed-requests.json", inputs["requests"])
        write("operational-outcomes.json", inputs["operational"])
        with (root / "sealed-responses.jsonl").open("w", encoding="utf-8") as fh:
            for row in inputs["responses"]:
                fh.write(json.dumps(row) + "\n")

    def test_prompt_hash_serialization_vector_hardcoded(self):
        # Hard-coded vector for the producer domain:
        # sha256(json.dumps([{"role":"system","content":"s"},
        #   {"role":"user","content":"café"}], ensure_ascii=False,
        #   separators=(",", ":")).encode())
        messages = [{"role": "system", "content": "s"},
                    {"role": "user", "content": "café"}]
        expected = ("78ea3347e4bcab2a5278f32f10a73c728b72752281518b37"
                    "ea57b3bec5c00cec")
        self.assertEqual(expected, prompt_sha256(messages))
        self.assertEqual(expected, _prompt_sha(messages))
        # Loaded sealed-requests dicts iterate content-before-role
        # (canonical sorted-key file); normalisation must make key
        # order in the source dicts irrelevant.
        loaded_style = [{"content": "s", "role": "system"},
                        {"content": "café", "role": "user"}]
        self.assertEqual(expected, prompt_sha256(loaded_style))
        # Distinct from the canonical-JSON domain (sorted keys + NFC).
        self.assertNotEqual(expected, canonical_sha256(messages))

    def test_sealed_prompt_hash_valid_control_and_mutations(self):
        # Valid control: fixtures carry real hashes of their messages.
        report = self.build()
        self.assertEqual(3, report["validation"]["cases"]["total"])
        bid = "alpha:1/Response-1"
        # Mutating a message while leaving expected_sha256 unchanged
        # must be rejected. (Parent logic only compared
        # expected_sha256 == manifest prompt_sha256 -- both unchanged
        # here -- so this mutation passed before the fix.)
        bad = copy.deepcopy(self.inputs)
        req = next(r for r in bad["requests"] if r["id"] == bid)
        req["messages"][0]["content"] = "tampered system prompt"
        with self.assertRaisesRegex(DatedReportError, r"alpha:1/Response-1"):
            build_report(**bad)
        # Declared hash updated to the mutated messages, but the
        # manifest still disagrees: also rejected, naming the response.
        bad2 = copy.deepcopy(self.inputs)
        req2 = next(r for r in bad2["requests"] if r["id"] == bid)
        req2["messages"][0]["content"] = "tampered system prompt"
        req2["expected_sha256"] = _prompt_sha(req2["messages"])
        with self.assertRaisesRegex(
                DatedReportError,
                r"request 'alpha:1/Response-1' case alpha:1 arm full: "
                r"sealed prompt hash mismatch"):
            build_report(**bad2)
        # Tampering only the declared hash is likewise rejected.
        bad3 = copy.deepcopy(self.inputs)
        req3 = next(r for r in bad3["requests"] if r["id"] == bid)
        req3["expected_sha256"] = "0" * 64
        with self.assertRaisesRegex(DatedReportError, r"alpha:1/Response-1"):
            build_report(**bad3)

    def test_sealed_prompt_mutation_rejected_through_load_report(self):
        bid = "alpha:1/Response-1"
        bad = copy.deepcopy(self.inputs)
        req = next(r for r in bad["requests"] if r["id"] == bid)
        req["messages"][0]["content"] = "tampered system prompt"
        mutated_sha = _prompt_sha(req["messages"])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_synthetic_dir(root, bad)
            with self.assertRaises(DatedReportError) as ctx:
                load_report(root)
        message = str(ctx.exception)
        self.assertIn(bid, message)
        self.assertIn("case alpha:1 arm full", message)
        self.assertIn("sealed prompt hash mismatch", message)
        self.assertIn(f"computed={mutated_sha[:12]}", message)
        self.assertIn(f"declared={req['expected_sha256'][:12]}", message)
        self.assertIn(f"manifest={req['expected_sha256'][:12]}", message)
        # The specific prompt-hash failure must not be hidden behind
        # the generic artifact-shape backstop in load_report.
        self.assertNotIn("artifact shape invalid", message)

    def test_sealed_prompt_lone_surrogate_rejected_by_build_report(self):
        # On 462ff2e this escaped as a raw UnicodeEncodeError (no
        # response ID). Now: contextual DatedReportError, fail-closed.
        bid = "alpha:1/Response-1"
        bad = copy.deepcopy(self.inputs)
        req = next(r for r in bad["requests"] if r["id"] == bid)
        req["messages"][0]["content"] = "bad \ud800 surrogate"
        declared = req["expected_sha256"]
        with self.assertRaises(DatedReportError) as ctx:
            build_report(**bad)
        message = str(ctx.exception)
        self.assertIn(bid, message)
        self.assertIn("case alpha:1 arm full", message)
        self.assertIn("sealed prompt hash mismatch", message)
        self.assertIn("not UTF-8 encodable", message)
        self.assertIn("surrogates not allowed", message)
        self.assertIn("computed=unavailable", message)
        self.assertNotIn("computed=None", message)
        self.assertIn(f"declared={declared[:12]}", message)
        self.assertIn(f"manifest={declared[:12]}", message)
        self.assertNotIn("UnicodeEncodeError", type(ctx.exception).__name__)

    def test_sealed_prompt_lone_surrogate_rejected_through_load_report(self):
        bid = "alpha:1/Response-1"
        bad = copy.deepcopy(self.inputs)
        req = next(r for r in bad["requests"] if r["id"] == bid)
        req["messages"][0]["content"] = "bad \ud800 surrogate"
        declared = req["expected_sha256"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_synthetic_dir(root, bad)
            # Fixture writer uses ensure_ascii=True by default, so the
            # lone surrogate round-trips as a JSON \ud800 escape and
            # json.load yields the lone-surrogate str.
            raw = (root / "sealed-requests.json").read_text(encoding="utf-8")
            self.assertIn("\\ud800", raw)
            loaded = json.loads(raw)
            loaded_req = next(r for r in loaded if r["id"] == bid)
            self.assertEqual("bad \ud800 surrogate",
                             loaded_req["messages"][0]["content"])
            with self.assertRaises(DatedReportError) as ctx:
                load_report(root)
        message = str(ctx.exception)
        self.assertIn(bid, message)
        self.assertIn("case alpha:1 arm full", message)
        self.assertIn("sealed prompt hash mismatch", message)
        self.assertIn("not UTF-8 encodable", message)
        self.assertIn("computed=unavailable", message)
        self.assertIn(f"declared={declared[:12]}", message)
        self.assertIn(f"manifest={declared[:12]}", message)
        self.assertNotIn("artifact shape invalid", message)

    def test_sealed_prompt_lone_surrogate_rejected_through_cli(self):
        bid = "alpha:1/Response-1"
        bad = copy.deepcopy(self.inputs)
        req = next(r for r in bad["requests"] if r["id"] == bid)
        req["messages"][0]["content"] = "bad \ud800 surrogate"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_synthetic_dir(root, bad)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = main([str(root)])
        self.assertEqual(1, rc)
        self.assertEqual("", out.getvalue())
        stderr_text = err.getvalue()
        self.assertTrue(
            stderr_text.startswith("dated_report: INCONSISTENT:"),
            stderr_text)
        self.assertIn(bid, stderr_text)
        self.assertIn("case alpha:1 arm full", stderr_text)
        self.assertIn("computed=unavailable", stderr_text)
        self.assertNotIn("Traceback", stderr_text)
        self.assertNotIn("UnicodeEncodeError", stderr_text)

    def test_prompt_message_shape_error_reports_computed_unavailable(self):
        bid = "alpha:1/Response-1"
        bad = copy.deepcopy(self.inputs)
        req = next(r for r in bad["requests"] if r["id"] == bid)
        req["messages"][0]["extra"] = "nope"
        with self.assertRaises(DatedReportError) as ctx:
            build_report(**bad)
        message = str(ctx.exception)
        self.assertIn(bid, message)
        self.assertIn("{role: non-empty str, content: str}", message)
        self.assertIn("computed=unavailable", message)
        self.assertNotIn("computed=None", message)

    def test_build_report_requires_sealed_requests(self):
        # requests=None was a fail-open bypass on 462ff2e.
        with self.assertRaisesRegex(
                DatedReportError,
                r"sealed requests are required to validate prompt content"):
            self.build(requests=None)

    def test_load_report_requires_sealed_requests_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_synthetic_dir(root, copy.deepcopy(self.inputs))
            (root / "sealed-requests.json").unlink()
            with self.assertRaises(DatedReportError) as ctx:
                load_report(root)
            message = str(ctx.exception)
            self.assertIn("missing frozen artifact", message)
            self.assertIn("sealed-requests.json", message)
            self.assertNotIn("artifact shape invalid", message)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = main([str(root)])
            self.assertEqual(1, rc)
            self.assertEqual("", out.getvalue())
            self.assertTrue(
                err.getvalue().startswith("dated_report: INCONSISTENT:"),
                err.getvalue())
            self.assertIn("sealed-requests.json", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())

    def test_provider_and_estimated_tokens_and_latency_are_distinct(self):
        tokens = self.build()["tokens"]
        # provider: full 101+102+101, harness 91+92+91, embedding 83+83(provider) -> wait emb beta missing? all responses carry tokens incl failure row in fixture
        self.assertEqual(304, tokens["full"]["provider_reported_input_tokens"]["sum"])
        self.assertEqual(1504, tokens["full"]["estimated_input_tokens"]["sum"])
        self.assertEqual("provider-reported",
                         tokens["full"]["provider_reported_input_tokens"]["domain"])
        self.assertEqual("estimated",
                         tokens["full"]["estimated_input_tokens"]["domain"])
        latency = self.build()["latency_seconds"]
        self.assertEqual(1.0, latency["full"]["median"])
        self.assertEqual(2.0, latency["harness"]["median"])
        self.assertEqual(3, latency["embedding"]["n"])

    def test_sensitivity_derived_zero_correct_change(self):
        sens = self.build()["sensitivity"]
        affected = sens["combined_affected"]["full"]
        self.assertEqual(1, affected["regraded"])
        self.assertEqual(1, affected["before_correct"])
        self.assertEqual(1, affected["after_correct"])
        self.assertEqual(0, affected["correct_label_changes"])
        self.assertEqual(1, affected["dimension_changes"])
        self.assertEqual(
            expected_primary()["all_case"]["full"],
            sens["combined"]["all_case"]["full"])

    def test_hash_domains_labelled_not_assumed_raw(self):
        inputs = self.build()
        # raw differs from canonical for a pretty-printed manifest object
        file_hashes = {
            "frozen-manifest.json": {
                "raw_sha256": _sha("pretty bytes not canonical"),
                "canonical_sha256": _canon(self.inputs["manifest"])},
            "sealed-arm-map.json": {
                "raw_sha256": _sha("arm bytes"), "canonical_sha256": _canon(self.inputs["arm_map"])},
            "locked-blind-grades.json": {
                "raw_sha256": _sha("locked bytes"), "canonical_sha256": _canon(self.inputs["locked"])},
            "sensitivity-grades.json": {
                "raw_sha256": _sha("sens bytes"), "canonical_sha256": _canon(self.inputs["sensitivity"])},
        }
        unsealed = {"hashes": {
            "manifest": _canon(self.inputs["manifest"]),
            "arm_map": _canon(self.inputs["arm_map"]),
            "primary": _sha("locked bytes"),
            "sensitivity": _sha("sens bytes"),
        }}
        report = self.build(unsealed=unsealed, file_hashes=file_hashes)
        domains = report["hashes"]
        self.assertEqual("canonical-JSON", domains["manifest"]["domain"])
        self.assertEqual("canonical-JSON", domains["arm_map"]["domain"])
        self.assertEqual("raw-file", domains["primary"]["domain"])
        self.assertEqual("raw-file", domains["sensitivity"]["domain"])

    def test_rejects_duplicate_case_and_bad_coordinates(self):
        bad = copy.deepcopy(self.inputs)
        bad["manifest"]["cases"].append(copy.deepcopy(bad["manifest"]["cases"][0]))
        with self.assertRaises(DatedReportError):
            build_report(**bad)
        bad = copy.deepcopy(self.inputs)
        bad["manifest"]["cases"][0]["sources"][0]["end"] = 9999
        with self.assertRaises(DatedReportError):
            build_report(**bad)
        bad = copy.deepcopy(self.inputs)
        bad["manifest"]["cases"][0]["arms"]["full"]["packed_evidence"] = [
            {"seq": 1, "role": "user", "start": 0, "end": 2,
             "source_hash": "0" * 64, "clipped": False}]
        with self.assertRaises(DatedReportError):
            build_report(**bad)

    def test_rejects_incomplete_arm_map_and_locked_gap(self):
        bad = copy.deepcopy(self.inputs)
        del bad["arm_map"]["assignments"]["beta:1/Response-3"]
        with self.assertRaises(DatedReportError):
            build_report(**bad)
        bad = copy.deepcopy(self.inputs)
        bad["locked"] = [g for g in bad["locked"] if g["id"] != "alpha:1/Response-1"]
        with self.assertRaises(DatedReportError):
            build_report(**bad)

    def test_rejects_excluded_overlap_and_noncalibration(self):
        bad = copy.deepcopy(self.inputs)
        bad["manifest"]["excluded"][0]["id"] = "alpha:1"
        with self.assertRaises(DatedReportError):
            build_report(**bad)
        bad = copy.deepcopy(self.inputs)
        bad["manifest"]["excluded"][0]["split"] = "holdout"
        with self.assertRaises(DatedReportError):
            build_report(**bad)

    def test_rejects_unsealed_primary_mismatch(self):
        unsealed = {"primary": copy.deepcopy(expected_primary()),
                    "hashes": {}}
        unsealed["primary"]["all_case"]["full"]["correct"] = 99
        with self.assertRaises(DatedReportError):
            self.build(unsealed=unsealed)

    def _two_thread_flip_inputs(self):
        """Variant: alpha sens flip True->False; beta sens present, no flip."""
        inputs = copy.deepcopy(self.inputs)
        for grade in inputs["locked"]:
            if grade["id"] == "beta:1/Response-1":
                grade["flags"]["key_defect"] = "synthetic defect"
        inputs["sensitivity"][0]["correct"] = False
        inputs["sensitivity"][0]["dimensions"] = {"accuracy": "fail"}
        inputs["sensitivity"].append(
            {"id": "beta:1/Response-1", **_grade(True, True)})
        return inputs

    def test_per_thread_sensitivity_applies_only_that_thread_group(self):
        report = build_report(**self._two_thread_flip_inputs())
        sens = report["sensitivity"]
        # Primary unchanged: full correct on alpha:1 and beta:1.
        self.assertEqual(2, report["primary"]["all_case"]["full"]["correct"])
        # Combined reflects the alpha flip.
        self.assertEqual(1, sens["combined"]["all_case"]["full"]["correct"])
        self.assertEqual(2, sens["combined"]["all_case"]["full"]["incorrect"])
        # Alpha thread summary applies the alpha group: flip reflected.
        self.assertEqual(
            1, sens["by_thread"]["alpha"]["summary"]["all_case"]["full"]["correct"])
        # Beta thread summary applies only the beta group (no flip):
        # unaffected by the alpha regrade, so it still matches primary.
        self.assertEqual(
            report["primary"]["all_case"],
            sens["by_thread"]["beta"]["summary"]["all_case"])
        self.assertEqual(
            report["primary"]["paired"],
            sens["by_thread"]["beta"]["summary"]["paired"])
        alpha_aff = sens["by_thread"]["alpha"]["affected"]["full"]
        self.assertEqual(1, alpha_aff["correct_label_changes"])
        self.assertEqual(0, alpha_aff["after_correct"])
        beta_aff = sens["by_thread"]["beta"]["affected"]["full"]
        self.assertEqual(1, beta_aff["regraded"])
        self.assertEqual(0, beta_aff["correct_label_changes"])
        self.assertEqual(1, beta_aff["after_correct"])
        self.assertEqual(
            1, sens["combined_affected"]["full"]["correct_label_changes"])

    def _historical_affected(self, affected):
        return {
            arm: {
                "regraded": vals["regraded"],
                "before_correct": vals["before_correct"],
                "after_correct": vals["after_correct"],
                "label_changes": vals["dimension_changes"],
            }
            for arm, vals in affected.items()
        }

    def test_unsealed_per_thread_sensitivity_cross_check(self):
        inputs = self._two_thread_flip_inputs()
        clean = build_report(**copy.deepcopy(inputs))
        by_thread = clean["sensitivity"]["by_thread"]

        def unsealed_with(beta_summary=None, alpha_affected=None,
                          beta_affected=None):
            return {
                "sensitivity": {
                    "combined": copy.deepcopy(
                        clean["sensitivity"]["combined"]),
                    "alpha": copy.deepcopy(
                        by_thread["alpha"]["summary"]),
                    "beta": (copy.deepcopy(beta_summary) if beta_summary
                             is not None else copy.deepcopy(
                                 by_thread["beta"]["summary"])),
                },
                "sensitivity_affected": {
                    "alpha": (copy.deepcopy(alpha_affected)
                              if alpha_affected is not None else
                              self._historical_affected(
                                  by_thread["alpha"]["affected"])),
                    "beta": (copy.deepcopy(beta_affected)
                             if beta_affected is not None else
                             self._historical_affected(
                                 by_thread["beta"]["affected"])),
                },
            }

        # Control: a faithful per-thread unsealed blob passes.
        ok = build_report(**{**copy.deepcopy(inputs),
                             "unsealed": unsealed_with()})
        self.assertEqual(clean["primary"], ok["primary"])

        # Tampered beta summary must fail visibly.
        bad_beta = copy.deepcopy(by_thread["beta"]["summary"])
        bad_beta["all_case"]["full"]["correct"] = 99
        with self.assertRaises(DatedReportError):
            build_report(**{**copy.deepcopy(inputs),
                            "unsealed": unsealed_with(beta_summary=bad_beta)})

        # Compensating per-thread affected tamper: summed totals still
        # match combined, but each thread breakdown is wrong.
        alpha_aff = self._historical_affected(by_thread["alpha"]["affected"])
        beta_aff = self._historical_affected(by_thread["beta"]["affected"])
        alpha_aff["full"]["before_correct"] -= 1
        beta_aff["full"]["before_correct"] += 1
        with self.assertRaises(DatedReportError):
            build_report(**{**copy.deepcopy(inputs),
                            "unsealed": unsealed_with(
                                alpha_affected=alpha_aff,
                                beta_affected=beta_aff)})

    def test_rejects_malformed_sensitivity_grades(self):
        def mutations():
            return {
                "correct_int": lambda s: s[0].update(correct=1),
                "correct_string": lambda s: s[0].update(correct="true"),
                "correct_missing": lambda s: s[0].pop("correct"),
                "correct_none": lambda s: s[0].update(correct=None),
                "unresolved": lambda s: s[0].update(unresolved=True),
                "dimensions_string": lambda s: s[0].update(dimensions="pass"),
                "dimensions_missing": lambda s: s[0].pop("dimensions"),
                "dimensions_none": lambda s: s[0].update(dimensions=None),
                "dimensions_list": lambda s: s[0].update(dimensions=["pass"]),
                "flags_string": lambda s: s[0].update(flags="key_defect"),
            }
        for name, mutate in mutations().items():
            with self.subTest(case=name):
                bad = copy.deepcopy(self.inputs)
                mutate(bad["sensitivity"])
                with self.assertRaises(DatedReportError):
                    build_report(**bad)
        with self.subTest(case="row_not_a_dict"):
            bad = copy.deepcopy(self.inputs)
            bad["sensitivity"] = ["not-a-grade"]
            with self.assertRaises(DatedReportError):
                build_report(**bad)
        with self.subTest(case="sensitivity_not_a_list"):
            bad = copy.deepcopy(self.inputs)
            bad["sensitivity"] = {"id": "alpha:1/Response-1"}
            with self.assertRaises(DatedReportError):
                build_report(**bad)

    def test_sensitivity_ids_must_equal_key_defects_unconditionally(self):
        # No locked key defects at all, but a sensitivity grade is present:
        # must fail even though the old conditional check was skipped.
        bad = copy.deepcopy(self.inputs)
        for grade in bad["locked"]:
            grade["flags"]["key_defect"] = None
        with self.assertRaises(DatedReportError):
            build_report(**bad)
        # Sensitivity present but empty while a defect exists: also fails.
        bad = copy.deepcopy(self.inputs)
        bad["sensitivity"] = []
        with self.assertRaises(DatedReportError):
            build_report(**bad)

    def test_mcnemar_d0_with_n_positive_is_one_and_n0_is_none(self):
        inputs = copy.deepcopy(self.inputs)
        for grade in inputs["locked"]:
            grade["correct"] = True
        report = build_report(**inputs)
        for pair in report["primary"]["paired"]:
            self.assertGreater(pair["n"], 0)
            self.assertEqual(0, pair["left_only"] + pair["right_only"])
            self.assertEqual(1.0, pair["exact_mcnemar_p"])

        empty = copy.deepcopy(self.inputs)
        for row in empty["responses"]:
            row["status"] = "provider_failure"
        empty["locked"] = []
        empty["sensitivity"] = []
        # Valid sealed requests consistent with manifest/arm_map
        # (real expected_sha256 values); requests=None now fail-closed.
        empty["requests"] = copy.deepcopy(self.inputs["requests"])
        empty["operational"] = None
        report = build_report(**empty)
        for pair in report["primary"]["paired"]:
            self.assertEqual(0, pair["n"])
            self.assertIsNone(pair["exact_mcnemar_p"])

    def test_hash_matching_neither_domain_fails(self):
        file_hashes = {
            "frozen-manifest.json": {
                "raw_sha256": _sha("manifest bytes"),
                "canonical_sha256": _canon(self.inputs["manifest"])},
            "sealed-arm-map.json": {
                "raw_sha256": _sha("arm bytes"),
                "canonical_sha256": _canon(self.inputs["arm_map"])},
            "locked-blind-grades.json": {
                "raw_sha256": _sha("locked bytes"),
                "canonical_sha256": _canon(self.inputs["locked"])},
            "sensitivity-grades.json": {
                "raw_sha256": _sha("sens bytes"),
                "canonical_sha256": _canon(self.inputs["sensitivity"])},
        }
        unsealed = {"hashes": {
            "manifest": _canon(self.inputs["manifest"]),
            "arm_map": _sha("arm bytes"),
            "primary": _canon(self.inputs["locked"]),
            "sensitivity": "0" * 64,
        }}
        with self.assertRaises(DatedReportError):
            self.build(unsealed=unsealed, file_hashes=file_hashes)

    def test_mcnemar_nontrivial_discordant_counts(self):
        # 3-vs-0 discordant: exact two-sided p = 2 * C(3,0)/2**3 = 0.25.
        inputs = copy.deepcopy(self.inputs)
        assignments = inputs["arm_map"]["assignments"]
        for grade in inputs["locked"]:
            arm = assignments[grade["id"]]["arm"]
            if arm == "full":
                grade["correct"] = True
            elif arm == "harness":
                grade["correct"] = False
        pair = build_report(**inputs)["primary"]["paired"][0]
        self.assertEqual(("full", "harness"), (pair["left"], pair["right"]))
        self.assertEqual(3, pair["left_only"])
        self.assertEqual(0, pair["right_only"])
        self.assertEqual(0.25, pair["exact_mcnemar_p"])
        # 4-vs-1 discordant: p = 2 * (C(5,0)+C(5,1))/2**5 = 0.375.
        outcomes = {
            "full": ["correct"] * 4 + ["incorrect"],
            "harness": ["incorrect"] * 4 + ["correct"],
            "embedding": ["correct"] * 5,
        }
        direct = _paired(outcomes, "full", "harness")
        self.assertEqual(4, direct["left_only"])
        self.assertEqual(1, direct["right_only"])
        self.assertEqual(0.375, direct["exact_mcnemar_p"])

    def test_library_unique_prefix_resolves_and_ambiguous_fails(self):
        # Unique first-segment prefix: "library" -> thread "library-book".
        inputs = self._two_thread_flip_inputs()
        for case in inputs["manifest"]["cases"]:
            if case["thread"] == "beta":
                case["thread"] = "library-book"
        clean = build_report(**copy.deepcopy(inputs))
        by_thread = clean["sensitivity"]["by_thread"]
        self.assertIn("library-book", by_thread)
        unsealed = {
            "sensitivity": {
                "combined": copy.deepcopy(clean["sensitivity"]["combined"]),
                "alpha": copy.deepcopy(by_thread["alpha"]["summary"]),
                "library": copy.deepcopy(
                    by_thread["library-book"]["summary"]),
            },
            "sensitivity_affected": {
                "alpha": self._historical_affected(
                    by_thread["alpha"]["affected"]),
                "library": self._historical_affected(
                    by_thread["library-book"]["affected"]),
            },
        }
        ok = build_report(**{**copy.deepcopy(inputs), "unsealed": unsealed})
        self.assertEqual(clean["primary"], ok["primary"])

        # Duplicate group keys resolving to the same thread must fail.
        dup = copy.deepcopy(unsealed)
        dup["sensitivity"]["library-book"] = copy.deepcopy(
            by_thread["library-book"]["summary"])
        with self.assertRaisesRegex(
                DatedReportError,
                r"both resolve to thread 'library-book'"):
            build_report(**{**copy.deepcopy(inputs), "unsealed": dup})

        # Duplicate sensitivity_affected keys resolving to the same
        # thread must also fail visibly.
        dup_affected = copy.deepcopy(unsealed)
        dup_affected["sensitivity_affected"]["library-book"] = copy.deepcopy(
            by_thread["library-book"]["affected"])
        # The group summaries still resolve cleanly here; only the
        # affected breakdown duplicates a thread. Because the summary
        # section runs first and passes, the failure must come from the
        # affected duplicate check.
        dup_affected["sensitivity"] = {}
        with self.assertRaisesRegex(
                DatedReportError,
                r"sensitivity_affected group 'library-book' "
                r"duplicates thread 'library-book'"):
            build_report(**{**copy.deepcopy(inputs), "unsealed": dup_affected})

        # Ambiguous prefix: both library-book and library-card exist.
        # Isolate the ambiguity: the unsealed blob carries only the
        # combined summary plus the ambiguous "library" group, so the
        # failure must come from resolving "library" itself -- not from
        # an unrelated stale group key evaluated earlier.
        amb_inputs = copy.deepcopy(inputs)
        for case in amb_inputs["manifest"]["cases"]:
            if case["thread"] == "alpha":
                case["thread"] = "library-card"
        amb_clean = build_report(**copy.deepcopy(amb_inputs))
        amb_by_thread = amb_clean["sensitivity"]["by_thread"]
        self.assertIn("library-book", amb_by_thread)
        self.assertIn("library-card", amb_by_thread)
        ambiguous_unsealed = {
            "sensitivity": {
                "combined": copy.deepcopy(
                    amb_clean["sensitivity"]["combined"]),
                "library": copy.deepcopy(
                    amb_by_thread["library-book"]["summary"]),
            },
            "sensitivity_affected": {
                "library": self._historical_affected(
                    amb_by_thread["library-book"]["affected"]),
            },
        }
        with self.assertRaisesRegex(
                DatedReportError,
                r"unsealed sensitivity group 'library' has no derived thread"):
            build_report(**{**amb_inputs, "unsealed": ambiguous_unsealed})

    def test_duplicate_embedded_paired_entry_rejected(self):
        clean = self.build()
        bad = copy.deepcopy(expected_primary())
        bad["paired"].append(copy.deepcopy(bad["paired"][0]))
        with self.assertRaisesRegex(DatedReportError, r"paired .* duplicated"):
            self.build(unsealed={"primary": bad, "hashes": {}})
        self.assertEqual(clean["primary"], self.build()["primary"])

    def test_load_report_boundary_converts_artifact_shape_errors(self):
        # Direct-API guard mutations are covered elsewhere; this pins the
        # narrow load_report backstop itself via a monkeypatched builder.
        def run_with_side_effect(side_effect):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "frozen-manifest.json").write_text("{}", encoding="utf-8")
                (root / "sealed-arm-map.json").write_text("{}", encoding="utf-8")
                (root / "locked-blind-grades.json").write_text("[]", encoding="utf-8")
                (root / "sealed-responses.jsonl").write_text("", encoding="utf-8")
                (root / "sealed-requests.json").write_text("[]", encoding="utf-8")
                with patch.object(
                        dated_report_module, "build_report",
                        side_effect=side_effect):
                    return load_report(root)

        for exc in (KeyError("missing"), TypeError("bad type"),
                    AttributeError("bad attr"), IndexError("bad index")):
            with self.subTest(exc=type(exc).__name__):
                with self.assertRaisesRegex(
                        DatedReportError, "artifact shape invalid"):
                    run_with_side_effect(exc)
        with self.assertRaisesRegex(
                DatedReportError, "original inconsistent"):
            run_with_side_effect(DatedReportError("original inconsistent"))
        with self.assertRaises(RuntimeError):
            run_with_side_effect(RuntimeError("programming bug"))

    def test_unsealed_excluded_from_pair_compared_when_present(self):
        # Absence is historical-optionality: must still pass.
        absent = copy.deepcopy(expected_primary())
        for pair in absent["paired"]:
            del pair["excluded_from_pair"]
        report = self.build(unsealed={"primary": absent, "hashes": {}})
        self.assertEqual(expected_primary(), report["primary"])
        # A present-but-tampered value must fail.
        tampered = copy.deepcopy(expected_primary())
        tampered["paired"][1]["excluded_from_pair"] = 99
        with self.assertRaises(DatedReportError):
            self.build(unsealed={"primary": tampered, "hashes": {}})

    def test_by_category_compares_full_summary_when_paired_present(self):
        clean = self.build()
        emb = copy.deepcopy(clean["by_category"]["answerable"])
        ok = self.build(unsealed={
            "by_category": {"answerable": {"primary": emb}}})
        self.assertEqual(clean["primary"], ok["primary"])
        # Tampered paired fields (incl. excluded_from_pair) must fail.
        for field, value in (("exact_mcnemar_p", 0.123),
                             ("excluded_from_pair", 99),
                             ("left_only", 99)):
            with self.subTest(field=field):
                bad = copy.deepcopy(clean["by_category"]["answerable"])
                bad["paired"][0][field] = value
                with self.assertRaises(DatedReportError):
                    self.build(unsealed={
                        "by_category": {"answerable": {"primary": bad}}})
        # Paired absent historically: all_case/all_case_n still compared.
        no_paired = copy.deepcopy(clean["by_category"]["answerable"])
        del no_paired["paired"]
        self.build(unsealed={
            "by_category": {"answerable": {"primary": no_paired}}})

    def test_malformed_artifact_shapes_become_dated_report_error(self):
        def mutations():
            return {
                "missing_response_status": lambda b: b["responses"][0].pop("status"),
                "non_dict_case": lambda b: b["manifest"]["cases"].__setitem__(0, "nope"),
                "missing_packed_start": lambda b: b["manifest"]["cases"][0]["arms"]["embedding"]["packed_evidence"][0].pop("start"),
                "string_token_sum": lambda b: b["responses"][0].update(provider_input_tokens="many"),
                "string_latency": lambda b: b["responses"][0].update(generation_seconds="slow"),
                "non_dict_source": lambda b: b["manifest"]["cases"][0]["sources"].__setitem__(0, 42),
                "non_dict_arm_spec": lambda b: b["manifest"]["cases"][0]["arms"].__setitem__("full", "x"),
                "non_dict_operational_row": lambda b: b["operational"].__setitem__(0, "x"),
                "non_dict_unsealed": lambda b: b.update(unsealed=["x"]),
                "locked_unresolved_non_bool": lambda b: b["locked"][0].update(unresolved=0),
            }
        for name, mutate in mutations().items():
            with self.subTest(case=name):
                bad = copy.deepcopy(self.inputs)
                mutate(bad)
                with self.assertRaises(DatedReportError):
                    build_report(**bad)

    def test_cli_failure_rc1_stderr_no_stdout(self):
        def write_dir(root, inputs, raw_manifest=None):
            def write(name, obj):
                (root / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
            if raw_manifest is None:
                write("frozen-manifest.json", inputs["manifest"])
            else:
                (root / "frozen-manifest.json").write_text(
                    raw_manifest, encoding="utf-8")
            write("sealed-arm-map.json", inputs["arm_map"])
            write("locked-blind-grades.json", inputs["locked"])
            write("sensitivity-grades.json", inputs["sensitivity"])
            write("sealed-requests.json", inputs["requests"])
            write("operational-outcomes.json", inputs["operational"])
            with (root / "sealed-responses.jsonl").open("w", encoding="utf-8") as fh:
                for row in inputs["responses"]:
                    fh.write(json.dumps(row) + "\n")

        def run_cli(root):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = main([str(root)])
            return rc, out.getvalue(), err.getvalue()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Malformed shape: missing response status.
            bad = copy.deepcopy(self.inputs)
            del bad["responses"][0]["status"]
            write_dir(root, bad)
            rc, stdout_text, stderr_text = run_cli(root)
            self.assertEqual(1, rc)
            self.assertEqual("", stdout_text)
            self.assertTrue(
                stderr_text.startswith("dated_report: INCONSISTENT:"),
                stderr_text)
        with tempfile.TemporaryDirectory() as td:
            # Missing required artifacts.
            rc, stdout_text, stderr_text = run_cli(Path(td))
            self.assertEqual(1, rc)
            self.assertEqual("", stdout_text)
            self.assertTrue(
                stderr_text.startswith("dated_report: INCONSISTENT:"),
                stderr_text)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_dir(root, copy.deepcopy(self.inputs), raw_manifest="{not json")
            rc, stdout_text, stderr_text = run_cli(root)
            self.assertEqual(1, rc)
            self.assertEqual("", stdout_text)
            self.assertTrue(
                stderr_text.startswith("dated_report: ERROR:"), stderr_text)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_dir(root, copy.deepcopy(self.inputs))
            (root / "frozen-manifest.json").write_bytes(b"\xff\xfe not utf-8")
            rc, stdout_text, stderr_text = run_cli(root)
            self.assertEqual(1, rc)
            self.assertEqual("", stdout_text)
            self.assertTrue(
                stderr_text.startswith("dated_report: ERROR:"), stderr_text)

    def test_cli_directory_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def write(name, obj):
                (root / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
            write("frozen-manifest.json", self.inputs["manifest"])
            write("sealed-arm-map.json", self.inputs["arm_map"])
            write("locked-blind-grades.json", self.inputs["locked"])
            write("sensitivity-grades.json", self.inputs["sensitivity"])
            write("sealed-requests.json", self.inputs["requests"])
            write("operational-outcomes.json", self.inputs["operational"])
            with (root / "sealed-responses.jsonl").open("w", encoding="utf-8") as fh:
                for row in self.inputs["responses"]:
                    fh.write(json.dumps(row) + "\n")
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main([str(root)])
            self.assertEqual(0, rc)
            report = json.loads(out.getvalue())
            self.assertEqual(expected_primary(), report["primary"])
            self.assertEqual({a: report["primary"]["all_case"][a]["correct"]
                              for a in ARMS},
                             {"full": 2, "harness": 2, "embedding": 1})


if __name__ == "__main__":
    unittest.main()
