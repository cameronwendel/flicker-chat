"""Tracked budget-policy study runner (retained reconstruction).

This module is a reconstructible adaptation prepared 2026-12-18 from a
prior offline probe. The adjacent public JSON records the reconstruction.
It defines arms, rates, contexts, grouping, and thresholds for this runner.
The metadata records that byte identity with the original run is unverified.

Policy variation is subclass-only: production ``Budget.limit`` is never
edited. The runner is offline and lexical-only; token counts are
``Budget.measure``/``Budget.count`` estimates, never provider usage. The
frozen holdout is never loaded. Any default policy change remains
owner-only.

Invocation from the repository root:

    python3 -B -m case_studies.budget_policy_probe table
    python3 -B -m case_studies.budget_policy_probe adversarial \
        --arm SQ --context 32768 [--out FILE.json]
    python3 -B -m case_studies.budget_policy_probe adversarial \
        --arm OFFICIAL_DEFAULT [--out FILE.json]
    python3 -B -m case_studies.budget_policy_probe benchmark \
        --arm CAP16384 --context 131072 [--out FILE.json]

``--out`` writes JSON only when explicitly supplied; there is no default
output path. ``--config PATH`` overrides the adjacent JSON configuration
(the only override); the default is found relative to this file, so it
works from any working directory.
"""
import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

# Direct-execution support only: when run as a plain script there is no
# package context, so derive the repository root from this file. Module
# execution from the repository root (the documented invocation) needs
# no path insertion.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import flicker_chat.budget as _bmod
from flicker_chat import ledger, memory, recall
from flicker_chat.budget import Budget
from case_studies import adversarial_recall as adv
from case_studies import context_benchmark as cb
from case_studies import expansive_corpus, hermes_corpus, independent_corpus, year_corpus

DEFAULT_CONFIG_NAME = "budget_policy_config.json"
_CORPUS_MODULES = {
    "independent": independent_corpus,
    "hermes": hermes_corpus,
    "year": year_corpus,
    "expansive": expansive_corpus,
}


class ConfigError(ValueError):
    """Raised when the study configuration is malformed or inconsistent."""


def _is_int(value):
    return type(value) is int


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _require_keys(obj, expected, where):
    if not isinstance(obj, dict):
        raise ConfigError(f"{where}: must be a JSON object.")
    missing = sorted(set(expected) - set(obj))
    unknown = sorted(set(obj) - set(expected))
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}.")
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}.")


def _require_string(obj, key, where):
    if not isinstance(obj[key], str) or not obj[key]:
        raise ConfigError(f"{where}.{key}: must be a non-empty string.")


def policy_limit(context, *, fraction_divisor, cap, floor, max_output, fallback):
    """Effective limit for one configured policy arm at one context."""
    if not context:
        return fallback
    return min(max(floor, context // fraction_divisor), cap, context - max_output)


def _arm_by_name(cfg):
    return {arm["name"]: arm for arm in cfg["arms"]}


def validate_config(cfg):
    """Validate the full configuration shape; fail closed on any drift.

    Beyond shape checks, expected limits are recomputed from the arm
    formulas, rates must equal the live ``context_benchmark.Rates``
    defaults, and adversarial counts must match the live tracked cases.
    """
    _require_keys(cfg, {"schema_version", "title", "provenance", "parameters",
                        "contexts", "arms", "rates", "workloads",
                        "metric_definitions", "benchmark_grouping",
                        "decision_rule", "binding_gate", "invocation",
                        "constraints"}, "config")
    if not _is_int(cfg["schema_version"]) or cfg["schema_version"] != 1:
        raise ConfigError("config.schema_version: must be integer 1.")
    _require_string(cfg, "title", "config")

    prov = cfg["provenance"]
    public_fields = {"status", "prepared_on", "description", "byte_identity_claimed"}
    historical_strings = {"historical_study_baseline_commit", "historical_study_status",
                          "tracked_runner_baseline_commit"}
    historical_hashes = {"source_probe_sha256", "source_preregistration_sha256"}
    historical_fields = historical_strings | historical_hashes
    historical = isinstance(prov, dict) and bool(prov.keys() & historical_fields)
    _require_keys(prov, public_fields | (historical_fields if historical else set()), "provenance")
    if prov["status"] != "reconstructed_adaptation":
        raise ConfigError("provenance.status: must be 'reconstructed_adaptation'.")
    if prov["prepared_on"] != "2026-12-18":
        raise ConfigError("provenance.prepared_on: must be '2026-12-18'.")
    if prov["byte_identity_claimed"] is not False:
        raise ConfigError("provenance.byte_identity_claimed: must be false.")
    _require_string(prov, "description", "provenance")
    if historical:
        for key in sorted(historical_strings):
            _require_string(prov, key, "provenance")
        for key in sorted(historical_hashes):
            value = prov[key]
            if not (isinstance(value, str) and len(value) == 64
                    and all(c in "0123456789abcdef" for c in value)):
                raise ConfigError(f"provenance.{key}: must be a 64-char hex sha256.")

    params = cfg["parameters"]
    _require_keys(params, {"target", "max_output", "floor",
                           "unknown_context_fallback_bytes", "ceiling_rule",
                           "limit_formula"}, "parameters")
    for key in ("target", "max_output", "floor", "unknown_context_fallback_bytes"):
        if not _is_int(params[key]):
            raise ConfigError(f"parameters.{key}: must be an integer.")
    if params["target"] != 0:
        raise ConfigError("parameters.target: must be 0 for this study.")
    if params["max_output"] != 512:
        raise ConfigError("parameters.max_output: must be 512 for this study.")
    if params["floor"] != 512:
        raise ConfigError("parameters.floor: must be 512 for this study.")
    if params["unknown_context_fallback_bytes"] != 8192:
        raise ConfigError(
            "parameters.unknown_context_fallback_bytes: must be 8192.")
    if params["ceiling_rule"] != "context - max_output":
        raise ConfigError(
            "parameters.ceiling_rule: must be 'context - max_output'.")
    _require_string(params, "limit_formula", "parameters")

    contexts = cfg["contexts"]
    if (not isinstance(contexts, list) or contexts != [32768, 131072]
            or not all(_is_int(c) for c in contexts)):
        raise ConfigError("contexts: must be exactly [32768, 131072].")

    arms = cfg["arms"]
    if not isinstance(arms, list) or not arms:
        raise ConfigError("arms: must be a non-empty list.")
    names = []
    for arm in arms:
        if not isinstance(arm, dict) or not isinstance(arm.get("name"), str):
            raise ConfigError("arms: every arm must be an object with a name.")
        names.append(arm["name"])
    if len(set(names)) != len(names):
        raise ConfigError("arms: names must be unique.")
    if set(names) != {"SQ", "CAP16384", "FRAC25", "OFFICIAL_DEFAULT"}:
        raise ConfigError(
            "arms: names must be exactly SQ, CAP16384, FRAC25, "
            "OFFICIAL_DEFAULT.")
    for arm in arms:
        where = f"arms[{arm['name']}]"
        kind = arm.get("kind")
        if kind == "policy_subclass":
            _require_keys(arm, {"name", "kind", "description",
                                "fraction_divisor", "cap", "expected_limits",
                                "unknown_context_fallback_bytes"}, where)
            _require_string(arm, "description", where)
            if not _is_int(arm["fraction_divisor"]) or arm["fraction_divisor"] <= 0:
                raise ConfigError(f"{where}.fraction_divisor: must be a positive int.")
            if not _is_int(arm["cap"]) or arm["cap"] < params["floor"]:
                raise ConfigError(f"{where}.cap: must be an int >= floor.")
            if arm["unknown_context_fallback_bytes"] != params["unknown_context_fallback_bytes"]:
                raise ConfigError(f"{where}.unknown_context_fallback_bytes: must match parameters.")
            expected = arm["expected_limits"]
            if not isinstance(expected, dict):
                raise ConfigError(
                    f"{where}.expected_limits: must be a JSON object.")
            if set(expected) != {str(c) for c in contexts}:
                raise ConfigError(f"{where}.expected_limits: keys must be the context list.")
            for ctx in contexts:
                computed = policy_limit(
                    ctx, fraction_divisor=arm["fraction_divisor"], cap=arm["cap"],
                    floor=params["floor"], max_output=params["max_output"],
                    fallback=params["unknown_context_fallback_bytes"])
                if expected[str(ctx)] != computed or not _is_int(expected[str(ctx)]):
                    raise ConfigError(
                        f"{where}.expected_limits[{ctx}]: config says "
                        f"{expected[str(ctx)]!r}, formula computes {computed}.")
        elif kind == "official_default":
            _require_keys(arm, {"name", "kind", "description",
                                "expected_limits",
                                "unknown_context_fallback_bytes"}, where)
            _require_string(arm, "description", where)
            if arm["unknown_context_fallback_bytes"] != params["unknown_context_fallback_bytes"]:
                raise ConfigError(f"{where}.unknown_context_fallback_bytes: must match parameters.")
            if not isinstance(arm["expected_limits"], dict):
                raise ConfigError(
                    f"{where}.expected_limits: must be a JSON object.")
            if arm["expected_limits"] != {"0": params["unknown_context_fallback_bytes"]}:
                raise ConfigError(f"{where}.expected_limits: must be the byte fallback at context 0.")
        else:
            raise ConfigError(f"{where}.kind: unknown arm kind {kind!r}.")

    rates = cfg["rates"]
    _require_keys(rates, {"units", "input", "cached", "output", "embedding",
                          "source", "usd_totals_include_fixed_output",
                          "fixed_output_note"}, "rates")
    if rates["units"] != "USD per million tokens":
        raise ConfigError("rates.units: must be 'USD per million tokens'.")
    for key in ("input", "cached", "output", "embedding"):
        if not _is_number(rates[key]) or rates[key] < 0:
            raise ConfigError(f"rates.{key}: must be a finite nonnegative number.")
    live = asdict(cb.Rates())
    for key, value in live.items():
        if float(rates[key]) != float(value):
            raise ConfigError(
                f"rates.{key}: config {rates[key]!r} does not match live "
                f"context_benchmark.Rates default {value!r}.")
    if rates["usd_totals_include_fixed_output"] is not True:
        raise ConfigError("rates.usd_totals_include_fixed_output: must be true.")
    _require_string(rates, "source", "rates")
    _require_string(rates, "fixed_output_note", "rates")

    workloads = cfg["workloads"]
    _require_keys(workloads, {"adversarial", "context_benchmark"}, "workloads")
    adv_cfg = workloads["adversarial"]
    _require_keys(adv_cfg, {"name", "module", "cases", "additional_checks",
                            "total_checks", "expected_present_in_cases",
                            "expected_absent_in_cases", "mode_argument",
                            "description"}, "workloads.adversarial")
    if adv_cfg["module"] != "case_studies.adversarial_recall":
        raise ConfigError("workloads.adversarial.module: unexpected module.")
    if adv_cfg["mode_argument"] != "adversarial":
        raise ConfigError("workloads.adversarial.mode_argument: must be 'adversarial'.")
    live_present = sum(1 for *_rest, expected in adv.CASES if expected is True)
    live_absent = sum(1 for *_rest, expected in adv.CASES if expected is False)
    if adv_cfg["cases"] != len(adv.CASES):
        raise ConfigError("workloads.adversarial.cases: does not match live CASES.")
    if adv_cfg["expected_present_in_cases"] != live_present:
        raise ConfigError("workloads.adversarial.expected_present_in_cases: does not match live CASES.")
    if adv_cfg["expected_absent_in_cases"] != live_absent:
        raise ConfigError("workloads.adversarial.expected_absent_in_cases: does not match live CASES.")
    if adv_cfg["additional_checks"] != 2 or adv_cfg["total_checks"] != adv_cfg["cases"] + 2:
        raise ConfigError("workloads.adversarial: total must be cases + 2 additional checks.")
    for key in ("name", "description"):
        _require_string(adv_cfg, key, "workloads.adversarial")

    bench_cfg = workloads["context_benchmark"]
    _require_keys(bench_cfg, {"name", "module", "corpora",
                              "deterministic_tracked_generators", "seed",
                              "seed_note", "description"},
                  "workloads.context_benchmark")
    if bench_cfg["module"] != "case_studies.context_benchmark":
        raise ConfigError("workloads.context_benchmark.module: unexpected module.")
    if bench_cfg["corpora"] != ["independent", "hermes", "year", "expansive"]:
        raise ConfigError(
            "workloads.context_benchmark.corpora: must be the four tracked "
            "generators in order.")
    if bench_cfg["deterministic_tracked_generators"] is not True:
        raise ConfigError(
            "workloads.context_benchmark.deterministic_tracked_generators: must be true.")
    if bench_cfg["seed"] is not None:
        raise ConfigError(
            "workloads.context_benchmark.seed: must be null (no seed; "
            "generators are deterministic).")
    for key in ("name", "seed_note", "description"):
        _require_string(bench_cfg, key, "workloads.context_benchmark")

    metrics = cfg["metric_definitions"]
    _require_keys(metrics, {"adversarial_passed",
                            "adversarial_expected_absent_admission", "pooled",
                            "pilot_including_duplicate_year",
                            "pooled_lexical_sends_and_probes",
                            "hits_positive_and_exact", "absent_with_active",
                            "ideal_prefix_cached_tokens",
                            "ideal_prefix_assumption",
                            "long_replacement_threshold_chars",
                            "long_replacement_affected", "estimates_note"},
                  "metric_definitions")
    for key in metrics:
        if key == "long_replacement_threshold_chars":
            if not _is_int(metrics[key]) or metrics[key] != 240:
                raise ConfigError(
                    "metric_definitions.long_replacement_threshold_chars: must be 240.")
        else:
            _require_string(metrics, key, "metric_definitions")

    grouping = cfg["benchmark_grouping"]
    _require_keys(grouping, {"pooled_group", "pilot_group",
                             "pooled_excluded_group"}, "benchmark_grouping")
    if grouping != {"pooled_group": "pooled",
                    "pilot_group": "pilot_including_duplicate_year",
                    "pooled_excluded_group": "year_360"}:
        raise ConfigError("benchmark_grouping: unexpected grouping values.")

    rule = cfg["decision_rule"]
    _require_keys(rule, {"material_recall_gain_pooled_positive_lexical_probes",
                         "material_recall_gain_adversarial_passed_vs_sq_same_context",
                         "material_recall_gain_requires_no_increase_in_expected_absent_admission",
                         "material_cost_increase_ideal_prefix_usd_vs_sq_threshold_fraction",
                         "material_cost_increase_percent", "recommendation_rule",
                         "combined_arm_run", "default_change_authority"},
                  "decision_rule")
    if rule["material_recall_gain_pooled_positive_lexical_probes"] != 3:
        raise ConfigError("decision_rule: pooled material gain threshold must be 3.")
    if rule["material_recall_gain_adversarial_passed_vs_sq_same_context"] != 1:
        raise ConfigError("decision_rule: adversarial material gain threshold must be 1.")
    if rule["material_recall_gain_requires_no_increase_in_expected_absent_admission"] is not True:
        raise ConfigError("decision_rule: material gain must require no absent-admission increase.")
    if not _is_number(rule["material_cost_increase_ideal_prefix_usd_vs_sq_threshold_fraction"]) \
            or rule["material_cost_increase_ideal_prefix_usd_vs_sq_threshold_fraction"] != 0.1:
        raise ConfigError("decision_rule: material cost threshold fraction must be 0.1.")
    if rule["material_cost_increase_percent"] != 10:
        raise ConfigError("decision_rule: material cost threshold percent must be 10.")
    if rule["combined_arm_run"] is not False:
        raise ConfigError("decision_rule.combined_arm_run: must be false (not run).")
    _require_string(rule, "recommendation_rule", "decision_rule")
    _require_string(rule, "default_change_authority", "decision_rule")
    if "owner-only" not in rule["default_change_authority"]:
        raise ConfigError("decision_rule.default_change_authority: must state owner-only.")

    gate = cfg["binding_gate"]
    _require_keys(gate, {"status", "conditions", "description"}, "binding_gate")
    if gate["status"] != "required_for_any_future_default_policy_proposal":
        raise ConfigError("binding_gate.status: unexpected status.")
    _require_string(gate, "description", "binding_gate")
    conditions = gate["conditions"]
    if not isinstance(conditions, list) or len(conditions) != 3 \
            or not all(isinstance(c, str) and c for c in conditions):
        raise ConfigError("binding_gate.conditions: must be three non-empty strings.")
    joined = " ".join(conditions)
    for needle in ("unconstrained demand exceeds", "status quo clips",
                   "recall plus token/cache costs are measured"):
        if needle not in joined:
            raise ConfigError(f"binding_gate.conditions: missing {needle!r}.")

    invocation = cfg["invocation"]
    _require_keys(invocation, {"from_repository_root", "out_note",
                               "config_note"}, "invocation")
    commands = invocation["from_repository_root"]
    if not isinstance(commands, list) or not commands or not all(
            isinstance(c, str) and c.startswith(
                "python3 -B -m case_studies.budget_policy_probe")
            for c in commands):
        raise ConfigError(
            "invocation.from_repository_root: must list module invocations "
            "from the repository root.")
    _require_string(invocation, "out_note", "invocation")
    _require_string(invocation, "config_note", "invocation")

    constraints = cfg["constraints"]
    if not isinstance(constraints, list) or not constraints \
            or not all(isinstance(c, str) and c for c in constraints):
        raise ConfigError("constraints: must be a non-empty list of strings.")
    joined = " ".join(constraints)
    if "Budget.limit untouched" not in joined:
        raise ConfigError("constraints: must state Budget.limit untouched.")
    if "never run or loaded" not in joined:
        raise ConfigError("constraints: must state the frozen holdout is never run or loaded.")
    if "owner-only" not in joined:
        raise ConfigError("constraints: must state default changes are owner-only.")
    return cfg


def load_config(path=None):
    """Load and validate the study configuration.

    Default: the JSON file adjacent to this script, located via this
    file's own path so the default works from any working directory.
    ``path`` (the ``--config`` option) is the only override.
    """
    config_path = Path(path) if path else Path(__file__).resolve().with_name(
        DEFAULT_CONFIG_NAME)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {config_path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(
            f"config {config_path} is not valid UTF-8: {exc}") from exc
    try:
        cfg = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config {config_path} is not valid JSON: {exc}") from exc
    return validate_config(cfg)


class _PolicyBudget(Budget):
    """Subclass-only policy variation; production Budget.limit is untouched."""

    _fraction_divisor = 10
    _cap = 4096
    _floor = 512
    _fallback_bytes = 8192

    @property
    def limit(self):
        if not self.context:
            return self._fallback_bytes
        return self.target or policy_limit(
            self.context, fraction_divisor=self._fraction_divisor,
            cap=self._cap, floor=self._floor, max_output=self.max_output,
            fallback=self._fallback_bytes)


def _policy_class(cfg, arm_cfg):
    params = cfg["parameters"]
    return type(
        f"{arm_cfg['name']}Budget", (_PolicyBudget,),
        {"_fraction_divisor": arm_cfg["fraction_divisor"],
         "_cap": arm_cfg["cap"],
         "_floor": params["floor"],
         "_fallback_bytes": params["unknown_context_fallback_bytes"]})


def policy_arms(cfg):
    """Ordered (name, class) pairs for the subclass policy arms."""
    return [(arm["name"], _policy_class(cfg, arm))
            for arm in cfg["arms"] if arm["kind"] == "policy_subclass"]


def arm_budget(cfg, arm, context):
    """Build the configured budget for an arm name at a context."""
    arms = _arm_by_name(cfg)
    if arm not in arms:
        raise ConfigError(
            f"unknown arm {arm!r}; expected one of {sorted(arms)}.")
    if arms[arm]["kind"] == "official_default":
        return Budget()
    params = cfg["parameters"]
    cls = _policy_class(cfg, arms[arm])
    return cls(context=context, max_output=params["max_output"],
               target=params["target"])


def head_info(cfg):
    return dict(budget_module=_bmod.__name__, cb_module=cb.__name__,
                memory_module=memory.__name__, runner_module=__name__,
                config_title=cfg["title"],
                config_schema_version=cfg["schema_version"])


def config_summary(cfg):
    rates = cfg["rates"]
    return dict(
        title=cfg["title"], schema_version=cfg["schema_version"],
        provenance_status=cfg["provenance"]["status"],
        byte_identity_claimed=cfg["provenance"]["byte_identity_claimed"],
        parameters=dict(cfg["parameters"]), contexts=list(cfg["contexts"]),
        rates={k: rates[k] for k in ("units", "input", "cached", "output",
                                     "embedding",
                                     "usd_totals_include_fixed_output")})


def configured_rates(cfg):
    rates = cfg["rates"]
    return cb.Rates(input=rates["input"], cached=rates["cached"],
                    output=rates["output"], embedding=rates["embedding"])


def do_table(cfg):
    params = cfg["parameters"]
    rows = []
    for ctx in [0] + list(cfg["contexts"]):
        for name, cls in policy_arms(cfg):
            b = cls() if ctx == 0 else cls(
                context=ctx, max_output=params["max_output"],
                target=params["target"])
            rows.append(dict(arm=name, context=ctx, max_output=b.max_output,
                             target=b.target, limit=b.limit, unit=b.unit))
    official = Budget()
    rows.append(dict(arm="OFFICIAL_DEFAULT", context=0,
                     max_output=official.max_output, target=official.target,
                     limit=official.limit, unit=official.unit))
    return dict(head=head_info(cfg), config=config_summary(cfg), rows=rows)


def run_adversarial(cfg, budget):
    """Mirror adversarial_recall.main exactly, with an explicit budget."""
    groups = defaultdict(lambda: dict(total=0, passed=0))
    details = []
    for kind, source, query, expected in adv.CASES:
        with closing(memory.connect(":memory:")) as db, db:
            memory.install(db)
            key = memory.create(db)
            memory.append(db, key, source, "",
                          memory.build(db, key, source, budget=budget),
                          "offline")
            for text in ("The meeting ended.", "We can continue tomorrow.",
                         "The weather is clear."):
                memory.append(db, key, text, "",
                              memory.build(db, key, text, budget=budget),
                              "offline")
            trace = memory.build(db, key, query, budget=budget)
            active = trace["active"]
            found = any(h["seq"] == 1 for h in active)
            ok = found == expected
            groups[kind]["total"] += 1
            groups[kind]["passed"] += ok
            details.append(dict(
                kind=kind, query=query, expected=expected, found=found,
                passed=bool(ok), used=trace["used"], budget=trace["budget"],
                unit=trace["unit"],
                active_seqs=[h["seq"] for h in active]))
    with closing(memory.connect(":memory:")) as db, db:
        memory.install(db)
        key = memory.create(db)
        for text in ("The lantern uses a red battery.",
                     "Use a blue battery for the lantern instead.",
                     "We paused.", "No other changes.", "The team went home."):
            memory.append(db, key, text, "",
                          memory.build(db, key, text, budget=budget),
                          "offline")
        ids = db.execute(
            "SELECT id FROM turns WHERE thread=? ORDER BY seq",
            (key,)).fetchall()
        ledger.supersede(db, key, ids[0][0], ids[1][0])
        trace = memory.build(db, key, "Which battery for the lantern?",
                             budget=budget)
        seqs = [h["seq"] for h in trace["active"]]
        ok = 2 in seqs and 1 not in seqs
        groups["correction"]["total"] += 1
        groups["correction"]["passed"] += ok
        details.append(dict(kind="correction", expected="turn 2 only",
                            found=seqs, passed=bool(ok), used=trace["used"],
                            budget=trace["budget"], unit=trace["unit"],
                            active_seqs=seqs))
    with closing(memory.connect(":memory:")) as db, db:
        memory.install(db)
        key = memory.create(db)
        for text in ("Take the red bicycle to the ferry.", "The rain stopped.",
                     "We spoke with the keeper.", "Pack an extra coat."):
            memory.append(db, key, text, "",
                          memory.build(db, key, text, budget=budget),
                          "offline")
        row = db.execute(
            "SELECT * FROM turns WHERE thread=? AND seq=1", (key,)).fetchone()
        hit = recall.excerpt_card(row, set(), .9)
        hit["semantic"] = True
        trace = memory.build(db, key, "Which vehicle are we bringing?",
                             vector_hits=[hit], budget=budget)
        ok = any(h["seq"] == 1 for h in trace["active"])
        groups["semantic_paraphrase"]["total"] += 1
        groups["semantic_paraphrase"]["passed"] += ok
        details.append(dict(
            kind="semantic_paraphrase", expected=True, found=bool(ok),
            passed=bool(ok), used=trace["used"], budget=trace["budget"],
            unit=trace["unit"],
            active_seqs=[h["seq"] for h in trace["active"]]))
    total = sum(g["total"] for g in groups.values())
    passed = sum(g["passed"] for g in groups.values())
    # Expected-absent counts cover CASES details only (correction and
    # semantic_paraphrase have non-boolean expected values).
    case_details = details[:len(adv.CASES)]
    absent = [d for d in case_details if d["expected"] is False]
    present = [d for d in case_details if d["expected"] is True]
    return dict(head=head_info(cfg), config=config_summary(cfg),
                budget_public=budget.public(), total=total, passed=passed,
                groups={k: dict(v) for k, v in groups.items()},
                details=details,
                present_total=len(present),
                present_found=sum(1 for d in present if d["found"]),
                absent_total=len(absent),
                absent_admitted=sum(1 for d in absent if d["found"]),
                absent_admitted_kinds=[d["kind"] for d in absent if d["found"]])


def thread_probe_flags(thread, questions, threshold_chars):
    """Flags in context_benchmark replay probe order (holdout split)."""
    by_label = {t["label"]: t for t in thread["turns"]}
    flags = []
    for q in questions:
        if q.get("split", "holdout") != "holdout":
            continue
        src = by_label.get(q.get("expected_label") or "")
        is_repl = bool(src and src.get("replaces"))
        affected = bool(is_repl and (len(src["user"]) > threshold_chars
                                     or len(src["assistant"] or "")
                                     > threshold_chars))
        flags.append(dict(
            kind=q["kind"], expected_label=q.get("expected_label"),
            is_replacement_source=is_repl,
            long_replacement_affected=affected,
            src_user_len=len(src["user"]) if src else None,
            src_assistant_len=len(src["assistant"] or "") if src else None))
    return flags


def run_benchmark(cfg, budget, rates):
    """Mirror context_benchmark.run grouping/pooled definitions."""
    if not budget.context:
        raise ValueError("Use a known context size for token estimates.")
    corpus_names = cfg["workloads"]["context_benchmark"]["corpora"]
    threshold = cfg["metric_definitions"]["long_replacement_threshold_chars"]
    grouping = cfg["benchmark_grouping"]
    groups, flags_by_group = {}, {}
    for name in corpus_names:
        corpus = _CORPUS_MODULES[name]
        data = corpus.generate()
        questions = defaultdict(list)
        for q in data["questions"]:
            questions[q["thread"]].append(q)
        with closing(memory.connect(":memory:")) as db:
            memory.install(db)
            for thread in data["threads"]:
                key = f"{name}_{len(thread['turns'])}"
                sends, probes, optional = groups.setdefault(
                    key, ([], [], Counter()))
                flags = flags_by_group.setdefault(key, [])
                qs = questions[thread["name"]]
                s, p, e = cb.replay(db, thread, qs, budget)
                fl = thread_probe_flags(thread, qs, threshold)
                if len(fl) != len(p):
                    raise ValueError(
                        f"flag/probe mismatch {key} {thread['name']}: "
                        f"{len(fl)} vs {len(p)}")
                sends.extend(s)
                probes.extend(p)
                optional.update(e)
                flags.extend(fl)
            db.commit()
    results = {k: cb.summarize(*v, budget, rates)
               for k, v in groups.items()}
    pooled_flags, pilot_flags = [], []
    for k in groups:
        pilot_flags.extend(flags_by_group[k])
        if k != grouping["pooled_excluded_group"]:
            pooled_flags.extend(flags_by_group[k])
    pooled_name = grouping["pooled_group"]
    pilot_name = grouping["pilot_group"]
    for name, omit in ((pooled_name, grouping["pooled_excluded_group"]),
                       (pilot_name, None)):
        selected = [v for k, v in groups.items() if k != omit]
        results[name] = cb.summarize(
            [s for sends, _, _ in selected for s in sends],
            [p for _, probes, _ in selected for p in probes],
            sum((v[2] for v in selected), Counter()), budget, rates)

    def probe_breakdown(scope_probes, scope_flags):
        def cnt(pred):
            idx = [i for i, f in enumerate(scope_flags) if pred(f)]
            pos = [scope_probes[i] for i in idx if scope_probes[i]["hits"]]
            exact = [scope_probes[i] for i in idx
                     if scope_probes[i]["hits"] and scope_probes[i]["exact"]]
            return dict(
                probes=len(idx), positive=len(pos),
                lexical_hits=sum(1 for p in pos if p["hits"].get("lexical")),
                exact_span=len(exact),
                exact_lexical_hits=sum(
                    1 for p in exact if p["hits"].get("lexical")))
        return dict(
            all=cnt(lambda f: True),
            replacement_source=cnt(lambda f: f["is_replacement_source"]),
            long_replacement_affected=cnt(
                lambda f: f["long_replacement_affected"]),
            excluding_long_replacement=cnt(
                lambda f: not f["long_replacement_affected"]),
            excluding_replacement_source=cnt(
                lambda f: not f["is_replacement_source"]))

    pooled_probes = []
    for k, v in groups.items():
        if k != grouping["pooled_excluded_group"]:
            pooled_probes.extend(v[1])
    return dict(
        head=head_info(cfg), config=config_summary(cfg),
        budget_public=budget.public(),
        usable_input=budget.context - budget.max_output,
        rates=dict(cb_rates={k: getattr(rates, k) for k in
                             ("input", "cached", "output", "embedding")}),
        group_keys=sorted(groups.keys()), results=results,
        pooled_probe_breakdown=probe_breakdown(pooled_probes, pooled_flags),
        pilot_probe_breakdown=probe_breakdown(
            [p for v in groups.values() for p in v[1]], pilot_flags),
        pooled_flag_counts=dict(
            replacement_source=sum(
                1 for f in pooled_flags if f["is_replacement_source"]),
            long_replacement_affected=sum(
                1 for f in pooled_flags if f["long_replacement_affected"]),
            probes=len(pooled_flags)))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Tracked budget-policy study runner "
                    "(offline, lexical estimates only).")
    ap.add_argument("mode", choices=("table", "adversarial", "benchmark"))
    ap.add_argument("--arm", default="SQ",
                    help="arm name from the configuration (default SQ)")
    ap.add_argument("--context", type=int, default=32768,
                    help="context window in estimated tokens "
                         "(default 32768; ignored by OFFICIAL_DEFAULT)")
    ap.add_argument("--config",
                    help="path to budget-policy JSON configuration "
                         "(default: budget_policy_config.json adjacent to "
                         "this script)")
    ap.add_argument("--out",
                    help="write JSON to this path (only when supplied; "
                         "no default output path)")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        ap.error(str(exc))
    if args.arm not in _arm_by_name(cfg):
        ap.error(f"unknown arm {args.arm!r}; expected one of "
                 f"{sorted(_arm_by_name(cfg))}.")
    t0 = time.time()
    if args.mode == "table":
        out = do_table(cfg)
    else:
        # Scoped to budget construction only (mirrors
        # context_benchmark.main): invalid --context / Budget values
        # become a clean parser error instead of a traceback.
        try:
            b = arm_budget(cfg, args.arm, args.context)
        except ValueError as exc:
            ap.error(str(exc))
        if args.mode == "benchmark" and not b.context:
            ap.error(
                f"benchmark mode requires a known context size; "
                f"arm {args.arm!r} resolved to context 0 (byte "
                f"fallback). Use a policy arm with --context, or "
                f"use adversarial mode for OFFICIAL_DEFAULT.")
        if args.mode == "adversarial":
            out = dict(arm=args.arm, context=b.context,
                       **run_adversarial(cfg, b))
        else:
            out = dict(arm=args.arm, context=b.context,
                       **run_benchmark(cfg, b, configured_rates(cfg)))
    out["elapsed_s"] = round(time.time() - t0, 3)
    text = json.dumps(out, indent=2, allow_nan=False)
    if args.out:
        try:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            ap.error(f"cannot write output {args.out}: {exc}")
        print(f"WROTE {args.out} elapsed_s={out['elapsed_s']}")
    else:
        print(text)


if __name__ == "__main__":
    main()
