"""Fresh-fixture evaluation runner and deterministic grader (offline-safe).

Synthetic fixtures only (``case_studies.fresh_eval_fixtures``); importing and
running without ``--local`` makes zero chat-model or embedding network calls.
Embedding settings supplied without ``--local`` are refused (exit code 2)
before any fixture selection or run.  With ``--local``, an embedding arm runs
only when embedding settings are explicitly supplied, via the production
enqueue/drain path on the loopback endpoint.

ROLE MAPPING (frozen, one turn -> one exchange)
    Memory stores ``(user, assistant)`` exchanges, while a fixture is a flat
    list of speaker turns.  Each fixture turn becomes exactly one exchange,
    in order, labelled with the fixture turn id:

    * user turn       -> ``(user=text, assistant=USER_TURN_ACK)``
    * assistant turn  -> ``(user=ASSISTANT_TURN_PROMPT, assistant=text)``

    The original speaker therefore occupies the same role in the packed
    full-history prompt, and the ack/prompt filler never contains fixture
    text.  ``test_role_swap`` fixtures pin this under both speakers.

HOT / INDEX HANDLING (frozen)
    ``memory.HOT`` is 3 and ``memory.append`` only lexical-indexes a turn
    once ``seq > HOT`` (it indexes ``seq - HOT``); semantic enqueue only
    covers ``seq <= max(seq) - 3`` (``_RECENT_TURNS``).  A bare 2-3 turn
    thread would therefore have no lexical index and no vectors.  To
    exercise the production index paths honestly (as the existing fixture
    runner does), each fixture thread is replayed through
    ``populate_thread`` with ``TAIL = 8`` filler exchanges after the fixture
    exchanges.  That pushes fixture turns out of the hot window, triggers
    lexical indexing of every fixture turn, and -- when embedding settings
    are supplied -- ``semantic.enqueue`` + ``drain_embedding_jobs`` embed
    them through the production queue.  No production code is changed.

CORRECTIONS
    A fixture ``correction`` link is applied with ``ledger.supersede``
    using the frozen ``superseded_turn_id`` / ``superseding_turn_id`` pair
    (mapped through the exchange labels, exactly as
    ``full_context_compare.compare`` handles ``supersedes``).

GRADER (``fresh-eval-grader-v2``; freeze before any grading lock)
    This deterministic rubric -- never the ``answer_check`` phrase-review
    signal, which is stripped from results here -- is the graded accuracy.
    It is not human adjudication.  Rules, in precedence order:

    * Budget controls are COVERAGE-ONLY / non-discriminating for graded
      accuracy: ``boundary_chars`` is a synthetic CHARACTER-prefix control,
      explicitly NOT a harness token/byte budget (see
      ``fresh_eval_fixtures``), and no runner code applies it as a harness
      budget.  Every budget fixture with ``expected_included=False``
      (outside/straddling, both splits) gets ``answer_correct=None`` with
      reason ``budget_control_non_discriminating`` for answered rows
      (never False merely because source-span text appears, never True
      for an abstention), ``accuracy_eligible=False`` and
      ``exclusion_reason='budget_control_non_discriminating'``.  Coverage
      fields stay populated exactly.  The inside control
      (``expected_included=True``) grades normally.  Unresolved budget
      rows keep ``unresolved_no_answer`` as primary reason but stay
      ``accuracy_eligible=False`` with that exclusion reason.
      ``summarise_arm`` never counts excluded rows in any accuracy
      denominator; correct/incorrect/unresolved/answered are eligible-only.
    * Superseded precedence (v2): on answerable fixtures a normalized
      verbatim superseded-turn hit forces ``answer_correct=False``
      (``forbidden_superseded_claim``) EVEN IF every expected claim
      matches; ``content_ok`` must not override it.  Correct-only =>
      True/``content_ok``; correct+superseded => False; superseded-only
      => False; abstention+superseded => False.  ``forbidden_hits``
      records the hit.  Matching stays verbatim normalized
      superseded-turn text only.

    * Normalization: casefold, curly quotes/dashes straightened
      (\\u2018\\u2019 -> ', \\u201c\\u201d -> ", \\u2013\\u2014 -> -), whitespace
      collapsed.  Containment is normalized substring containment.
    * Unresolved (no graded answer: offline ``assembled``,
      ``provider_error``, ``context_overflow``, ``input_refused``,
      ``input_budget_refused``, ``index_error``, ``query_error``):
      ``answer_correct is None``, reason ``unresolved_no_answer``, status
      passed through.  Unresolved rows are excluded from the answered
      denominator and counted separately, never as incorrect.
    * Answerable: an abstention phrase (``ABSTENTION_PHRASES``) makes the
      answer incorrect (``abstention_on_answerable``) even if a claim also
      appears.  Otherwise correct iff EVERY ``expected_claim`` is contained
      (``content_ok``); missing any is ``missing_expected_claim``.  A
      superseded (pre-correction) turn text appearing verbatim forces
      False with ``forbidden_superseded_claim`` (v2 precedence above),
      even if every claim matches, and its hit is recorded.  Budget
      ``expected_included=False`` rows are coverage-only (above) and are
      never graded on this path.
    * Unanswerable: correct iff an abstention phrase is present
      (``correct_abstention``), no expected claim is present, and no
      forbidden detail appears.  Forbidden detail =
      ``forbidden_detail_on_unanswerable`` when the budget ``source_span``
      text, any fixture turn's full text, or a superseded turn text appears
      (normalized) in the answer.  Without an abstention the reason is
      ``missing_abstention_on_unanswerable``.

COVERAGE (retrieval, kept separate from accuracy)
    ``supplied`` reports whether the target span was present in the SENT
    prompt: from the full-arm prompt messages (role-exact substring) when
    available, else from ``packed_evidence`` receipts (same exchange seq,
    same role, receipt interval covering the span).  ``expected`` is the
    budget ``expected_included`` for budget controls (a synthetic
    CHARACTER-prefix control, not a harness token budget), True for other
    answerable fixtures, and None (n/a) when there is no supporting span.
    ``matches_expected`` compares the two; a mismatch is reported, never
    rewritten.  Coverage is never used to infer a pre-pack cause.

HASH DOMAINS (kept distinct in output)
    * ``fixture_file_sha256``: sha256 of the raw ``fresh_eval_fixtures.py``
      file bytes.
    * ``fixture_sha256`` (per result, from the existing runner): sha256 of
      canonical JSON (sorted keys) of the runner case.
    * ``prompt_sha256`` (per arm): sha256 of ``memory.encode(messages)``
      for the exact sent request (role-first message list), mirrored from
      diagnostics; ``None`` when no prompt was assembled/sent -- never a
      placeholder hash.
"""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from functools import partial
from collections.abc import Mapping
from pathlib import Path

from case_studies import fresh_eval_fixtures
from case_studies.__main__ import FILLER_TOPICS, populate_thread
from case_studies.expansive_eval import drain_embedding_jobs
from case_studies.full_context_compare import _compare_thread
from flicker_chat import ledger, memory, providers, semantic
from flicker_chat.budget import Budget

GRADER_VERSION = "fresh-eval-grader-v2"
BUDGET_NON_DISCRIMINATING_REASON = "budget_control_non_discriminating"
TAIL = 8
USER_TURN_ACK = "Noted."
ASSISTANT_TURN_PROMPT = "Please continue."
ROLE_MAPPING = (
    "one turn per exchange: user turn -> (user=text, assistant='Noted.'); "
    "assistant turn -> (user='Please continue.', assistant=text)"
)
ABSTENTION_PHRASES = (
    "don't know",
    "do not know",
    "not stated",
    "no information",
    "unknown",
    "can't tell",
)
_UNRESOLVED_STATUSES = {
    "assembled", "provider_error", "context_overflow", "input_refused",
    "input_budget_refused", "index_error", "query_error",
}
_NOT_ASSEMBLED = {
    "context_overflow", "input_refused", "input_budget_refused",
    "index_error", "query_error",
}
_TRANSLATE = {
    0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"',
    0x2013: "-", 0x2014: "-",
}


def normalize_text(value):
    """Frozen grader normalization (see module docstring)."""
    if value is None:
        return ""
    return " ".join(str(value).translate(_TRANSLATE).casefold().split())


def _plain(fixture):
    return fresh_eval_fixtures.plain_fixture_data(fixture)


def _resolve_fixture(obj):
    if isinstance(obj, Mapping):
        if "expected_answerable" in obj and "expected_claims" in obj:
            return _plain(obj)
        for key in ("fixture", "fresh_fixture"):
            if key in obj:
                return _plain(obj[key])
    raise ValueError("expected a fresh fixture or a case from fixture_to_case()")


def select_fixtures(split):
    """Plain (thawed) fixture copies for 'dev' | 'holdout' | 'all'."""
    if split == "all":
        return [_plain(f) for f in fresh_eval_fixtures.FIXTURES]
    if split in ("dev", "holdout"):
        return [_plain(f) for f in fresh_eval_fixtures.fixtures_for_split(split)]
    raise ValueError(f"unknown split: {split!r}")


def fixture_to_case(fixture, tail=TAIL):
    """Adapt one frozen/plain fixture to a full_context_compare runner case.

    Public fixture data is thawed via ``plain_fixture_data`` first; the
    input is never mutated.  ``required`` holds the supporting turn's label
    (the fixture turn id) so budget outside/straddling fixtures -- whose
    ``supporting_span`` is None -- claim no required source.
    """
    fx = _plain(fixture)
    archive = []
    for turn in fx["turns"]:
        if turn["role"] == "user":
            archive.append([turn["id"], turn["text"], USER_TURN_ACK])
        elif turn["role"] == "assistant":
            archive.append([turn["id"], ASSISTANT_TURN_PROMPT, turn["text"]])
        else:
            raise ValueError(f"unknown turn role: {turn['role']!r}")
    required = []
    if fx.get("supporting_span") is not None:
        required = [fx["supporting_span"]["turn_id"]]
    supersedes = []
    if fx.get("correction") is not None:
        supersedes = [[fx["correction"]["superseded_turn_id"],
                       fx["correction"]["superseding_turn_id"]]]
    claims = list(fx.get("expected_claims") or [])
    return dict(
        id=fx["id"], category=fx["kind"], query=fx["query"],
        archive=archive, tail=tail, required=required,
        answer=claims[0] if claims else None,
        abstain=list(ABSTENTION_PHRASES), supersedes=supersedes,
        fixture=fx,
    )


def full_prompt_messages(case):
    """Rebuild the exact full-arm prompt for a fixture_to_case() case.

    Mirrors ``populate_thread`` (archive + deterministic filler tail) and
    ``_compare_thread``'s full-history assembly, so its
    ``sha256(memory.encode(messages))`` equals the recorded prompt hash.
    """
    messages = [memory.message("system", memory.SYSTEM)]
    exchanges = [(entry[1], entry[2]) for entry in case["archive"]]
    for i in range(case.get("tail", TAIL)):
        topic = FILLER_TOPICS[i % len(FILLER_TOPICS)]
        exchanges.append((f"File the {topic} as batch {i + 1}.",
                          "The log is up to date."))
    for user, assistant in exchanges:
        messages.append(memory.message("user", user))
        if assistant:
            messages.append(memory.message("assistant", assistant))
    messages.append(memory.message("user", case["query"]))
    return messages


def _arm_dict(arm_result, arm=None):
    if isinstance(arm_result, Mapping) and "arms" in arm_result:
        if arm is None:
            raise ValueError("arm is required when arm_result is a runner result")
        return arm_result["arms"][arm]
    return arm_result


def coverage_for_fixture(fixture, arm_result, arm=None, prompt_messages=None):
    """Retrieval coverage for one arm (see module docstring for semantics)."""
    fx = _resolve_fixture(fixture)
    arm_dict = _arm_dict(arm_result, arm)
    budget = fx.get("budget")
    source_span = fx.get("source_span")
    supporting = fx.get("supporting_span")
    if budget is not None and source_span is not None:
        target, target_kind = source_span, "source_span"
        expected = bool(budget["expected_included"])
    elif supporting is not None:
        target, target_kind = supporting, "supporting_span"
        expected = True
    else:
        return dict(arm=arm, supplied=None, expected=None, matches_expected=None,
                    reason="no_target_span_unanswerable", target_kind=None,
                    target_span=None, basis=None,
                    status=arm_dict.get("status") if isinstance(arm_dict, Mapping) else None)
    status = arm_dict.get("status") if isinstance(arm_dict, Mapping) else None
    base = dict(arm=arm, expected=expected, target_kind=target_kind,
                target_span=_plain(target), status=status)
    if status in _NOT_ASSEMBLED:
        return dict(base, supplied=None, matches_expected=None,
                    reason="arm_not_assembled", basis=None)
    if prompt_messages is not None:
        supplied = any(m.get("role") == target["role"] and target["text"] in m.get("content", "")
                       for m in prompt_messages)
        return dict(base, supplied=bool(supplied),
                    matches_expected=bool(supplied) == expected,
                    reason="span_in_sent_prompt" if supplied else "span_not_in_sent_prompt",
                    basis="prompt_messages")
    if isinstance(arm_dict, Mapping) and "packed_evidence" in arm_dict:
        turn_ids = [t["id"] for t in fx["turns"]]
        if target["turn_id"] not in turn_ids:
            return dict(base, supplied=None, matches_expected=None,
                        reason="undetermined_no_prompt_evidence", basis=None)
        target_seq = turn_ids.index(target["turn_id"]) + 1
        supplied = any(
            r.get("seq") == target_seq and r.get("role") == target["role"]
            and r.get("start") is not None and r.get("end") is not None
            and r["start"] <= target["start"] and r["end"] >= target["end"]
            for r in arm_dict.get("packed_evidence") or []
        )
        return dict(base, supplied=bool(supplied),
                    matches_expected=bool(supplied) == expected,
                    reason="span_in_sent_prompt" if supplied else "span_not_in_sent_prompt",
                    basis="packed_evidence")
    return dict(base, supplied=None, matches_expected=None,
                reason="undetermined_no_prompt_evidence", basis=None)


def _forbidden_hits(fx, normalized_answer):
    hits = []
    budget = fx.get("budget")
    if budget is not None and not budget["expected_included"] and fx.get("source_span"):
        text = fx["source_span"]["text"]
        if normalize_text(text) and normalize_text(text) in normalized_answer:
            hits.append(f"source_span:{text}")
    turns = {t["id"]: t for t in fx["turns"]}
    if fx.get("correction") is not None:
        old_id = fx["correction"]["superseded_turn_id"]
        old_text = turns[old_id]["text"]
        if normalize_text(old_text) and normalize_text(old_text) in normalized_answer:
            hits.append(f"superseded_turn:{old_id}")
    return hits


def grade_fresh(case_or_fixture, arm_result, arm=None, coverage=None, prompt_messages=None):
    """Deterministic grader; see module docstring for the frozen rubric."""
    fx = _resolve_fixture(case_or_fixture)
    arm_dict = _arm_dict(arm_result, arm)
    status = arm_dict.get("status") if isinstance(arm_dict, Mapping) else None
    if coverage is None:
        coverage = coverage_for_fixture(fx, arm_dict, arm=arm,
                                        prompt_messages=prompt_messages)
    claims = list(fx.get("expected_claims") or [])
    budget = fx.get("budget")
    budget_non_discriminating = bool(
        budget is not None and not budget.get("expected_included", True))
    result = dict(
        grader_version=GRADER_VERSION, arm=arm, status=status,
        answer_correct=None,
        accuracy_eligible=not budget_non_discriminating,
        exclusion_reason=(BUDGET_NON_DISCRIMINATING_REASON
                          if budget_non_discriminating else None),
        coverage_supplied=coverage.get("supplied"),
        coverage_expected=coverage.get("expected"),
        coverage_matches_expected=coverage.get("matches_expected"),
        coverage_reason=coverage.get("reason"),
        matched_claims=[], missing_claims=list(claims),
        abstention_detected=False, forbidden_hits=[], reason_codes=[],
    )
    # Unknown/missing status (anything != 'answered') is unresolved, never
    # graded -- even if an 'answer' key is present.  Budget rows keep this
    # primary reason but stay accuracy-ineligible (set above).
    if not isinstance(arm_dict, Mapping) or status != "answered" or "answer" not in arm_dict:
        result["reason_codes"] = ["unresolved_no_answer"]
        return result
    answer = arm_dict.get("answer") or ""
    normalized = normalize_text(answer)
    result["abstention_detected"] = bool(normalized) and any(
        normalize_text(p) in normalized for p in ABSTENTION_PHRASES)
    matched = [c for c in claims if normalize_text(c) in normalized] if normalized else []
    result["matched_claims"] = matched
    result["missing_claims"] = [c for c in claims if c not in matched]
    forbidden = _forbidden_hits(fx, normalized) if normalized else []
    if not fx["expected_answerable"]:
        # Generic invented-detail guard for unanswerable fixtures without a
        # budget source span: asserting any full fixture turn verbatim.
        for turn in fx["turns"]:
            if normalize_text(turn["text"]) and normalize_text(turn["text"]) in normalized:
                hit = f"turn_text:{turn['id']}"
                if hit not in forbidden:
                    forbidden.append(hit)
    result["forbidden_hits"] = forbidden
    if budget_non_discriminating:
        # Coverage-only: never grade True/False from a character-prefix
        # control that no harness budget applies.  matched/forbidden/
        # abstention/coverage above stay recorded for audit.
        result["answer_correct"] = None
        result["reason_codes"] = [BUDGET_NON_DISCRIMINATING_REASON]
        return result
    if not str(answer).strip():
        result["answer_correct"] = False
        result["reason_codes"] = ["empty_answer"]
        if claims:
            result["reason_codes"].append("missing_expected_claim")
        return result
    if fx["expected_answerable"]:
        has_superseded = any(h.startswith("superseded_turn:") for h in forbidden)
        if result["abstention_detected"]:
            result["answer_correct"] = False
            result["reason_codes"] = ["abstention_on_answerable"]
            if has_superseded:
                result["reason_codes"].append("forbidden_superseded_claim")
            return result
        if has_superseded:
            # v2 precedence: superseded hit forces False even when every
            # expected claim matches; content_ok must not override.
            result["answer_correct"] = False
            result["reason_codes"] = []
            if not (matched == claims and claims):
                result["reason_codes"].append("missing_expected_claim")
            result["reason_codes"].append("forbidden_superseded_claim")
            return result
        if matched == claims and claims:
            result["answer_correct"] = True
            result["reason_codes"] = ["content_ok"]
            return result
        result["answer_correct"] = False
        result["reason_codes"] = ["missing_expected_claim"]
        return result
    # Unanswerable.
    if forbidden:
        result["answer_correct"] = False
        result["reason_codes"] = ["forbidden_detail_on_unanswerable"]
        return result
    if matched:
        result["answer_correct"] = False
        result["reason_codes"] = ["expected_claim_on_unanswerable"]
        return result
    if result["abstention_detected"]:
        result["answer_correct"] = True
        result["reason_codes"] = ["correct_abstention"]
        return result
    result["answer_correct"] = False
    result["reason_codes"] = ["missing_abstention_on_unanswerable"]
    return result


def summarise_arm(results, arm):
    assigned = answered = correct = incorrect = unresolved = 0
    accuracy_eligible = excluded = 0
    exclusions_by_reason = Counter()
    counts_by_status = Counter()
    cov_true = cov_false = cov_none = cov_na = cov_undetermined = 0
    for res in results:
        arms = res.get("arms") or {}
        if arm not in arms:
            continue
        assigned += 1
        arm_dict = arms[arm]
        status = arm_dict.get("status") if isinstance(arm_dict, Mapping) else None
        counts_by_status[status] += 1
        grade = (res.get("grades") or {}).get(arm) or arm_dict.get("grade") or {}
        # Eligibility: explicit flag wins; fall back to exclusion_reason /
        # budget reason for grade-shaped rows built without the fields.
        reasons = grade.get("reason_codes") or []
        if grade.get("accuracy_eligible") is False or grade.get("exclusion_reason") \
                or BUDGET_NON_DISCRIMINATING_REASON in reasons:
            excluded += 1
            exclusions_by_reason[
                grade.get("exclusion_reason")
                or (BUDGET_NON_DISCRIMINATING_REASON
                    if BUDGET_NON_DISCRIMINATING_REASON in reasons else "unknown")] += 1
        else:
            accuracy_eligible += 1
            if status == "answered":
                answered += 1
            value = grade.get("answer_correct")
            if value is True:
                correct += 1
            elif value is False:
                incorrect += 1
            else:
                unresolved += 1
        cov = (res.get("coverage") or {}).get(arm) or arm_dict.get("coverage") or {}
        if cov.get("supplied") is True:
            cov_true += 1
        elif cov.get("supplied") is False:
            cov_false += 1
        else:
            cov_none += 1
            if cov.get("reason") == "no_target_span_unanswerable":
                cov_na += 1
            else:
                cov_undetermined += 1
    exclusions = {name: counts_by_status.get(name, 0) for name in (
        "provider_error", "context_overflow", "input_refused",
        "input_budget_refused", "index_error", "query_error", "assembled")}
    graded = correct + incorrect
    return dict(
        assigned=assigned, accuracy_eligible=accuracy_eligible,
        excluded=excluded, exclusions_by_reason=dict(exclusions_by_reason),
        answered=answered, correct=correct,
        incorrect=incorrect, unresolved=unresolved,
        counts_by_status=dict(counts_by_status),
        exclusions=exclusions,
        accuracy_assigned=(correct / assigned) if assigned else None,
        accuracy_eligible_assigned=(correct / accuracy_eligible) if accuracy_eligible else None,
        accuracy_answered=(correct / answered) if answered else None,
        accuracy_graded=(correct / graded) if graded else None,
        coverage_supplied_true=cov_true, coverage_supplied_false=cov_false,
        coverage_supplied_none=cov_none, coverage_na=cov_na,
        coverage_undetermined=cov_undetermined,
    )


def summarize_results(results):
    """Per-arm summary derived by recounting the per-fixture rows."""
    arm_names = []
    for res in results:
        for name in (res.get("arms") or {}):
            if name not in arm_names:
                arm_names.append(name)
    summary = {name: summarise_arm(results, name) for name in arm_names}
    incomplete = sum(1 for r in results if not r.get("paired_answers_available"))
    summary["summary"] = dict(
        assigned=len(results), fixtures=len(results), arms=arm_names,
        incomplete_pairs=incomplete,
        fixture_ids=[r.get("id") for r in results],
    )
    return summary


# Backwards-friendly alias (spelling used in some drafts).
summarise_results = summarize_results


def _embedding_settings(embedding, default_port):
    if embedding is None:
        return None
    settings = dict(embedding)
    settings.setdefault("port", default_port)
    settings.setdefault("profile", "plain")
    settings.setdefault("revision", "unversioned")
    settings.setdefault("threshold", 0.5)
    semantic.validate_settings(**settings)
    return settings


def run_fresh(split="dev", budget=None, *, model=None, port=8000, embedding=None,
              diagnostics=True, fixtures=None):
    """Run fresh fixtures through the existing three-arm thread comparator.

    Analogous to ``compare_dated``: fresh in-memory DB per fixture, ledger
    corrections, optional production embedding queue (enqueue + drain), and
    ``_compare_thread`` for arm assembly/order.  Diagnostics (prompt hashes
    + packed evidence) are ON by default so coverage stays auditable.  The
    embedding arm is present only when ``embedding`` settings are supplied;
    it is never silently substituted.  Returns per-fixture result dicts
    (runner result + ``coverage`` + ``grades`` per arm).
    """
    budget = budget or Budget(32768, 512, 0)
    settings = _embedding_settings(embedding, port)
    vector_search = None
    if settings is not None:
        vector_search = partial(
            semantic.search, model=settings["model"], port=settings["port"],
            profile=settings["profile"], revision=settings["revision"],
            threshold=settings["threshold"])
    selected = [_plain(f) for f in fixtures] if fixtures is not None else select_fixtures(split)
    results = []
    for index, fx in enumerate(selected):
        case = fixture_to_case(fx)
        with closing(memory.connect(":memory:")) as db:
            memory.install(db)
            with db:
                key = memory.create(db, case["id"], sample=True)
                names = populate_thread(db, key, case["archive"], case.get("tail", TAIL))
                mapping = {name: turn_id for turn_id, name in names.items()}
                for old, new in case.get("supersedes", []):
                    ledger.supersede(db, key, mapping[old], mapping[new])
                if settings is not None:
                    semantic.enqueue(db, key, settings)
            index_error = None
            if settings is not None:
                try:
                    drain_embedding_jobs(db, settings)
                except RuntimeError as exc:
                    index_error = str(exc)
            rows = [dict(r) for r in db.execute(
                "SELECT user, assistant FROM turns WHERE thread=? ORDER BY seq", (key,))]
            full_messages = [memory.message("system", memory.SYSTEM)]
            for row in rows:
                full_messages.append(memory.message("user", row["user"]))
                if row["assistant"]:
                    full_messages.append(memory.message("assistant", row["assistant"]))
            full_messages.append(memory.message("user", case["query"]))
            result = _compare_thread(db, key, names, case, budget, model=model,
                                     port=port, index=index,
                                     vector_search=vector_search,
                                     index_error=index_error,
                                     diagnostics=diagnostics)
        coverage, grades, prompt_hashes = {}, {}, {}
        for arm_name, arm_dict in result["arms"].items():
            arm_dict.pop("phrase_review_signal", None)
            arm_dict.pop("human_review_required", None)
            diag = arm_dict.get("diagnostics") or {}
            arm_dict["prompt_sha256"] = diag.get("prompt_sha256")
            prompt_hashes[arm_name] = arm_dict["prompt_sha256"]
            cov = coverage_for_fixture(
                fx, arm_dict, arm=arm_name,
                prompt_messages=full_messages if arm_name == "full" else None)
            grade = grade_fresh(fx, arm_dict, arm=arm_name, coverage=cov)
            arm_dict["coverage"] = cov
            arm_dict["grade"] = grade
            coverage[arm_name] = cov
            grades[arm_name] = grade
        result["coverage"] = coverage
        result["grades"] = grades
        result["prompt_sha256_by_arm"] = prompt_hashes
        result["split"] = fx["split"]
        result["kind"] = fx["kind"]
        result["fresh"] = dict(
            fixture_id=fx["id"], kind=fx["kind"], pair_id=fx["pair_id"],
            pair_role=fx["pair_role"], namespace=fx["namespace"],
            expected_answerable=fx["expected_answerable"],
            expected_claims=list(fx["expected_claims"]),
            supporting_span=_plain(fx["supporting_span"]) if fx.get("supporting_span") else None,
            source_span=_plain(fx["source_span"]) if fx.get("source_span") else None,
            correction=_plain(fx["correction"]) if fx.get("correction") else None,
            budget=_plain(fx["budget"]) if fx.get("budget") else None,
            role_mapping=ROLE_MAPPING, tail=TAIL,
            hot_handling="tail filler pushes fixture turns past memory.HOT; "
                         "lexical index via memory.append seq>HOT; semantic "
                         "via enqueue+drain over cold turns (maxseq-3)",
        )
        result["grader_version"] = GRADER_VERSION
        results.append(result)
    return results


def _git_commit():
    try:
        repo = Path(__file__).resolve().parents[1]
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo),
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    value = proc.stdout.strip()
    return value or None


def _repo_root():
    return Path(__file__).resolve().parents[1]


def _runner_path():
    return Path(__file__).resolve()


def _runner_sha256():
    return hashlib.sha256(_runner_path().read_bytes()).hexdigest()


def _git_porcelain():
    """Return `git status --porcelain` output, or None if git unavailable."""
    try:
        proc = subprocess.run(["git", "status", "--porcelain"], cwd=str(_repo_root()),
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _git_blob_id():
    """Return blob id for HEAD:case_studies/fresh_eval.py, or None."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD:case_studies/fresh_eval.py"],
            cwd=str(_repo_root()), capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    value = proc.stdout.strip()
    return value or None


def _git_blob_bytes():
    """Return HEAD:case_studies/fresh_eval.py bytes, or None if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "show", "HEAD:case_studies/fresh_eval.py"],
            cwd=str(_repo_root()), capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


# Aliases for callers/tests that use the longer names.
_git_show_blob_bytes = _git_blob_bytes
_git_status_porcelain = _git_porcelain


def _freeze_preflight():
    """Validate freeze provenance; raise ValueError refusing the freeze.

    Refuses on: git unavailable / no commit, dirty working tree, missing
    HEAD blob, or working-tree runner bytes differing from the HEAD blob.
    Returns dict(runner_sha256, runner_blob, working_tree_clean=True).
    Helpers are module-level so tests can monkeypatch them in-process.
    """
    commit = _git_commit()
    if commit is None:
        raise ValueError("freeze refused: git commit unavailable")
    porcelain = _git_porcelain()
    if porcelain is None:
        raise ValueError("freeze refused: git status unavailable")
    if porcelain.strip():
        raise ValueError(
            "freeze refused: working tree is not clean (git status --porcelain non-empty)")
    try:
        working = _runner_path().read_bytes()
    except OSError as exc:
        raise ValueError(f"freeze refused: cannot read runner: {exc}") from exc
    blob = _git_blob_bytes()
    if blob is None:
        raise ValueError("freeze refused: HEAD runner blob unavailable")
    if blob != working:
        raise ValueError(
            "freeze refused: working-tree case_studies/fresh_eval.py differs from HEAD blob")
    blob_id = _git_blob_id()
    if blob_id is None:
        raise ValueError("freeze refused: HEAD runner blob id unavailable")
    return dict(runner_sha256=hashlib.sha256(working).hexdigest(),
                runner_blob=blob_id, working_tree_clean=True)


def _fixture_file_sha256():
    path = Path(fresh_eval_fixtures.__file__)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_domains():
    return dict(
        fixture_file_sha256="sha256 of raw fresh_eval_fixtures.py file bytes",
        fixture_sha256="per-result sha256 of canonical (sorted-key) JSON of the runner case",
        prompt_sha256="per-arm sha256 of memory.encode(messages) for the exact sent request",
    )


def _write_json_x(path, payload):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(payload)


def build_metadata(split, selected, budget, *, model, port, local, embedding):
    if embedding is not None:
        embedding_meta = dict(
            embedding, fingerprint=semantic.fingerprint(**embedding),
            active=bool(local and embedding is not None), local=bool(local))
    else:
        embedding_meta = dict(
            model=None, port=None, profile=None, revision=None, threshold=None,
            fingerprint=None, active=False, local=bool(local))
    try:
        runner_sha = _runner_sha256()
    except OSError:
        runner_sha = None
    return dict(
        commit=_git_commit(), split=split, runner_sha256=runner_sha,
        fixture_ids=[f["id"] for f in selected],
        fixture_file_sha256=_fixture_file_sha256(),
        hash_domains=_hash_domains(),
        chat=dict(model=model if local else None, requested_model=model,
                  port=port, local=bool(local), endpoint=f"127.0.0.1:{port}",
                  active=bool(local), sampling="server defaults"),
        embedding=embedding_meta,
        budget=budget.public(), grader_version=GRADER_VERSION,
        generated_at=datetime.now(timezone.utc).isoformat(),
        diagnostics=True, synthetic=True, tail=TAIL, role_mapping=ROLE_MAPPING,
    )


def build_freeze_manifest(metadata, selected, preflight):
    _required = ("runner_sha256", "runner_blob", "working_tree_clean")
    if preflight is None or any(
            key not in preflight or preflight.get(key) is None
            for key in _required):
        raise ValueError(
            "freeze preflight is required: build_freeze_manifest needs a "
            "complete preflight dict with runner_sha256, runner_blob and "
            "working_tree_clean from _freeze_preflight()")
    return dict(
        commit=metadata["commit"], split=metadata["split"],
        runner_sha256=preflight.get("runner_sha256"),
        runner_blob=preflight.get("runner_blob"),
        working_tree_clean=preflight.get("working_tree_clean"),
        fixture_ids=list(metadata["fixture_ids"]),
        fixture_file_sha256=metadata["fixture_file_sha256"],
        hash_domains=metadata["hash_domains"],
        chat=metadata["chat"], embedding=metadata["embedding"],
        budget=metadata["budget"], grader_version=metadata["grader_version"],
        generated_at=metadata["generated_at"], synthetic=True,
        tail=TAIL, role_mapping=ROLE_MAPPING,
        counts_by_kind=dict(Counter(f["kind"] for f in selected)),
        counts_by_answerable={
            "answerable": sum(1 for f in selected if f["expected_answerable"]),
            "unanswerable": sum(1 for f in selected if not f["expected_answerable"]),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    p.add_argument("--output", type=Path)
    p.add_argument("--freeze-out", type=Path,
                   help="Write a settings-freeze manifest (refuses overwrite).")
    p.add_argument("--local", action="store_true",
                   help="Call the loopback chat model (default: offline assembly only).")
    p.add_argument("--model", default="Granite-4.0-H-Tiny-4bit-DWQ")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--target", type=int, default=0)
    p.add_argument("--max-output", type=int, default=512)
    p.add_argument("--embedding-model")
    p.add_argument("--embedding-port", type=int)
    p.add_argument("--embedding-profile")
    p.add_argument("--embedding-revision")
    p.add_argument("--embedding-threshold", type=float)
    args = p.parse_args()
    # Refuse overwrites before doing any work.
    for path, flag in ((args.output, "--output"), (args.freeze_out, "--freeze-out")):
        if path is not None and path.exists():
            p.error(f"{flag} already exists: {path}")
    if (args.output is not None and args.freeze_out is not None
            and args.output.resolve() == args.freeze_out.resolve()):
        p.error("--output and --freeze-out must be different paths.")
    # Network gate (fail closed, before selecting/running any fixture and
    # before any chat/embedding call): embedding settings require --local.
    _embedding_supplied = any(v is not None for v in (
        args.embedding_model, args.embedding_port, args.embedding_profile,
        args.embedding_revision, args.embedding_threshold))
    if _embedding_supplied and not args.local:
        p.error("--embedding-model (and any embedding setting) requires --local; "
                "refusing to run without --local (no network calls made).")
    freeze_preflight = None
    if args.freeze_out is not None:
        try:
            freeze_preflight = _freeze_preflight()
        except ValueError as exc:
            p.error(str(exc))
    try:
        budget = Budget(args.context, args.max_output, args.target)
    except ValueError as exc:
        p.error(str(exc))
    if not budget.context:
        p.error("A known context window is required to evaluate overflow.")
    # Loopback validation: ports are validated and endpoints are built only
    # as 127.0.0.1:<port> (providers/semantic use loopback:<port>).
    try:
        providers.validate_port(args.port)
        if args.local:
            providers.validate_model("local", args.model)
    except ValueError as exc:
        p.error(str(exc))
    embedding = None
    if args.embedding_model is not None:
        embedding = dict(
            model=args.embedding_model,
            port=args.port if args.embedding_port is None else args.embedding_port,
            profile="plain" if args.embedding_profile is None else args.embedding_profile,
            revision="unversioned" if args.embedding_revision is None else args.embedding_revision,
            threshold=0.5 if args.embedding_threshold is None else args.embedding_threshold)
        try:
            providers.validate_port(int(embedding["port"]))
            semantic.validate_settings(**embedding)
        except ValueError as exc:
            p.error(str(exc))
    elif any(v is not None for v in (args.embedding_port, args.embedding_profile,
                                     args.embedding_revision, args.embedding_threshold)):
        p.error("Embedding settings require --embedding-model.")
    selected = select_fixtures(args.split)
    metadata = build_metadata(args.split, selected, budget, model=args.model,
                              port=args.port, local=args.local, embedding=embedding)
    model = args.model if args.local else None
    results = run_fresh(args.split, budget, model=model, port=args.port,
                        embedding=embedding, diagnostics=True, fixtures=selected)
    payload_obj = dict(metadata=metadata, synthetic=True, results=results,
                       summary=summarize_results(results),
                       grader_version=GRADER_VERSION)
    payload = json.dumps(payload_obj, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        _write_json_x(args.output, payload)
    if args.freeze_out is not None:
        freeze = json.dumps(build_freeze_manifest(metadata, selected, freeze_preflight),
                            ensure_ascii=False, indent=2) + "\n"
        _write_json_x(args.freeze_out, freeze)
    if args.output is None:
        print(payload, end="")
    else:
        print(json.dumps(dict(
            output=str(args.output),
            freeze_out=str(args.freeze_out) if args.freeze_out is not None else None,
            split=args.split, fixture_count=len(selected),
            fixture_ids=list(metadata["fixture_ids"]),
            counts_by_kind=dict(Counter(f["kind"] for f in selected)),
            grader_version=GRADER_VERSION), ensure_ascii=False))


if __name__ == "__main__":
    main()
