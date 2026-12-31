"""Reproducible dated-comparison report derived from frozen artifacts.

Reads a frozen run directory (manifest, sealed arm map, sealed responses,
locked blind grades, sensitivity grades) and derives every headline number:
per-arm correct counts, paired 2x2 tables with exact McNemar p-values,
category buckets, cross-arm agreement, provider-reported vs estimated
tokens, latency, and sensitivity (key-defect regrade) effects.

Nothing is hard-coded from a prior report: counts, denominators and
hashes are recomputed from the artifacts and validated for internal
consistency. Any inconsistency raises :class:`DatedReportError` so the
CLI fails visibly instead of printing a plausible-looking summary.

Hash domains are labelled explicitly. In the frozen run the embedded
``manifest`` / ``arm_map`` hashes in ``unsealed-results.json`` are
canonical-JSON SHA-256 (NFC, sorted keys, compact separators), while
``primary`` / ``sensitivity`` match raw-file SHA-256 (for the primary
file the two happen to coincide). This module reports, per embedded
hash, both the raw-file and canonical-JSON digests and labels which
domain it matches; it never asserts a mismatch on raw bytes alone.

Sealed *prompt* hashes use a third, distinct domain: the frozen
producer computed ``prompt_sha256 = sha256(memory.encode(messages))``
where ``flicker_chat.memory.encode`` is
``json.dumps(v, ensure_ascii=False, separators=(',', ':')).encode()``
(no ``sort_keys``, no NFC normalisation) over messages normalised via
``memory.message(role, content)`` -- i.e. ``{"role": ..., "content":
...}`` dicts rebuilt in that key order. The raw message dicts as
loaded from ``sealed-requests.json`` must NOT be hashed directly: that
file was itself written in canonical (sorted-key) JSON, so loaded
dicts iterate ``content`` before ``role`` and hash differently
(verified on the frozen run: raw-loaded hashing matches 0/123 sealed
requests, role-first normalisation matches 123/123 against both the
declared ``expected_sha256`` and the manifest ``prompt_sha256``).
``build_report`` therefore recomputes every sealed prompt hash from
the actual messages under this producer domain and requires it to
equal both declared and manifest hashes. That recompute is
unconditional: sealed requests are required (``build_report`` raises
:class:`DatedReportError` when ``requests`` is ``None``, and
``load_report`` requires ``sealed-requests.json`` to exist), so no
path exits successfully without validating prompt content. Every
sealed message must have exactly the shape ``{role: non-empty str,
content: str}`` (no extra or missing keys); messages that cannot be
UTF-8 encoded under the producer domain (e.g. lone surrogates) likewise
fail closed with a contextual :class:`DatedReportError`.

CLI:
    python -m case_studies.dated_report <frozen-dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import unicodedata
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import NoReturn

ARMS = ("full", "harness", "embedding")
PAIRS = (("full", "harness"), ("full", "embedding"), ("harness", "embedding"))
OUTCOMES = (
    "correct", "incorrect", "harness_budget_refusal", "context_overflow",
    "provider_failure", "harness_error", "missing_or_not_run",
)
BINARY = ("correct", "incorrect")

MANIFEST_KEYS = {
    "budget", "cases", "chat", "commit", "comparison_sha256", "corpus",
    "corpus_scope", "corpus_sha256", "embedding", "excluded", "normalization",
    "scoring",
}
CASE_KEYS = {
    "id", "category", "answerability", "split", "thread", "question",
    "sources", "arms",
}
HASH_FILES = {
    "manifest": "frozen-manifest.json",
    "arm_map": "sealed-arm-map.json",
    "primary": "locked-blind-grades.json",
    "sensitivity": "sensitivity-grades.json",
}


class DatedReportError(ValueError):
    """Raised when frozen artifacts are internally inconsistent."""


def _fail(message) -> NoReturn:
    raise DatedReportError(message)


def canonical_sha256(value) -> str:
    text = unicodedata.normalize(
        "NFC", json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")))
    return hashlib.sha256(text.encode()).hexdigest()


def raw_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_sha256(messages) -> str:
    """SHA-256 of sealed messages under the frozen producer domain.

    This is the *prompt-hash* domain, distinct from both the raw-file
    and canonical-JSON domains above: ``sha256(memory.encode(msgs))``
    with ``memory.encode(v) = json.dumps(v, ensure_ascii=False,
    separators=(',', ':')).encode()`` (replicated here rather than
    imported so this tool stays dependency-light; no ``sort_keys``,
    no NFC). Messages are first normalised via
    ``memory.message(role, content)`` -- rebuilt as
    ``{"role": ..., "content": ...}`` in that order -- because the
    sealed-requests file on disk is canonical sorted-key JSON, so raw
    loaded dicts iterate ``content`` before ``role`` and would hash
    to a different (wrong) digest. The allowed message shape is
    exactly ``{role: non-empty str, content: str}`` -- a mapping with
    no extra or missing keys, a non-empty string ``role`` and a string
    ``content``. Callers must validate that shape first
    (``build_report`` does); this helper assumes each message is such
    a mapping. Note the producer encoding itself can fail: a lone
    surrogate in ``role``/``content`` raises ``UnicodeEncodeError``
    from ``.encode()``. ``build_report`` catches that specifically
    and re-raises a contextual :class:`DatedReportError`; direct
    callers of this helper must handle it themselves.
    """
    normalized = [{"role": m["role"], "content": m["content"]}
                  for m in messages]
    encoded = json.dumps(normalized, ensure_ascii=False,
                         separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _short_hash(value) -> str:
    if isinstance(value, str) and value:
        return value[:12] + "…"
    return repr(value)


def _hex64(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value.lower()))


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# ---------------------------------------------------------------- validation

def _validate_manifest(manifest):
    if not isinstance(manifest, dict):
        _fail("manifest: expected a JSON object")
    missing = MANIFEST_KEYS - set(manifest)
    if missing:
        _fail(f"manifest: missing keys {sorted(missing)}")
    cases = manifest["cases"]
    if not isinstance(cases, list) or not cases:
        _fail("manifest: cases must be a non-empty list")
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            _fail(f"manifest: case is not a JSON object: {case!r}")
        cid = case.get("id", "<unknown>")
        missing = CASE_KEYS - set(case)
        if missing:
            _fail(f"case {cid}: missing keys {sorted(missing)}")
        if not isinstance(cid, str) or not cid:
            _fail(f"manifest: case id must be a non-empty string: {cid!r}")
        if cid in seen:
            _fail(f"manifest: duplicate case id {cid!r}")
        seen.add(cid)
        _validate_case(case)
    excluded = manifest["excluded"]
    if not isinstance(excluded, list):
        _fail("manifest: excluded must be a list")
    ex_ids = []
    for entry in excluded:
        if not isinstance(entry, dict):
            _fail(f"manifest: excluded entry is not a JSON object: {entry!r}")
        for key in ("id", "split", "reason"):
            if key not in entry:
                _fail(f"manifest excluded entry missing {key}: {entry!r}")
        if entry["split"] != "calibration":
            _fail(f"manifest excluded {entry['id']!r}: split "
                  f"{entry['split']!r} is not 'calibration'")
        if not isinstance(entry["id"], str):
            _fail(f"manifest: excluded id must be a string: {entry['id']!r}")
        ex_ids.append(entry["id"])
    if len(ex_ids) != len(set(ex_ids)):
        _fail("manifest: duplicate excluded ids")
    overlap = set(ex_ids) & seen
    if overlap:
        _fail(f"manifest: excluded ids overlap locked cases {sorted(overlap)}")
    return cases, excluded


def _validate_case(case):
    if not isinstance(case, dict):
        _fail(f"case is not a JSON object: {case!r}")
    cid = case["id"]
    for field in ("id", "category", "split", "thread"):
        if not isinstance(case.get(field), str) or not case[field]:
            _fail(f"case {cid}: {field!r} must be a non-empty string")
    arms = case["arms"]
    if not isinstance(arms, dict):
        _fail(f"case {cid}: arms must be a JSON object")
    if set(arms) != set(ARMS):
        _fail(f"case {cid}: arms {sorted(arms)} != {sorted(ARMS)}")
    sources = case["sources"]
    if not isinstance(sources, list) or not sources:
        _fail(f"case {cid}: sources must be a non-empty list")
    by_seq_role = {}
    seqs = set()
    for src in sources:
        if not isinstance(src, dict):
            _fail(f"case {cid}: source is not a JSON object: {src!r}")
        for key in ("seq", "role", "start", "end", "text", "text_sha256"):
            if key not in src:
                _fail(f"case {cid}: source missing {key}: seq={src.get('seq')}")
        if not isinstance(src["text"], str):
            _fail(f"case {cid}: source seq={src['seq']} role={src['role']} "
                  f"text must be a string")
        if not _is_int(src["seq"]) or not isinstance(src["role"], str):
            _fail(f"case {cid}: source seq must be an integer and role a string")
        if not (_is_int(src["start"]) and _is_int(src["end"])
                and 0 <= src["start"] < src["end"] <= len(src["text"])):
            _fail(f"case {cid}: source seq={src['seq']} role={src['role']} "
                  f"coords [{src['start']}:{src['end']}] outside text "
                  f"length {len(src['text'])}")
        digest = hashlib.sha256(src["text"].encode()).hexdigest()
        if digest != src["text_sha256"]:
            _fail(f"case {cid}: source seq={src['seq']} text_sha256 mismatch")
        key = (src["seq"], src["role"])
        if key in by_seq_role:
            _fail(f"case {cid}: duplicate source (seq,role) {key}")
        by_seq_role[key] = src
        seqs.add(src["seq"])
    for arm, spec in arms.items():
        if not isinstance(spec, dict):
            _fail(f"case {cid} arm {arm}: arm spec is not a JSON object")
        for key in ("citations_requested", "prompt_sha256", "supplied_turns",
                    "packed_evidence"):
            if key not in spec:
                _fail(f"case {cid} arm {arm}: missing {key}")
        if not _hex64(spec["prompt_sha256"]):
            _fail(f"case {cid} arm {arm}: prompt_sha256 is not a SHA-256 hex digest")
        if not isinstance(spec["supplied_turns"], (list, tuple)):
            _fail(f"case {cid} arm {arm}: supplied_turns must be a list")
        if any(not _is_int(v) for v in spec["supplied_turns"]):
            _fail(f"case {cid} arm {arm}: supplied_turns must contain integers")
        if not set(spec["supplied_turns"]) <= seqs:
            _fail(f"case {cid} arm {arm}: supplied_turns "
                  f"{spec['supplied_turns']} outside source seqs {sorted(seqs)}")
        if not isinstance(spec["packed_evidence"], (list, tuple)):
            _fail(f"case {cid} arm {arm}: packed_evidence must be a list")
        for packed in spec["packed_evidence"]:
            if not isinstance(packed, dict):
                _fail(f"case {cid} arm {arm}: packed_evidence entry is not "
                      f"a JSON object: {packed!r}")
            for key in ("seq", "role", "start", "end", "source_hash"):
                if key not in packed:
                    _fail(f"case {cid} arm {arm}: packed_evidence seq="
                          f"{packed.get('seq')} role={packed.get('role')} "
                          f"missing {key}")
            if not _is_int(packed["seq"]) or not isinstance(packed["role"], str):
                _fail(f"case {cid} arm {arm}: packed_evidence seq must be "
                      f"an integer and role a string")
            src = by_seq_role.get((packed.get("seq"), packed.get("role")))
            if src is None:
                _fail(f"case {cid} arm {arm}: packed_evidence seq="
                      f"{packed.get('seq')} role={packed.get('role')} has no source")
            if packed.get("source_hash") != src["text_sha256"]:
                _fail(f"case {cid} arm {arm}: packed_evidence seq="
                      f"{packed['seq']} source_hash does not match source")
            if not (_is_int(packed["start"]) and _is_int(packed["end"])):
                _fail(f"case {cid} arm {arm}: packed_evidence seq="
                      f"{packed['seq']} coords must be integers")
            if not (0 <= packed["start"] < packed["end"] <= len(src["text"])):
                _fail(f"case {cid} arm {arm}: packed_evidence seq="
                      f"{packed['seq']} coords [{packed['start']}:"
                      f"{packed['end']}] outside source text length {len(src['text'])}")


def _validate_arm_map(arm_map, case_ids):
    if not isinstance(arm_map, dict) or not isinstance(arm_map.get("assignments"), dict):
        _fail("arm_map: expected object with an 'assignments' dict")
    assignments = arm_map["assignments"]
    slots = {}
    for bid, entry in assignments.items():
        if not isinstance(entry, dict):
            _fail(f"arm_map {bid!r}: entry is not a JSON object: {entry!r}")
        if set(entry) < {"case", "arm"}:
            _fail(f"arm_map {bid!r}: missing case/arm")
        cid, arm = entry["case"], entry["arm"]
        if not isinstance(cid, str) or not isinstance(arm, str):
            _fail(f"arm_map {bid!r}: case/arm must be strings")
        if cid not in case_ids:
            _fail(f"arm_map {bid!r}: unknown case {cid!r}")
        if arm not in ARMS:
            _fail(f"arm_map {bid!r}: unknown arm {arm!r}")
        if "/" in bid and bid.rsplit("/", 1)[0] != cid:
            _fail(f"arm_map {bid!r}: blinding id prefix does not match case {cid!r}")
        slot = (cid, arm)
        if slot in slots:
            _fail(f"arm_map: case {cid} arm {arm} assigned twice "
                  f"({slots[slot]!r}, {bid!r})")
        slots[slot] = bid
    expected = {(cid, arm) for cid in case_ids for arm in ARMS}
    if set(slots) != expected:
        missing = sorted(expected - set(slots))
        extra = sorted(set(slots) - expected)
        _fail(f"arm_map incomplete: missing {missing} extra {extra}")
    return assignments, slots


def _index_by_id(rows, what):
    if not isinstance(rows, (list, tuple)):
        _fail(f"{what}: expected a list of rows")
    out = {}
    for row in rows:
        if not isinstance(row, dict):
            _fail(f"{what}: row is not a JSON object: {row!r}")
        rid = row.get("id")
        if rid is None:
            _fail(f"{what}: row without id: {row!r}")
        if not isinstance(rid, str):
            _fail(f"{what}: row id is not a string: {row!r}")
        if rid in out:
            _fail(f"{what}: duplicate id {rid!r}")
        out[rid] = row
    return out


# ------------------------------------------------------------------ summary

def _paired(outcomes, left, right):
    table = Counter(
        (a == "correct", b == "correct")
        for a, b in zip(outcomes[left], outcomes[right], strict=True)
        if a in BINARY and b in BINARY)
    both, left_only = table[True, True], table[True, False]
    right_only, neither = table[False, True], table[False, False]
    n = sum(table.values())
    d = left_only + right_only
    if n == 0:
        # No binary pair at all: the exact test is undefined (historical).
        p_value = None
    elif d == 0:
        # Discordant count is zero but pairs exist: exact p is 1.0
        # (historical `float(p) if n else None` behaviour).
        p_value = 1.0
    else:
        p = min(Fraction(1), Fraction(
            2 * sum(comb(d, k) for k in range(min(left_only, right_only) + 1)),
            2 ** d))
        p_value = float(p)
    return {
        "left": left, "right": right, "n": n,
        "left_correct": both + left_only, "right_correct": both + right_only,
        "both_correct": both, "left_only": left_only,
        "right_only": right_only, "neither_correct": neither,
        "exact_mcnemar_p": p_value,
        "excluded_from_pair": len(outcomes[left]) - n,
    }


def _summarize(case_ids, outcomes):
    return {
        "all_case_n": len(case_ids),
        "all_case": {arm: {key: outcomes[arm].count(key) for key in OUTCOMES}
                     for arm in ARMS},
        "paired": [_paired(outcomes, left, right) for left, right in PAIRS],
    }


def _hash_domains(unsealed, file_hashes):
    report = {}
    if unsealed is not None and not isinstance(unsealed, dict):
        _fail("unsealed: expected a JSON object")
    embedded_all = (unsealed or {}).get("hashes") or {}
    if not isinstance(embedded_all, dict):
        _fail("unsealed hashes: expected a JSON object")
    for key, filename in HASH_FILES.items():
        entry = {}
        fh = (file_hashes or {}).get(filename)
        if fh is not None and (not isinstance(fh, dict)
                               or "raw_sha256" not in fh
                               or "canonical_sha256" not in fh):
            _fail(f"hashes[{key!r}]: malformed file-hash entry for {filename}")
        if fh:
            entry["raw_file_sha256"] = fh["raw_sha256"]
            entry["canonical_json_sha256"] = fh["canonical_sha256"]
        embedded = embedded_all.get(key)
        if embedded is not None:
            entry["embedded"] = embedded
            if fh and embedded == fh["raw_sha256"] == fh["canonical_sha256"]:
                entry["domain"] = "both-raw-and-canonical-identical"
            elif fh and embedded == fh["canonical_sha256"]:
                entry["domain"] = "canonical-JSON"
            elif fh and embedded == fh["raw_sha256"]:
                entry["domain"] = "raw-file"
            elif fh:
                _fail(f"hashes[{key!r}]: embedded hash matches neither the "
                      f"raw-file SHA-256 nor the canonical-JSON SHA-256 of "
                      f"{filename} (embedded={embedded})")
            else:
                entry["domain"] = "uncompared"
        elif fh:
            entry["domain"] = "uncompared"
        report[key] = entry
    return report


def _resolve_derived_thread(key, by_thread):
    """Map an unsealed group key to a derived thread name.

    Exact thread names win. Historical unsealed groups use a short
    prefix (e.g. ``library`` for thread ``library-book``), so a unique
    first-segment match is accepted; anything else fails visibly.
    """
    if not isinstance(key, str):
        return None
    if key in by_thread:
        return key
    candidates = [t for t in by_thread
                  if t.split("-", 1)[0] == key or t.startswith(key + "-")]
    return candidates[0] if len(candidates) == 1 else None


def _compare_summary(embedded, derived, label):
    if not isinstance(embedded, dict):
        _fail(f"unsealed {label}: expected a summary object")
    if embedded.get("all_case_n") != derived["all_case_n"]:
        _fail(f"unsealed {label} all_case_n mismatch: "
              f"embedded={embedded.get('all_case_n')} "
              f"derived={derived['all_case_n']}")
    if embedded.get("all_case") != derived["all_case"]:
        _fail(f"unsealed {label} all_case mismatch")
    if "paired" in embedded:
        if not isinstance(embedded["paired"], list):
            _fail(f"unsealed {label} paired: expected a list")
        embedded_pairs = {}
        for entry in embedded["paired"]:
            if not isinstance(entry, dict):
                _fail(f"unsealed {label} paired: entry is not an object")
            if not isinstance(entry.get("left"), str) or not isinstance(entry.get("right"), str):
                _fail(f"unsealed {label} paired: entry left/right must be strings")
            pair_key = (entry["left"], entry["right"])
            if pair_key in embedded_pairs:
                _fail(f"unsealed {label} paired {pair_key} duplicated")
            embedded_pairs[pair_key] = entry
        for pair in derived["paired"]:
            emb = embedded_pairs.get((pair["left"], pair["right"]))
            if emb is None:
                _fail(f"unsealed {label} paired "
                      f"{pair['left']}/{pair['right']} missing")
            for field in ("n", "left_correct", "right_correct",
                          "both_correct", "left_only", "right_only",
                          "neither_correct", "exact_mcnemar_p"):
                if emb.get(field) != pair[field]:
                    _fail(f"unsealed {label} paired "
                          f"{pair['left']}/{pair['right']} {field} "
                          f"mismatch: embedded={emb.get(field)} "
                          f"derived={pair[field]}")
            # Historical entries may omit excluded_from_pair; when it is
            # present it must match exactly.
            if "excluded_from_pair" in emb and \
                    emb["excluded_from_pair"] != pair["excluded_from_pair"]:
                _fail(f"unsealed {label} paired "
                      f"{pair['left']}/{pair['right']} excluded_from_pair "
                      f"mismatch: embedded={emb['excluded_from_pair']} "
                      f"derived={pair['excluded_from_pair']}")


def _compare_affected(embedded, derived, label):
    if not isinstance(embedded, dict):
        _fail(f"unsealed {label}: expected an affected object")
    # Historical ``label_changes`` counts dimension changes (see the
    # frozen report_results.py); map it to the derived field of that name.
    optional = {"label_changes": "dimension_changes",
                "correct_label_changes": "correct_label_changes",
                "dimension_changes": "dimension_changes"}
    for arm in ARMS:
        emb = embedded.get(arm)
        if not isinstance(emb, dict):
            _fail(f"unsealed {label}[{arm}] missing or not an object")
        for field in ("regraded", "before_correct", "after_correct"):
            if emb.get(field) != derived[arm][field]:
                _fail(f"unsealed {label}[{arm}].{field} mismatch: "
                      f"embedded={emb.get(field)} "
                      f"derived={derived[arm][field]}")
        for emb_field, derived_field in optional.items():
            if emb_field in emb and emb[emb_field] != derived[arm][derived_field]:
                _fail(f"unsealed {label}[{arm}].{emb_field} mismatch: "
                      f"embedded={emb[emb_field]} "
                      f"derived={derived[arm][derived_field]}")


def _cross_check_unsealed(unsealed, report):
    if not unsealed:
        return
    if not isinstance(unsealed, dict):
        _fail("unsealed: expected a JSON object")
    primary = unsealed.get("primary")
    if primary is not None:
        _compare_summary(primary, report["primary"], "primary")
    by_cat = unsealed.get("by_category") or {}
    if not isinstance(by_cat, dict):
        _fail("unsealed by_category: expected a JSON object")
    for category, blob in by_cat.items():
        derived = report["by_category"].get(category)
        if derived is None:
            _fail(f"unsealed by_category {category!r} has no derived bucket")
        if not isinstance(blob, dict):
            _fail(f"unsealed by_category[{category!r}]: expected an object")
        emb_primary = blob.get("primary", blob)
        _compare_summary(emb_primary, derived,
                         f"by_category[{category!r}] primary")
    sens = unsealed.get("sensitivity")
    if sens is not None:
        if not isinstance(sens, dict):
            _fail("unsealed sensitivity: expected an object")
        derived_sens = report["sensitivity"]
        combined = sens.get("combined")
        if combined is not None:
            emb_combined = (combined.get("summary")
                            if isinstance(combined, dict)
                            and "summary" in combined else combined)
            _compare_summary(emb_combined, derived_sens["combined"],
                             "sensitivity combined")
        # Per-thread / per-group summaries, when present, must match the
        # derived summary that applies only that thread's group.
        group_summaries = {}
        for key, blob in sens.items():
            if key == "combined":
                continue
            if key == "by_thread":
                if not isinstance(blob, dict):
                    _fail("unsealed sensitivity.by_thread: expected an object")
                group_summaries.update(blob)
            else:
                group_summaries[key] = blob
        by_thread = derived_sens.get("by_thread") or {}
        resolved_group_threads = {}
        for key, blob in group_summaries.items():
            thread = _resolve_derived_thread(key, by_thread)
            if thread is None:
                _fail(f"unsealed sensitivity group {key!r} has no derived "
                      f"thread (derived threads: {sorted(by_thread)})")
            if thread in resolved_group_threads:
                _fail(f"unsealed sensitivity groups "
                      f"{resolved_group_threads[thread]!r} and {key!r} "
                      f"both resolve to thread {thread!r}")
            resolved_group_threads[thread] = key
            emb_summary = (blob.get("summary")
                           if isinstance(blob, dict) and "summary" in blob
                           else blob)
            _compare_summary(
                emb_summary, by_thread[thread]["summary"],
                f"sensitivity[{key}] (thread {thread})")
    affected = unsealed.get("sensitivity_affected")
    if affected:
        if not isinstance(affected, dict):
            _fail("unsealed sensitivity_affected: expected an object")
        by_thread = report["sensitivity"].get("by_thread") or {}
        # Per-thread breakdowns first: a compensating tamper that keeps
        # summed totals correct must still fail here.
        resolved_threads = set()
        for key, blob in affected.items():
            if key == "combined":
                combined_affected = report["sensitivity"].get(
                    "combined_affected") or {}
                if not combined_affected:
                    _fail("unsealed sensitivity_affected[combined] has no "
                          "derived combined breakdown")
                emb_combined = (blob.get("affected")
                                if isinstance(blob, dict)
                                and "affected" in blob else blob)
                _compare_affected(
                    emb_combined, combined_affected,
                    "sensitivity_affected[combined]")
                continue
            thread = _resolve_derived_thread(key, by_thread)
            if thread is None:
                _fail(f"unsealed sensitivity_affected group {key!r} has "
                      f"no derived thread (derived threads: "
                      f"{sorted(by_thread)})")
            if thread in resolved_threads:
                _fail(f"unsealed sensitivity_affected group {key!r} "
                      f"duplicates thread {thread!r}")
            resolved_threads.add(thread)
            emb_affected = (blob.get("affected")
                            if isinstance(blob, dict) and "affected" in blob
                            else blob)
            _compare_affected(
                emb_affected, by_thread[thread]["affected"],
                f"sensitivity_affected[{key}] (thread {thread})")
        # Summed totals across groups must also match the combined view
        # when every derived thread group is present.
        if ("combined" not in affected
                and resolved_threads == set(by_thread)
                and report["sensitivity"].get("combined_affected")):
            for arm in ARMS:
                totals = {field: sum(
                    g.get(arm, {}).get(field, 0)
                    if isinstance(g, dict) else 0
                    for g in affected.values())
                    for field in ("regraded", "before_correct",
                                  "after_correct")}
                derived = report["sensitivity"]["combined_affected"][arm]
                for field in totals:
                    if totals[field] != derived[field]:
                        _fail(f"unsealed sensitivity_affected[{arm}].{field} "
                              f"mismatch: embedded={totals[field]} "
                              f"derived={derived[field]}")


# -------------------------------------------------------------------- build

def build_report(manifest, arm_map, responses, locked, sensitivity=None,
                 requests=None, operational=None, unsealed=None,
                 file_hashes=None):
    """Derive the dated report from already-parsed artifact contents.

    ``requests`` (sealed requests) are required: passing ``None``
    raises :class:`DatedReportError`, because every sealed prompt
    hash must be recomputed and validated (see module docstring).
    Each sealed message must have exactly the shape
    ``{role: non-empty str, content: str}``. A message that cannot be
    UTF-8 encoded under the producer domain (e.g. a lone surrogate)
    also raises a contextual :class:`DatedReportError` naming the
    request, case and arm (with ``computed=unavailable``), never a
    raw ``UnicodeEncodeError``.
    """
    cases, excluded = _validate_manifest(manifest)
    case_ids = [c["id"] for c in cases]
    case_by_id = {c["id"]: c for c in cases}
    assignments, slots = _validate_arm_map(arm_map, set(case_ids))

    response_by_id = _index_by_id(responses, "responses")
    for bid, row in response_by_id.items():
        if "status" not in row or not isinstance(row.get("status"), str):
            _fail(f"response {bid!r}: missing or non-string 'status'")
    if set(response_by_id) != set(assignments):
        _fail("responses ids != arm_map assignment ids: "
              f"only-in-responses={sorted(set(response_by_id) - set(assignments))[:5]} "
              f"only-in-arm_map={sorted(set(assignments) - set(response_by_id))[:5]}")

    locked_by_id = _index_by_id(locked, "locked grades")
    answered = {bid for bid, r in response_by_id.items() if r["status"] == "answered"}
    if set(locked_by_id) != answered:
        _fail("locked grades coverage != answered responses: "
              f"locked-only={sorted(set(locked_by_id) - answered)[:5]} "
              f"answered-unlocked={sorted(answered - set(locked_by_id))[:5]}")
    for bid, grade in locked_by_id.items():
        if "unresolved" in grade and not isinstance(grade["unresolved"], bool):
            _fail(f"locked grade {bid!r}: 'unresolved' is not a boolean")
        if grade.get("unresolved"):
            _fail(f"locked grade {bid!r} is unresolved")
        if not isinstance(grade.get("correct"), bool):
            _fail(f"locked grade {bid!r} has no boolean 'correct'")

    if requests is None:
        _fail("sealed requests are required to validate prompt "
              "content: 'requests' must not be None")
    req_by_id = _index_by_id(requests, "requests")
    if set(req_by_id) != set(assignments):
        _fail("sealed-requests ids != arm_map assignment ids")
    for bid, req in req_by_id.items():
        entry = assignments[bid]
        case_id, arm = entry["case"], entry["arm"]
        declared = req.get("expected_sha256")
        manifest_hash = (
            case_by_id[case_id]["arms"][arm]["prompt_sha256"])
        hashes_unavailable = (
            f"computed=unavailable "
            f"declared={_short_hash(declared)} "
            f"manifest={_short_hash(manifest_hash)}")
        # Validate the message shape here, with response context,
        # so malformed messages fail as this request -- never as a
        # generic artifact-shape error in load_report.
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            _fail(f"request {bid!r} case {case_id} arm {arm}: "
                  f"sealed prompt hash mismatch: 'messages' must be "
                  f"a non-empty list ({hashes_unavailable})")
        for index, message in enumerate(messages):
            if (not isinstance(message, dict)
                    or set(message) != {"role", "content"}
                    or not isinstance(message.get("role"), str)
                    or not message["role"]
                    or not isinstance(message.get("content"), str)):
                _fail(f"request {bid!r} case {case_id} arm {arm}: "
                      f"sealed prompt hash mismatch: message {index} "
                      f"must be exactly {{role: non-empty str, "
                      f"content: str}} ({hashes_unavailable})")
        try:
            computed = prompt_sha256(messages)
        except UnicodeEncodeError as exc:
            _fail(f"request {bid!r} case {case_id} arm {arm}: "
                  f"sealed prompt hash mismatch: prompt messages "
                  f"are not UTF-8 encodable under the producer "
                  f"domain ({exc}; {hashes_unavailable})")
        hashes = (f"computed={_short_hash(computed)} "
                  f"declared={_short_hash(declared)} "
                  f"manifest={_short_hash(manifest_hash)}")
        if computed != declared or computed != manifest_hash:
            _fail(f"request {bid!r} case {case_id} arm {arm}: "
                  f"sealed prompt hash mismatch ({hashes})")

    def outcomes_for(grade_by_id):
        outcomes = {arm: [] for arm in ARMS}
        for cid in case_ids:
            for arm in ARMS:
                bid = slots[(cid, arm)]
                status = response_by_id[bid].get("status")
                if not isinstance(status, str):
                    _fail(f"{bid!r}: missing or non-string 'status'")
                if status == "answered":
                    grade = grade_by_id.get(bid)
                    if grade is None or not isinstance(grade.get("correct"), bool):
                        _fail(f"{bid!r}: answered response has no boolean grade")
                    status = "correct" if grade["correct"] else "incorrect"
                if status not in OUTCOMES:
                    _fail(f"{bid!r}: unknown outcome status {status!r}")
                outcomes[arm].append(status)
        return outcomes

    def subset_outcomes(case_subset, grade_by_id):
        idx = [case_ids.index(cid) for cid in case_subset]
        full = outcomes_for(grade_by_id)
        return {arm: [full[arm][i] for i in idx] for arm in ARMS}

    primary_outcomes = outcomes_for(locked_by_id)
    primary = _summarize(case_ids, primary_outcomes)

    buckets = {}
    categories = sorted({c["category"] for c in cases})
    for category in categories:
        subset = [c["id"] for c in cases if c["category"] == category]
        buckets[category] = _summarize(
            subset, subset_outcomes(subset, locked_by_id))
    if sum(b["all_case_n"] for b in buckets.values()) != len(case_ids):
        _fail("category buckets do not sum to the case total")

    graded = {}
    for cid in case_ids:
        row = {}
        for arm in ARMS:
            bid = slots[(cid, arm)]
            row[arm] = locked_by_id[bid]["correct"] if bid in locked_by_id else None
        graded[cid] = row
    complete = {cid: r for cid, r in graded.items()
                if all(v is not None for v in r.values())}
    agreement = {
        "total_cases": len(case_ids),
        "fully_graded_cases": len(complete),
        "all_correct": sum(1 for r in complete.values() if all(r.values())),
        "all_miss": sum(1 for r in complete.values() if not any(r.values())),
        "disagreements": sum(1 for r in complete.values()
                              if len(set(r.values())) > 1),
    }

    tokens, latency = {}, {}
    for arm in ARMS:
        rows = [response_by_id[slots[(cid, arm)]] for cid in case_ids]
        entry = {}
        for field, domain in (("provider_input_tokens", "provider-reported"),
                              ("estimated_input_tokens", "estimated")):
            for r in rows:
                value = r.get(field)
                if value is not None and not _is_number(value):
                    _fail(f"{r.get('id')!r}: {field} must be a number, "
                          f"got {value!r}")
            values = [r[field] for r in rows if r.get(field) is not None]
            entry[field] = {
                "sum": sum(values), "n": len(values),
                "missing": len(rows) - len(values), "domain": domain,
            }
        entry["provider_reported_input_tokens"] = entry.pop("provider_input_tokens")
        tokens[arm] = entry
        for r in rows:
            seconds = r.get("generation_seconds")
            if seconds is not None and not _is_number(seconds):
                _fail(f"{r.get('id')!r}: generation_seconds must be a "
                      f"number, got {seconds!r}")
        times = [r["generation_seconds"] for r in rows
                 if r.get("generation_seconds") is not None]
        latency[arm] = {
            "n": len(times), "missing": len(rows) - len(times),
            "median": statistics.median(times) if times else None,
            "mean": statistics.mean(times) if times else None,
        }

    sensitivity_report = _sensitivity(
        sensitivity, locked_by_id, assignments, slots, case_ids, case_by_id,
        outcomes_for, subset_outcomes, critical=True)

    if operational is not None:
        if not isinstance(operational, (list, tuple)):
            _fail("operational-outcomes: expected a list of rows")
        seen = {}
        for row in operational:
            if not isinstance(row, dict):
                _fail(f"operational-outcomes: row is not a JSON object: {row!r}")
            if not isinstance(row.get("case"), str) or not isinstance(row.get("arm"), str):
                _fail(f"operational-outcomes: case/arm must be strings: {row!r}")
            key = (row.get("case"), row.get("arm"))
            if key in seen:
                _fail(f"operational-outcomes: duplicate {key}")
            seen[key] = row.get("status")
        if set(seen) != {(cid, arm) for cid in case_ids for arm in ARMS}:
            _fail("operational-outcomes (case,arm) set != manifest cases x arms")
        for (cid, arm), status in seen.items():
            if status != response_by_id[slots[(cid, arm)]]["status"]:
                _fail(f"operational-outcomes {cid}/{arm} status {status!r} "
                      "!= sealed response status")

    report = {
        "arms": list(ARMS),
        "primary": primary,
        "by_category": buckets,
        "agreement": agreement,
        "tokens": tokens,
        "latency_seconds": latency,
        "sensitivity": sensitivity_report,
        "validation": {
            "cases": {
                "total": len(case_ids),
                "by_split": dict(Counter(c["split"] for c in cases)),
                "by_category": dict(Counter(c["category"] for c in cases)),
                "unique_ids": True,
            },
            "excluded": {
                "total": len(excluded),
                "by_split": dict(Counter(e["split"] for e in excluded)),
                "disjoint_from_cases": True,
            },
            "locked_coverage": {
                "locked": len(locked_by_id),
                "answered": len(answered),
                "arm_map_assignments": len(assignments),
            },
            "manifest_keys": sorted(manifest.keys()),
        },
        "hashes": _hash_domains(unsealed, file_hashes),
    }
    _cross_check_unsealed(unsealed, report)
    return report


def _sensitivity(sensitivity, locked_by_id, assignments, slots, case_ids,
                 case_by_id, outcomes_for, subset_outcomes, critical=True):
    if sensitivity is None:
        return {"combined": _summarize(case_ids, outcomes_for(locked_by_id)),
                "by_thread": {}, "combined_affected": {},
                "note": "no sensitivity grades supplied"}
    sens_by_id = _index_by_id(sensitivity, "sensitivity grades")
    # Validate sensitivity grades fail-visibly, like locked grades:
    # boolean correct, unresolved rejected, dimension/flag shapes checked
    # instead of relying on truthiness or KeyError downstream.
    for bid, grade in sens_by_id.items():
        if "unresolved" in grade and not isinstance(grade["unresolved"], bool):
            _fail(f"sensitivity grade {bid!r}: 'unresolved' is not a boolean")
        if grade.get("unresolved"):
            _fail(f"sensitivity grade {bid!r} is unresolved")
        if not isinstance(grade.get("correct"), bool):
            _fail(f"sensitivity grade {bid!r} has no boolean 'correct'")
        dimensions = grade.get("dimensions")
        if not isinstance(dimensions, dict):
            _fail(f"sensitivity grade {bid!r}: 'dimensions' must be an object")
        if any(not isinstance(v, str) for v in dimensions.values()):
            _fail(f"sensitivity grade {bid!r}: dimension values must be strings")
        flags = grade.get("flags")
        if flags is not None and not isinstance(flags, dict):
            _fail(f"sensitivity grade {bid!r}: 'flags' must be an object")
    key_defects = set()
    for bid, g in locked_by_id.items():
        flags = g.get("flags")
        if flags is not None and not isinstance(flags, dict):
            _fail(f"locked grade {bid!r}: 'flags' must be an object")
        if "dimensions" in g and g["dimensions"] is not None \
                and not isinstance(g["dimensions"], dict):
            _fail(f"locked grade {bid!r}: 'dimensions' must be an object")
        if (flags or {}).get("key_defect"):
            key_defects.add(bid)
    # Unconditional set equality with the locked key_defect set whenever
    # sensitivity grades are supplied (including an empty list).
    if set(sens_by_id) != key_defects:
        _fail("sensitivity grade ids != locked key_defect ids: "
              f"sens-only={sorted(set(sens_by_id) - key_defects)[:5]} "
              f"defect-only={sorted(key_defects - set(sens_by_id))[:5]}")
    merged = dict(locked_by_id)
    merged.update(sens_by_id)

    def affected(ids):
        out = {}
        for arm in ARMS:
            bids = [b for b in ids if assignments[b]["arm"] == arm]
            out[arm] = {
                "regraded": len(bids),
                "before_correct": sum(1 for b in bids if locked_by_id[b]["correct"]),
                "after_correct": sum(1 for b in bids if sens_by_id[b]["correct"]),
                "correct_label_changes": sum(
                    1 for b in bids
                    if locked_by_id[b]["correct"] != sens_by_id[b]["correct"]),
                "dimension_changes": sum(
                    1 for b in bids
                    if locked_by_id[b].get("dimensions") != sens_by_id[b].get("dimensions")),
            }
        return out

    by_thread = {}
    for thread in sorted({case_by_id[cid]["thread"] for cid in case_ids}):
        ids = {b for b in sens_by_id
               if case_by_id[assignments[b]["case"]]["thread"] == thread}
        if ids:
            # Historical primary|group semantics: this thread's summary
            # applies ONLY that thread group's sensitivity grades to the
            # locked grades (all cases, as in the frozen report).
            thread_merged = dict(locked_by_id)
            thread_merged.update({b: sens_by_id[b] for b in ids})
            by_thread[thread] = {
                "summary": _summarize(case_ids, outcomes_for(thread_merged)),
                "affected": affected(ids),
            }
    return {
        "combined": _summarize(case_ids, outcomes_for(merged)),
        "by_thread": by_thread,
        "combined_affected": affected(set(sens_by_id)),
    }


# ---------------------------------------------------------------------- I/O

def _load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_report(root):
    root = Path(root)
    required = ["frozen-manifest.json", "sealed-arm-map.json",
                "locked-blind-grades.json", "sealed-responses.jsonl",
                "sealed-requests.json"]
    for name in required:
        if not (root / name).is_file():
            _fail(f"missing frozen artifact: {root / name}")
    manifest = _load_json(root / "frozen-manifest.json")
    arm_map = _load_json(root / "sealed-arm-map.json")
    locked = _load_json(root / "locked-blind-grades.json")
    with (root / "sealed-responses.jsonl").open(encoding="utf-8") as fh:
        responses = [json.loads(line) for line in fh if line.strip()]

    sensitivity = (_load_json(root / "sensitivity-grades.json")
                   if (root / "sensitivity-grades.json").is_file() else None)
    requests = _load_json(root / "sealed-requests.json")
    operational = (_load_json(root / "operational-outcomes.json")
                   if (root / "operational-outcomes.json").is_file() else None)
    unsealed = (_load_json(root / "unsealed-results.json")
                if (root / "unsealed-results.json").is_file() else None)

    objects = {"frozen-manifest.json": manifest,
               "sealed-arm-map.json": arm_map,
               "locked-blind-grades.json": locked,
               "sensitivity-grades.json": sensitivity}
    file_hashes = {}
    for name, obj in objects.items():
        path = root / name
        if obj is not None and path.is_file():
            file_hashes[name] = {"raw_sha256": raw_sha256(path.read_bytes()),
                                 "canonical_sha256": canonical_sha256(obj)}
    # Narrow artifact-shape boundary: structural malformations that slip
    # past the explicit guards above are still artifact inconsistencies,
    # not programming errors to leak as tracebacks through the CLI.
    # DatedReportError propagates unchanged.
    try:
        return build_report(manifest=manifest, arm_map=arm_map, responses=responses,
                            locked=locked, sensitivity=sensitivity,
                            requests=requests, operational=operational,
                            unsealed=unsealed, file_hashes=file_hashes)
    except DatedReportError:
        raise
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        _fail(f"artifact shape invalid: {exc!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Derive the dated recall comparison from a frozen run directory.")
    parser.add_argument("directory", help="frozen artifacts directory")
    args = parser.parse_args(argv)
    try:
        report = load_report(args.directory)
    except DatedReportError as exc:
        print(f"dated_report: INCONSISTENT: {exc}", file=sys.stderr)
        return 1
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"dated_report: ERROR: {exc}", file=sys.stderr)
        return 1
    json.dump(report, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
