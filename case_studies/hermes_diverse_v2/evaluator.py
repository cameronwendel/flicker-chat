"""Validate and replay fictional conversational fixtures through Flicker's memory builder.

One JSON object per line. See README.md for the frozen review scope. All execution is local.
Source-span coverage measures supplied evidence, never generated-answer accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import hashlib
import json
import sqlite3
from pathlib import Path
import sys

from flicker_chat import ledger, memory
from flicker_chat.budget import Budget


def unique_fields(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON field")
    return result


def read_corpus(path):
    raw = Path(path).read_bytes()
    try:
        lines = raw.decode("utf-8").splitlines()
        rows = [json.loads(line, object_pairs_hook=unique_fields) for line in lines if line.strip()]
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"Invalid UTF-8 JSONL: {exc}") from exc
    return rows, hashlib.sha256(raw).hexdigest()


def check_corpus(threads):
    errors = []
    counts = Counter()
    if not isinstance(threads, list) or not threads:
        return ["corpus must contain at least one thread"], {}
    query_splits = {}
    thread_ids = set()
    all_message_ids = set()
    all_probe_ids = set()
    split_by_family = {}
    for row_index, thread in enumerate(threads, 1):
        prefix = f"thread row {row_index}"
        try:
            tid = thread["id"]
            if not isinstance(tid, str) or not tid or tid in thread_ids:
                raise ValueError("empty or duplicate thread ID")
            thread_ids.add(tid)
            prefix = f"thread {tid}"
            if not isinstance(thread["domain"], str) or not thread["domain"].strip():
                raise ValueError("missing home domain")
            split = thread["split"]
            if split not in ("dev", "holdout"):
                raise ValueError("split must be dev or holdout")
            family = thread.get("scenario_family")
            if not isinstance(family, str) or not family:
                raise ValueError("missing scenario_family")
            old_split = split_by_family.setdefault(family, split)
            if old_split != split:
                raise ValueError("scenario family appears in both dev and holdout")
            messages = thread["messages"]
            if not isinstance(messages, list) or not messages or len(messages) % 2:
                raise ValueError("messages must be nonempty, alternating complete exchanges")
            counts["threads"] += 1
            counts["messages"] += len(messages)
            counts[split + "_threads"] += 1
            length = len(messages)
            bucket = ("length_short" if 6 <= length <= 14 else "length_medium" if 34 <= length <= 52
                      else "length_long" if 100 <= length <= 140 else "length_verylong" if length >= 300
                      else "length_other")
            counts[bucket] += 1
            by_id = {}
            last = None
            for i, msg in enumerate(messages):
                mid = msg["id"]
                if not isinstance(mid, str) or not mid or mid in all_message_ids:
                    raise ValueError(f"empty or duplicate message ID {mid!r}")
                all_message_ids.add(mid)
                by_id[mid] = (i, msg)
                if msg["role"] != ("user" if i % 2 == 0 else "assistant"):
                    raise ValueError(f"{mid}: expected alternating user and assistant roles")
                if not isinstance(msg["text"], str) or not msg["text"].strip():
                    raise ValueError(f"{mid}: empty or invalid text")
                if type(msg.get("filler")) is not bool:
                    raise ValueError(f"{mid}: filler flag must be boolean")
                counts["filler_messages"] += int(msg["filler"])
                stamp = datetime.fromisoformat(msg["timestamp"].replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    raise ValueError(f"{mid}: timestamp must be timezone-aware")
                if last is not None and stamp <= last:
                    raise ValueError(f"{mid}: timestamp is not strictly increasing")
                if last is not None:
                    hours = (stamp - last).total_seconds() / 3600
                    counts["gap_lt_hour" if hours < 1 else "gap_hours" if hours < 24 else
                           "gap_days" if hours < 336 else "gap_two_weeks_plus"] += 1
                last = stamp
            for correction in thread["corrections"]:
                old, new = correction["older_id"], correction["newer_id"]
                if old not in by_id or new not in by_id:
                    raise ValueError("correction references missing message")
                if by_id[old][0] >= by_id[new][0]:
                    raise ValueError("correction must follow its source")
                if by_id[old][1]["role"] != "user" or by_id[new][1]["role"] != "user":
                    raise ValueError("correction source and replacement must be user messages")
                if correction["mode"] not in ("explicit", "implicit"):
                    raise ValueError("invalid correction mode")
                counts[correction["mode"] + "_corrections"] += 1
            probes = thread["probes"]
            if not isinstance(probes, list) or not probes:
                raise ValueError("missing probes")
            kinds = {probe["kind"] for probe in probes}
            if not {"exact", "paraphrase", "absent", "ambiguous"} <= kinds:
                counts["threads_missing_core_probes"] += 1
            for probe in probes:
                pid = probe["id"]
                if not isinstance(pid, str) or not pid or pid in all_probe_ids:
                    raise ValueError(f"empty or duplicate probe ID {pid!r}")
                all_probe_ids.add(pid)
                if probe["kind"] not in ("exact", "paraphrase", "absent", "ambiguous", "correction", "association"):
                    raise ValueError(f"{pid}: unknown probe kind")
                if not isinstance(probe["query"], str) or not probe["query"].strip():
                    raise ValueError(f"{pid}: missing query")
                normalized_query = " ".join(probe["query"].casefold().split())
                previous_split = query_splits.setdefault(normalized_query, split)
                if previous_split != split:
                    raise ValueError(f"{pid}: identical probe query appears in both splits")
                if "visible_recent_window" in probe:
                    raise ValueError(f"{pid}: inline window not supported; use the replay's runtime window")
                surface = probe["surface_expected"]
                if surface is not None and type(surface) is not bool:
                    raise ValueError(f"{pid}: invalid surface expectation")
                spans = probe["source_spans"]
                if not isinstance(spans, list):
                    raise ValueError(f"{pid}: source_spans must be a list")
                if probe["kind"] == "absent" and (spans or probe["expected_answer"] is not None):
                    raise ValueError(f"{pid}: absent probe must have no expected answer or source")
                if probe["kind"] not in ("absent", "ambiguous") and (
                        not spans or not isinstance(probe["expected_answer"], str) or not probe["expected_answer"].strip()):
                    raise ValueError(f"{pid}: answerable probe requires answer and source")
                if probe["kind"] == "ambiguous" and (
                        not spans or not isinstance(probe.get("expected_answer"), str)
                        or not probe["expected_answer"].strip()):
                    counts["unresolved_ambiguities"] += 1
                reason = probe.get("surface_reason")
                if not isinstance(reason, str) or not reason.strip():
                    counts["missing_surface_reasons"] += 1
                for span in spans:
                    mid, start, end = span["message_id"], span["start"], span["end"]
                    if mid not in by_id:
                        raise ValueError(f"{pid}: span references missing message")
                    message = by_id[mid][1]
                    if (type(start) is not int or type(end) is not int
                            or not 0 <= start < end <= len(message["text"])
                            or message["text"][start:end] != span["quote"]):
                        raise ValueError(f"{pid}: span text or offsets mismatch")
                    if message["filler"]:
                        raise ValueError(f"{pid}: supporting span points to filler")
                sets = probe.get("acceptable_span_sets")
                if sets is not None:
                    if (not isinstance(sets, list) or not sets or not spans
                            or any(not isinstance(group, list) or not group for group in sets)
                            or any(type(index) is not int or not 0 <= index < len(spans)
                                   for group in sets for index in group)
                            or any(len(group) != len(set(group)) for group in sets)):
                        raise ValueError(f"{pid}: invalid acceptable_span_sets")
                answer = probe.get("expected_answer")
                if answer and spans and not any(answer.casefold() in span["quote"].casefold() for span in spans):
                    counts["answer_not_literal_in_sources_needs_review"] += 1
                counts["probes"] += 1
                counts["probe_" + probe["kind"]] += 1
                counts["surface_unreviewed"] += int(surface is None)
                if surface is not None:
                    counts["surface_yes" if surface else "surface_no"] += 1
        except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
            errors.append(f"{prefix}: {exc}")
    counts["exchanges"] = counts["messages"] // 2
    counts["filler_fraction"] = (counts["filler_messages"] / counts["messages"] if counts["messages"] else None)
    return errors, dict(counts)


def review_status(digest, path=None):
    """Bind review claims to exact input bytes. This is a record, not proof of authorship."""
    path = path or Path(__file__).with_name("review.json")
    try:
        review = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    except (ValueError, OSError):
        return None
    if (not isinstance(review, dict) or review.get("corpus_sha256") != digest
            or review.get("scope") != "synthetic-offline-evidence-v1"
            or review.get("human_reviewed") is not False
            or review.get("blind_holdout") is not True
            or not all(isinstance(review.get(k), str) and review[k].strip()
                       for k in ("surface_review", "holdout_procedure", "review_limits"))):
        return None
    groups = review.get("groups")
    if not isinstance(groups, dict) or set(groups) != {"short", "long", "holdout"}:
        return None
    for group in groups.values():
        if not isinstance(group, dict):
            return None
        author, reviewer = group.get("author"), group.get("reviewer")
        if (not all(isinstance(v, str) and v.strip() for v in (author, reviewer))
                or reviewer == author or group.get("semantic_review") is not True):
            return None
    return review


def completeness(counts, review=None):
    missing = []
    if not 40 <= counts.get("threads", 0) <= 60:
        missing.append("40–60 threads required")
    for tier in ("short", "medium", "long", "verylong"):
        if not counts.get("length_" + tier):
            missing.append(f"missing {tier} length tier")
    ratio = counts.get("filler_fraction")
    if ratio is None or not 0.15 <= ratio <= 0.20:
        missing.append("filler share outside 15–20%")
    for name in ("gap_hours", "gap_days", "gap_two_weeks_plus"):
        if not counts.get(name):
            missing.append(f"missing timestamp category {name}")
    if not counts.get("holdout_threads"):
        missing.append("holdout threads are not available")
    if not counts.get("dev_threads"):
        missing.append("development threads are not available")
    for name in ("explicit_corrections", "implicit_corrections", "probe_association"):
        if not counts.get(name):
            missing.append(f"missing {name}")
    for name in ("length_other", "threads_missing_core_probes", "missing_surface_reasons", "unresolved_ambiguities"):
        if counts.get(name):
            missing.append(f"{name}: {counts[name]}")
    if not review:
        missing.append("no matching independent holdout and semantic review record")
    if counts.get("surface_unreviewed", 0):
        missing.append(f"{counts['surface_unreviewed']} surface-expectation labels require independent review")
    return missing


def evidence_covers(span, refs, lookup, thread_key):
    seq, role = lookup[span["message_id"]]
    return any(ref.get("thread") == thread_key and ref.get("seq") == seq
               and ref.get("role") == role and ref.get("start") <= span["start"]
               and ref.get("end") >= span["end"] for ref in refs)


def sources_supplied(probe, refs, lookup, thread_key):
    spans = probe["source_spans"]
    if not spans:
        return None
    sets = probe.get("acceptable_span_sets", [list(range(len(spans)))])
    return any(all(evidence_covers(spans[i], refs, lookup, thread_key) for i in group)
               for group in sets)


def evaluate(threads, budget, *, recent_only=False):
    results = []
    for thread in threads:
        with closing(memory.connect(":memory:")) as db:
            with db:
                memory.install(db)
                key = memory.create(db, thread["id"])
                lookup = {}
                db_ids = {}
                messages = thread["messages"]
                for i in range(0, len(messages), 2):
                    user, assistant = messages[i:i + 2]
                    seq = i // 2 + 1
                    stamp = int(datetime.fromisoformat(user["timestamp"].replace("Z", "+00:00")).timestamp() * 1000)
                    memory.append(db, key, user["text"], assistant["text"],
                                  {"seq": seq, "evidence": []}, "model", started_ms=stamp,
                                  store_preview=False)
                    db.execute("UPDATE turns SET completed_ms=? WHERE thread=? AND seq=?",
                               (int(datetime.fromisoformat(assistant["timestamp"].replace("Z", "+00:00")).timestamp() * 1000), key, seq))
                    db_id = db.execute("SELECT id FROM turns WHERE thread=? AND seq=?", (key, seq)).fetchone()[0]
                    lookup[user["id"]] = (seq, "user")
                    lookup[assistant["id"]] = (seq, "assistant")
                    db_ids[user["id"]] = db_id
                    for correction in thread["corrections"]:
                        if correction["mode"] == "explicit" and correction["newer_id"] == user["id"]:
                            ledger.supersede(db, key, db_ids[correction["older_id"]], db_id)

            for probe in thread["probes"]:
                record = {"thread_id": thread["id"], "probe_id": probe["id"], "split": thread["split"],
                          "kind": probe["kind"], "surface_expected": probe["surface_expected"],
                          "answer_accuracy": None, "span_status": "not_applicable",
                          "error": None}
                record["visible_recent_window"] = [
                    {"message_id": msg["id"], "role": msg["role"], "text": msg["text"]}
                    for msg in thread["messages"][-2 * memory.HOT:]]
                try:
                    trace = memory.build(db, key, probe["query"], budget=budget, recent_only=recent_only)
                    refs = trace["evidence"]
                    spans = probe["source_spans"]
                    record["observed_acceptable_set_supplied"] = sources_supplied(probe, refs, lookup, key)
                    if probe["kind"] == "ambiguous":
                        record["span_status"] = "unscored_ambiguous"
                    elif probe["kind"] == "absent":
                        record["span_status"] = "unscored_absence"
                    elif probe["surface_expected"] is None:
                        record["span_status"] = "unscored_unreviewed"
                    elif probe["surface_expected"] is False:
                        record["span_status"] = "unscored_not_expected"
                    elif spans:
                        record["span_status"] = ("all_supplied" if record["observed_acceptable_set_supplied"] else "missing_or_clipped")
                    record["evidence"] = [{"seq": e["seq"], "role": e["role"], "start": e["start"],
                                           "end": e["end"], "tier": e["tier"], "reason": e["reason"]}
                                          for e in refs if e.get("thread") == key]
                    record["prompt_sha256"] = hashlib.sha256(memory.encode(trace["messages"])).hexdigest()
                    record["hot_complete"] = [h["seq"] for h in trace["hot"] if not h["clipped"]]
                    record["latest_intact"] = len(messages) // 2 in record["hot_complete"]
                    record["last_two_intact"] = all(seq in record["hot_complete"]
                                                    for seq in range(len(messages) // 2 - 1, len(messages) // 2 + 1))
                    record["parts"] = {k: trace[k] for k in ("base", "hot_size", "active_size")}
                    record["used"] = trace["used"]
                    if sum(record["parts"].values()) != trace["used"]:
                        raise AssertionError("Budget components do not sum to input cost")
                    record["limit"] = trace["budget"]
                    record["unit"] = trace["unit"]
                    record["skipped"] = trace["skipped"]
                    if trace["used"] > trace["budget"]:
                        raise AssertionError("production budget exceeded")
                except ValueError as exc:
                    record["error"] = str(exc)
                    record["span_status"] = "error"
                results.append(record)
    return results


def production_source_hashes(source_root):
    """Fingerprint every top-level production Python module with its path."""
    root = Path(source_root)
    return {f"flicker_chat/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.glob("*.py")) if path.is_file()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["validate", "replay"])
    parser.add_argument("--corpus", type=Path, default=Path(__file__).with_name("corpus.jsonl"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Run exploratory replay and return success despite unmet corpus targets.")
    parser.add_argument("--context", type=int, default=0)
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--max-output", type=int, default=512)
    args = parser.parse_args(argv)
    try:
        threads, digest = read_corpus(args.corpus)
        errors, counts = check_corpus(threads)
        budget = Budget(context=args.context, target=args.target, max_output=args.max_output)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    review = review_status(digest)
    missing = completeness(counts, review)
    source_root = Path(memory.__file__).resolve().parent
    source_hashes = production_source_hashes(source_root)
    report = {"status": "invalid" if errors else "incomplete" if missing else "structurally_valid",
              "corpus_sha256": digest,
              "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "production_source_sha256": source_hashes,
              "runtime": {"python": sys.version, "sqlite": sqlite3.sqlite_version},
              "validation_errors": errors, "counts": counts,
              "review": review, "human_reviewed": False,
              "offline_evidence_ready": not errors and not missing, "incomplete_requirements": missing,
              "limitations": [
                  "Fictional conversations. Labels are unreviewed unless independently documented.",
                  "This validates literal spans and structure, not semantic truth, naturalness, or independent authorship.",
                  "Review metadata binds the corpus hash to a separate AI review. Human validation is pending.",
                  "Production native-chat memory.build replay; no import, network, embeddings, model calls, or generated answers.",
                  "Messages are inserted through memory.append with source timestamps set directly, not through send/admission. Hot aging is by exchange, not elapsed time.",
                  "Explicit corrections are applied as whole-exchange ledger replacements; implicit corrections are text only.",
                  "Supporting spans are jointly required unless acceptable_span_sets names alternative sufficient index sets. Ambiguous and absent probes are unscored.",
                  "Replay window shows the final three exchanges (Flicker's current HOT window) before the query; corrected exchanges may be excluded by the packer.",
                  "Surface expectations are supplied labels, not evidence of human review. observed_acceptable_set_supplied is an exploratory mechanical observation for provisional labels.",
                  "Answer text not literally present in a supporting span requires semantic review; translations and summaries may be correct.",
                  "Offline source evidence coverage is not answer accuracy or cost.",
              ]}
    if args.operation == "replay" and not errors and (not missing or args.allow_incomplete):
        selected = [t for t in threads if args.split == "all" or t["split"] == args.split]
        if not selected:
            parser.exit(2, f"error: no threads for split {args.split}\n")
        records = evaluate(selected, budget)
        report.update(split=args.split, budget=budget.public(), results=records,
                      outcome_counts=dict(Counter(r["span_status"] for r in records)),
                      answer_accuracy=None)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        # Caller chooses output location. Never overwrite a prior result.
        try:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        except OSError as exc:
            parser.exit(2, f"error: {exc}\n")
    print(text)
    if errors or any(r["error"] for r in report.get("results", [])):
        return 1
    if missing and (args.operation == "validate" or not args.allow_incomplete):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
