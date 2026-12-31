"""Replay labeled synthetic conversations through the actual context packer."""

import argparse
import json
import math
import os
from contextlib import closing, ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

from flicker_chat import ledger, memory, providers, recall
from flicker_chat.budget import Budget

FIXTURES = Path(__file__).with_name("fixtures")
FILLER_TOPICS = ("tide logs", "meal orders", "equipment inventory", "fuel receipts", "parking vouchers")


def load_cases():
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(FIXTURES.glob("*.json"))]


def populate_thread(db, key, archive, tail):
    for seq, (_, user, assistant) in enumerate(archive, start=1):
        memory.append(db, key, user, assistant, {"seq": seq}, "offline")
    for i in range(tail):
        topic = FILLER_TOPICS[i % len(FILLER_TOPICS)]
        memory.append(db, key, f"File the {topic} as batch {i + 1}.",
                      "The log is up to date.", {"seq": len(archive) + i + 1}, "offline")
    rows = db.execute("SELECT seq, id FROM turns WHERE thread = ? ORDER BY seq", (key,))
    return {row["id"]: archive[row["seq"] - 1][0] if row["seq"] <= len(archive)
            else f"filler:{row['id']}" for row in rows}


def answer_check(case, answer):
    text = " ".join(answer.casefold().replace("’", "'").split())

    def contains(phrase):
        return " ".join(phrase.casefold().replace("’", "'").split()) in text

    expected = case["answer"]
    if isinstance(expected, str):
        expected = [expected]
    abstentions = case.get("abstain", [])
    forbidden = [phrase for phrase in case.get("wrong", []) if contains(phrase)]
    checked = bool(expected or abstentions or case.get("wrong"))
    return {
        "passed": (all(map(contains, expected or ()))
                   and (not abstentions or any(map(contains, abstentions)))
                   and not forbidden) if checked else None,
        "missing_expected": [phrase for phrase in expected or () if not contains(phrase)],
        "forbidden_text": forbidden,
    }


def evaluate(db, key, query, case, names, foreign, budget, mode, model, port):
    baseline = mode == "recent"
    started = perf_counter()
    try:
        trace = memory.build(db, key, query, budget=budget, recent_only=baseline)
    except ValueError as exc:
        return {
            "assembly_ms": (perf_counter() - started) * 1000,
            "rejected": str(exc),
            "expected_rejection": bool(case.get("expected_rejection") and "Message too long." in str(exc)),
        }
    elapsed = (perf_counter() - started) * 1000

    def labels(hits):
        return [names.get(hit["turn_id"], f"unknown:{hit['turn_id']}") for hit in hits]

    hot, active, related = (labels(trace[name]) for name in ("hot", "active", "related"))
    packed = hot + active
    required, forbidden = case["required"], case["forbidden"]
    superseded = [old for old, _ in case.get("supersedes", [])]
    # Direct search ranks are diagnostic. Packing can replace or drop these sources.
    ranks = [] if baseline else labels(recall.search(db, key, query)[0])
    leaked = {
        section: [names.get(hit["turn_id"], f"unknown:{hit['turn_id']}") for hit in trace[section]
                  if hit["turn_id"] in foreign or hit["turn_id"] not in names]
        for section in ("hot", "active", "related")
    }
    measured = budget.measure(memory.encode(trace["messages"]), len(trace["messages"]))
    result = {
        "assembly_ms": elapsed,
        "bytes": trace["bytes"], "used": measured, "unit": trace["unit"], "budget": budget.limit,
        "over_budget": measured > budget.limit or trace["used"] != measured,
        "hot": hot, "active": active, "related": related, "direct_ranks": ranks,
        "required_at_1": [name for name in required if name in ranks[:1]],
        "required_at_3": [name for name in required if name in ranks[:3]],
        "required_packed": [name for name in required if name in packed],
        "required_missed": [name for name in required if name not in packed],
        "forbidden_packed": [name for name in forbidden if name in packed],
        "stale_packed": [name for name in superseded if name in packed],
        "scope_leaks": leaked,
        "clipped": labels([hit for name in ("hot", "active") for hit in trace[name] if hit["clipped"]]),
    }

    if model:
        started = perf_counter()
        try:
            answer, usage = providers.generate(
                "local", model, trace["messages"], api_key=os.environ.get("FLICKER_CHAT_LOCAL_KEY", ""),
                port=port, max_output=budget.max_output,
            )
        except (RuntimeError, ValueError) as exc:
            result["generation"] = {"error": str(exc), "latency_ms": (perf_counter() - started) * 1000}
        else:
            result["generation"] = {
                "latency_ms": (perf_counter() - started) * 1000,
                "provider_input_tokens": usage,
                "answer": answer,
                "string_check": answer_check(case, answer),
            }
    return result


def replay(case, budget, model=None, port=8000):
    with ExitStack() as connections:
        db = connections.enter_context(closing(memory.connect(":memory:")))
        memory.install(db)
        with db:
            key = memory.create(db, case["id"], sample=True)
            names = populate_thread(db, key, case["archive"], case.get("tail", 8))
            foreign = {}
            if "other_thread" in case:
                other = memory.create(db, "Other thread", sample=True)
                foreign = populate_thread(db, other, case["other_thread"], case.get("other_tail", 8))
            mapping = {name: turn_id for turn_id, name in names.items()}
            for old, new in case.get("supersedes", []):
                ledger.supersede(db, key, mapping[old], mapping[new])
        reopen = case.get("restart", False)
        if reopen:
            recovered = connections.enter_context(closing(memory.connect(":memory:")))
            db.backup(recovered)
            db.close()
            db = recovered
        query = case["query"]
        if suffix := case.get("query_suffix"):
            query += suffix["character"] * suffix["repeat"]
        return {
            "id": case["id"], "category": case["category"], "query": case["query"],
            "required": case["required"], "forbidden": case["forbidden"],
            "expected_answer": case["answer"], "acceptable_abstentions": case.get("abstain", []),
            "expected_rejection": case.get("expected_rejection", False),
            "exchanges": len(names) + len(foreign), "reopened": reopen,
            "runs": {
                mode: evaluate(db, key, query, case, names | foreign, foreign, budget, mode, model, port)
                for mode in ("recent", "tiered")
            },
        }


def summary(rows, mode):
    paired = [(row, row["runs"][mode]) for row in rows]
    packed = [run for _, run in paired if "used" in run]
    times = sorted(run["assembly_ms"] for run in packed)
    result = {
        "packed_cases": len(packed),
        "expected_rejections": sum(bool(run.get("expected_rejection")) for _, run in paired),
        "unexpected_rejections": sum("rejected" in run and not run["expected_rejection"] for _, run in paired),
        "missed_rejections": sum(row["expected_rejection"] and "used" in run for row, run in paired),
        "required_sources": sum(len(row["required"]) for row, _ in paired),
        "required_at_1": sum(len(run["required_at_1"]) for run in packed),
        "required_at_3": sum(len(run["required_at_3"]) for run in packed),
        "required_packed": sum(len(run["required_packed"]) for run in packed),
        "false_inclusions": sum(len(run["forbidden_packed"]) for run in packed),
        "stale_inclusions": sum(len(run["stale_packed"]) for run in packed),
        "scope_leaks": sum(len(hits) for run in packed for hits in run["scope_leaks"].values()),
        "budget_overruns": sum(run["over_budget"] for run in packed),
        "median_assembly_ms": median(times) if times else None,
        "p95_assembly_ms": times[math.ceil(.95 * len(times)) - 1] if times else None,
        "median_bytes": median([run["bytes"] for run in packed]) if packed else None,
        "max_budget_usage": max((run["used"] for run in packed), default=None),
    }
    generation = [run["generation"] for run in packed if "generation" in run]
    if generation:
        answers = [item for item in generation if "answer" in item]
        checks = [item["string_check"]["passed"] for item in answers if item["string_check"]["passed"] is not None]
        usage = [item["provider_input_tokens"] for item in answers if item["provider_input_tokens"] is not None]
        result["generation"] = {
            "replies": len(answers), "errors": len(generation) - len(answers),
            "median_latency_ms": median([item["latency_ms"] for item in answers]) if answers else None,
            "usage_reported": len(usage), "median_provider_input_tokens": median(usage) if usage else None,
            "passed_string_checks": sum(checks), "string_checks": len(checks),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="select case IDs containing this text")
    parser.add_argument("--limit", type=int, help="run at most this many matched cases")
    parser.add_argument("--json", action="store_true", help="print per-case outcomes and summaries as JSON")
    parser.add_argument("--model", help="optional model ID from a local OpenAI-compatible server")
    parser.add_argument("--model-port", type=int, default=8000)
    parser.add_argument("--context", type=int, default=0, help="context window in tokens, or 0 for the byte budget")
    parser.add_argument("--target", type=int, default=0, help="estimated input-token cap with --context")
    parser.add_argument("--max-output", type=int, default=512)
    args = parser.parse_args()
    try:
        budget = Budget(args.context, args.max_output, args.target)
        if args.model:
            providers.validate_model("local", args.model)
            providers.validate_port(args.model_port)
    except ValueError as exc:
        parser.error(str(exc))
    cases = [case for case in load_cases() if not args.case or args.case in case["id"]]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        cases = cases[:args.limit]
    if not cases:
        parser.error("no matching cases")
    rows = [replay(case, budget, args.model, args.model_port) for case in cases]
    scores = {mode: summary(rows, mode) for mode in ("recent", "tiered")}
    if args.json:
        print(json.dumps({"budget": budget.public(), "model": args.model, "summary": scores, "cases": rows}, indent=2))
    else:
        print(f"{len(rows)} cases, {budget.limit} {budget.unit} per request")
        for mode, score in scores.items():
            print(f"{mode:7}  required packed {score['required_packed']}/{score['required_sources']}, "
                  f"false inclusions {score['false_inclusions']}, stale {score['stale_inclusions']}, "
                  f"scope leaks {score['scope_leaks']}, "
                  f"budget overruns {score['budget_overruns']}, expected rejections {score['expected_rejections']}")
            if score["packed_cases"]:
                print(f"         assembly median {score['median_assembly_ms']:.3f} ms, "
                      f"p95 {score['p95_assembly_ms']:.3f} ms, median {score['median_bytes']:g} bytes")
        for row in rows:
            for mode, result in row["runs"].items():
                finding = result.get("rejected") or (
                    f"missed {result['required_missed']}, forbidden {result['forbidden_packed']}"
                )
                if result.get("required_missed") or result.get("forbidden_packed") or "rejected" in result:
                    print(f"{row['id']} [{mode}] {finding}")
                if generation := result.get("generation"):
                    print(f"{row['id']} [{mode}] generation {json.dumps(generation, ensure_ascii=False)}")
    return int(any(score[field] for score in scores.values() for field in
                   ("scope_leaks", "budget_overruns", "unexpected_rejections", "missed_rejections")))


if __name__ == "__main__":
    raise SystemExit(main())
