"""Offline lexical replay. Run python3 -m case_studies.context_benchmark.

All arms receive the same chronological inputs and scripted replies. The unit
for messages is Budget.measure, for output and optional embedding text it is
Budget.count. These are engineering estimates, never provider usage. No calls
to a provider, model, embedding server or private conversation database.
Rejected current inputs stop the run. History overflows are reported and
excluded from paired comparisons for all arms together.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
import json
import math
import statistics
import time

from flicker_chat import ledger, memory, semantic
from flicker_chat.budget import Budget
from . import expansive_corpus, hermes_corpus, independent_corpus, year_corpus


ARMS = ("raw", "corrected", "suffix", "hot", "lexical")


@dataclass(frozen=True)
class Rates:
    """Illustrative USD per million, replace with rates for the desired scenario."""
    input: float = 0.75
    cached: float = 0.075
    output: float = 4.50
    embedding: float = 0.0

    def __post_init__(self):
        if not all(math.isfinite(rate) and rate >= 0 for rate in asdict(self).values()):
            raise ValueError("Rates must be finite and nonnegative.")

    def total(self, tokens, cached, output):
        return ((tokens - cached) * self.input + cached * self.cached
                + output * self.output) / 1_000_000


def size(messages, budget):
    return budget.measure(memory.encode(messages), len(messages))


def prefix(previous, messages, budget):
    """Idealized reuse of every identical leading whole message in the previous request."""
    count = 0
    for old, new in zip(previous, messages):
        if old != new:
            break
        count += 1
    return size(messages[:count], budget) if count else 0


def baselines(prior, replaced, query, budget):
    """prior maps one-based sequence to the role messages of a whole exchange."""
    def request(seqs):
        return [memory.message("system", memory.SYSTEM),
                *(m for seq in seqs for m in prior[seq]), memory.message("user", query)]

    clean = [seq for seq in prior if seq not in replaced]
    lo, hi = 0, len(clean)
    while lo < hi:
        mid = (lo + hi) // 2
        if size(request(clean[mid:]), budget) > budget.limit:
            lo = mid + 1
        else:
            hi = mid
    return {"raw": (request(prior), prior), "corrected": (request(clean), clean),
            "suffix": (request(clean[lo:]), clean[lo:])}


def supplied(trace, seq, source, answer):
    """Check the cited slice of its labeled turn, never a match in the question."""
    return any(ref["seq"] == seq and
               (not answer or answer in source[ref["role"]][ref["start"]:ref["end"]])
               for ref in trace["evidence"])


def embedding_work(turns, index, budget):
    """What-if text volume only. Plain profile, worker caught up after each send."""
    cooled = index - semantic._RECENT_TURNS
    if cooled < 0:
        return Counter()
    row = turns[cooled]
    text = "User: " + semantic._clip(row["user"], semantic._USER_LIMIT)
    if row["assistant"]:
        text += "\nAssistant: " + semantic._clip(row["assistant"], semantic._ASSISTANT_LIMIT)
    work = Counter(index_texts=1, index_tokens=budget.count(text.encode()))
    if cooled > 0:  # at least one vector available BEFORE this send
        query = semantic._clip(turns[index]["user"], semantic._USER_LIMIT)
        work.update(query_texts=1, query_tokens=budget.count(query.encode()))
    return work


def replay(db, thread, questions, budget):
    """Build once before each append. Probe the final archive without appending."""
    turns = thread["turns"]
    key = memory.create(db)
    prior, ids, labels, previous = {}, {}, {}, {}
    replaced = set()
    sends, probes = [], []
    optional = Counter()

    def build(query):
        start = time.perf_counter_ns()
        trace = memory.build(db, key, query, budget=budget)
        elapsed = time.perf_counter_ns() - start
        hot = memory.build(db, key, query, budget=budget, recent_only=True)
        arms = baselines(prior, replaced, query, budget)
        arms.update(hot=(hot["messages"], None), lexical=(trace["messages"], None))
        return trace, hot, arms, elapsed

    for index, row in enumerate(turns):
        query = row["user"]
        trace, _, arms, elapsed = build(query)
        inputs = {a: size(m, budget) for a, (m, _) in arms.items()}
        cached = {a: prefix(previous.get(a, ()), m, budget) for a, (m, _) in arms.items()}
        previous = {a: m for a, (m, _) in arms.items()}
        start = time.perf_counter_ns()
        memory.append(db, key, query, row["assistant"], trace, "model")
        append_ns = time.perf_counter_ns() - start
        label = row["label"]
        seq = index + 1
        labels[label] = seq
        ids[label] = db.execute("SELECT id FROM turns WHERE thread=? AND seq=?",
                                (key, seq)).fetchone()[0]
        prior[seq] = [memory.message(role, row[role]) for role in ("user", "assistant") if row[role]]
        if old := row.get("replaces"):
            ledger.supersede(db, key, ids[old], ids[label])
            replaced.add(labels[old])
        optional.update(embedding_work(turns, index, budget))
        sends.append(dict(inputs=inputs, cached=cached, output=budget.count(row["assistant"].encode()),
                          base=trace["base"], active=trace["active_size"], hot=trace["hot_size"],
                          build_ns=elapsed, append_ns=append_ns))

    for q in questions:
        if q.get("split", "holdout") != "holdout":
            continue
        trace, hot, arms, _ = build(q["query"])
        hits = {}
        if q.get("expected_label"):
            seq = labels[q["expected_label"]]
            source, answer = turns[seq - 1], q.get("expected_answer")
            if answer and not any(answer in source[r] for r in ("user", "assistant")):
                raise ValueError("Expected answer absent from labeled source")
            hits = {a: seq in seqs for a, (_, seqs) in arms.items() if seqs is not None}
            hits.update(hot=supplied(hot, seq, source, answer),
                        lexical=supplied(trace, seq, source, answer))
        probes.append(dict(kind=q["kind"], hits=hits, exact=bool(q.get("expected_answer")),
                           active=bool(trace["active"]),
                           inputs={a: size(m, budget) for a, (m, _) in arms.items()}))
    return sends, probes, optional


def savings(value, baseline):
    return round(100 * (1 - value / baseline), 3) if baseline else None


def timing(samples):
    values = sorted(ns / 1e6 for ns in samples)
    return dict(p50_ms=round(statistics.median(values), 4),
                p95_ms=round(values[math.ceil(.95 * len(values)) - 1], 4))


def summarize(sends, probes, optional, budget, rates):
    """Never drop an overflowing arm. Show counterfactual totals plus a paired subset."""
    usable = budget.context - budget.max_output
    paired = [s for s in sends if max(s["inputs"].values()) <= usable
              and s["output"] <= budget.max_output]
    output = sum(s["output"] for s in sends)
    arms = {}
    for a in ARMS:
        amounts = [s["inputs"][a] for s in sends]
        total = sum(amounts)
        cached = sum(s["cached"][a] for s in sends)
        arms[a] = dict(input=total, peak=max(amounts), over_target=sum(x > budget.limit for x in amounts),
                       over_window_less_reserve=sum(x > usable for x in amounts),
                       paired_input=sum(s["inputs"][a] for s in paired),
                       smaller_than_lexical=sum(s["inputs"][a] < s["inputs"]["lexical"] for s in sends),
                       ideal_prefix_tokens=cached,
                       uncached_usd=rates.total(total, 0, output),
                       ideal_prefix_usd=rates.total(total, cached, output))
    for arm in arms.values():
        for metric in ("input", "paired_input", "uncached_usd", "ideal_prefix_usd"):
            arm[f"lexical_savings_pct_{metric}"] = savings(arms["lexical"][metric], arm[metric])

    positives = [q for q in probes if q["hits"]]
    eligible = [q for q in positives if max(q["inputs"].values()) <= usable]
    exact = [q for q in positives if q["exact"]]
    absent = [q for q in probes if q["kind"] == "unanswerable"]
    quality = {}
    for a in ARMS:
        quality[a] = dict(
            input=sum(q["inputs"][a] for q in probes),
            over_window_less_reserve=sum(q["inputs"][a] > usable for q in probes),
            hits=sum(q["hits"][a] for q in positives),
            exact_span_hits=sum(q["hits"][a] for q in exact),
            paired_hits=sum(q["hits"][a] for q in eligible),
            lexical_only=sum(q["hits"]["lexical"] and not q["hits"][a] for q in positives),
            baseline_only=sum(q["hits"][a] and not q["hits"]["lexical"] for q in positives))
    return dict(
        sends=len(sends), paired_sends=len(paired), inputs=arms,
        fixed_output=output, fixed_output_usd=rates.total(0, 0, output),
        output_over_reserve=sum(s["output"] > budget.max_output for s in sends),
        lexical_breakdown={k: sum(s[k] for s in sends) for k in ("base", "hot", "active")},
        build=timing(s["build_ns"] for s in sends), append=timing(s["append_ns"] for s in sends),
        optional_plain_embedding=dict(optional,
            incremental_usd=(optional["index_tokens"] + optional["query_tokens"]) * rates.embedding / 1e6),
        probes=dict(total=len(probes), positive=len(positives), paired_positive=len(eligible), exact_span=len(exact),
                    absent=len(absent), absent_with_active=sum(q["active"] for q in absent),
                    ambiguous=sum(q["kind"] == "ambiguous" for q in probes), arms=quality))


def run(budget=Budget(32768), rates=Rates()):
    if not budget.context:
        raise ValueError("Use a known context size for token estimates.")
    groups, storage = {}, {}
    for name, corpus in (("independent", independent_corpus), ("hermes", hermes_corpus),
                         ("year", year_corpus), ("expansive", expansive_corpus)):
        data = corpus.generate()
        questions = defaultdict(list)
        for q in data["questions"]:
            questions[q["thread"]].append(q)
        with closing(memory.connect(":memory:")) as db:
            start = time.perf_counter_ns()
            memory.install(db)
            install_ms = (time.perf_counter_ns() - start) / 1e6
            for thread in data["threads"]:
                key = f"{name}_{len(thread['turns'])}"
                sends, probes, optional = groups.setdefault(key, ([], [], Counter()))
                s, p, e = replay(db, thread, questions[thread["name"]], budget)
                sends.extend(s)
                probes.extend(p)
                optional.update(e)
            db.commit()
            storage[name] = dict(install_ms=round(install_ms, 4),
                                 sqlite_bytes=db.execute("PRAGMA page_count").fetchone()[0]
                                 * db.execute("PRAGMA page_size").fetchone()[0])
    results = {k: summarize(*v, budget, rates) for k, v in groups.items()}
    for name, omit in (("pooled", "year_360"), ("pilot_including_duplicate_year", None)):
        selected = [v for k, v in groups.items() if k != omit]
        results[name] = summarize([s for sends, _, _ in selected for s in sends],
                                  [p for _, probes, _ in selected for p in probes],
                                  sum((v[2] for v in selected), Counter()), budget, rates)
    return dict(budget=budget.public(), usable_input=budget.context - budget.max_output,
                rates_usd_per_million=asdict(rates), sqlite_by_corpus=storage, results=results,
                assumptions=[
                    "Synthetic sends across both splits. Pooled excludes the duplicate mixed year.",
                    "Raw replays all turns. Corrected drops superseded exchanges after the replacement "
                    "is stored. Suffix packs its longest recent run of complete exchanges under target. "
                    "Hot uses production recent_only. Lexical uses production retrieval without vectors.",
                    "Separate final-history probes use holdout where defined. Year checks source only.",
                    "Hits indicate supplied evidence. Absent with active notes does not imply a wrong answer.",
                    "Messages use Budget.measure. Output and optional text use Budget.count. No API calls.",
                    "Default chat rates: https://developers.openai.com/api/docs/models/gpt-5.4-mini",
                    "USD totals include identical scripted output. Overflow totals are hypothetical. "
                    "Paired counts require all methods to fit the usable input plus replies within reserve "
                    "on sends. Probe paired counts check only usable input. Savings are 100 * "
                    "(1 - lexical / baseline), undefined for zero baseline.",
                    "Ideal prefix discounts every matching leading whole message in the previous request "
                    "of this thread, including estimated framing. Ignores eligibility, routing, TTL and writes.",
                    "Lexical only. Extractive indexing uses no LLM. Optional plain embedding is separate "
                    "text volume assuming immediate indexing, no retries or rebuilds, sends only.",
                    "Timings include in-memory lexical build and append separately. SQLite allocation "
                    "includes indexes and traces. No disk sync, network, inference, tools, hidden reasoning "
                    "or hardware costs."
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-output", type=int, default=512)
    parser.add_argument("--target", type=int, default=0)
    for name, default in asdict(Rates()).items():
        parser.add_argument(f"--{name}-rate", type=float, default=default,
                            help=f"USD per million {name} tokens (default {default})")
    args = parser.parse_args()
    try:
        rates = Rates(**{k: getattr(args, k + "_rate") for k in asdict(Rates())})
        result = run(Budget(args.context, args.max_output, args.target), rates)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
