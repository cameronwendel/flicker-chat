"""Frozen, network-free context and import checks. No model answers are generated."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

from flicker_chat import chat_imports, memory
from flicker_chat.budget import Budget
from . import evaluator as ev, import_continuation as imports

HERE = Path(__file__).parent
BUDGETS = {"tight": Budget(4096, target=512), "medium": Budget(8192, target=1024),
           "large": Budget(32768, target=4096), "bytes": Budget()}
PROVIDERS = ("Claude", "ChatGPT", "Open WebUI")


def verify_import(thread, provider):
    """Run the actual parser and database readback, preserving source-clock values."""
    messages = thread["messages"]
    fixture = imports.provider_fixture(provider, [(m["id"], m["role"], m["text"]) for m in messages])[0]
    expected = []
    previous = None
    for index, msg in enumerate(messages):
        mid, role = msg["id"], msg["role"]
        stamp = datetime.fromisoformat(msg["timestamp"].replace("Z", "+00:00")).timestamp()
        if provider == "Claude":
            role = "human" if role == "user" else role
            stamp = msg["timestamp"]
            fixture["chat_messages"][index].update(created_at=stamp, parent_message_uuid=previous)
        elif provider == "ChatGPT":
            fixture["mapping"][mid]["message"]["create_time"] = stamp
        else:
            fixture["chat"]["history"]["messages"][mid]["timestamp"] = stamp
        expected.append((mid, previous, role, msg["text"], stamp))
        previous = mid
    with closing(memory.connect(":memory:")) as db, db:
        memory.install(db)
        records = chat_imports.prepare(memory.encode([fixture]), "synthetic-source")
        saved = chat_imports.save(db, records, [0])
        source = chat_imports.search(db)["chats"][0]["id"]
        chat = chat_imports.read(db, source)
        actual = [(m["id"], m["parent_id"], m["role"], m["text"], m["timestamp"])
                  for m in chat["messages"]]
        if (saved["imported"] != 1 or chat["provider"] != provider or chat["warnings"]
                or chat["active_id"] != (None if provider == "Claude" else previous)
                or expected != actual or db.execute("SELECT count(*) FROM turns").fetchone()[0]):
            raise ValueError(f"Import fidelity failure: {provider}, {thread['id']}")
    return len(expected)


def summarize(records):
    statuses = Counter(r["span_status"] for r in records)
    scored = [r for r in records if r["span_status"] in ("all_supplied", "missing_or_clipped")]
    kinds = {}
    for kind in sorted({r["kind"] for r in scored}):
        group = [r for r in scored if r["kind"] == kind]
        kinds[kind] = [sum(r["span_status"] == "all_supplied" for r in group), len(group)]
    positives = [r for r in records if r["kind"] not in ("absent", "ambiguous")]
    all_positive = [sum(r["observed_acceptable_set_supplied"] for r in positives), len(positives)]
    return dict(queries=len(records), all_positive=all_positive, scored=len(scored), supplied=statuses["all_supplied"],
                statuses=dict(statuses), by_kind=kinds, used=sum(r["used"] for r in records),
                latest_intact=sum(r["latest_intact"] for r in records),
                last_two_intact=sum(r["last_two_intact"] for r in records))


def run(split):
    threads, digest = ev.read_corpus(HERE / "corpus.jsonl")
    errors, counts = ev.check_corpus(threads)
    review = ev.review_status(digest)
    missing = ev.completeness(counts, review)
    if errors or missing:
        raise ValueError(errors + missing)
    rows = [t for t in threads if t["split"] == split]
    if not rows:
        raise ValueError("Empty split")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
             (Path(__file__), Path(ev.__file__), Path(imports.__file__), HERE / "review.json")}
    result = dict(corpus_sha256=digest, harness_sha256=files, split=split,
                  production_source_sha256=ev.production_source_hashes(Path(memory.__file__).parent),
                  python=sys.version, sqlite=sqlite3.sqlite_version, answer_accuracy=None, billing=None,
                  imports={}, summary={}, observations={})
    with patch("socket.socket", side_effect=AssertionError("No network")):
        for provider in PROVIDERS:
            result["imports"][provider] = sum(verify_import(t, provider) for t in rows)
        # Counterfactual text replay drops explicit ledger operations. Provider
        # imports themselves stay quarantined and never enter native recall.
        plain = [dict(thread, corrections=[]) for thread in rows]
        for label, budget in BUDGETS.items():
            for mode, corpus in (("native", rows), ("recent", rows), ("text_only", plain)):
                records = ev.evaluate(corpus, budget, recent_only=mode == "recent")
                if any(r["error"] for r in records):
                    raise ValueError("Failed probe in " + label + "/" + mode)
                key = label + "/" + mode
                result["summary"][key] = dict(budget=budget.public(), **summarize(records))
                result["observations"][key] = {
                    r["probe_id"]: {k: r[k] for k in ("span_status", "observed_acceptable_set_supplied", "used", "latest_intact",
                                                     "last_two_intact", "prompt_sha256", "parts")}
                    for r in records}
    return result


def compare(before, after):
    for key in ("corpus_sha256", "harness_sha256", "split", "python", "sqlite", "imports"):
        if before[key] != after[key]:
            raise ValueError("Incompatible " + key)
    if before["observations"].keys() != after["observations"].keys():
        raise ValueError("Changed scenarios")
    changes = {}
    for scenario, old in before["observations"].items():
        new = after["observations"][scenario]
        if old.keys() != new.keys() or before["summary"][scenario]["budget"] != after["summary"][scenario]["budget"]:
            raise ValueError("Changed probes or budget")
        supplied = {p for p, v in old.items() if v["span_status"] == "all_supplied"}
        now = {p for p, v in new.items() if v["span_status"] == "all_supplied"}
        positives = {p for p, v in old.items() if v["span_status"] in
                     ("all_supplied", "missing_or_clipped", "unscored_not_expected")}
        before_hits = {p for p in positives if old[p]["observed_acceptable_set_supplied"]}
        after_hits = {p for p in positives if new[p]["observed_acceptable_set_supplied"]}
        changes[scenario] = dict(all_positive_gains=sorted(after_hits - before_hits),
                                 all_positive_losses=sorted(before_hits - after_hits),
                                 gains=sorted(now - supplied), losses=sorted(supplied - now),
                                 changed_prompts=sum(old[p]["prompt_sha256"] != new[p]["prompt_sha256"] for p in old),
                                 **{k: sum(new[p][k] - old[p][k] for p in old)
                                    for k in ("used", "latest_intact", "last_two_intact")})
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("dev", "holdout"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--against", type=Path)
    args = parser.parse_args()
    report = run(args.split)
    if args.against:
        report["changes"] = compare(json.loads(args.against.read_text(encoding="utf-8")), report)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report.get("changes", report["summary"]), indent=2))


if __name__ == "__main__":
    main()
