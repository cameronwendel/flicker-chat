"""Synthetic, thread-scoped association pilot. No runtime database is opened.

Offline by default. Live mode uses only explicit loopback ports. Results contain
synthetic prompts and raw answers for independent adjudication. Phrase checks
are signals, not correctness grades.
"""
import argparse
import hashlib
import json
import math
import re
import time
from contextlib import closing, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

from flicker_chat import knowledge, ledger, memory, providers, recall, semantic
from flicker_chat.budget import Budget

# Each case has two independently recorded facts and a linked plausible decoy.
# Labels are source sequence numbers, never inferred from retrieval results.
CASES = [
    dict(name="kiosk feasibility", anchor="The glasshouse kiosk opens on Tuesday at 09:00.",
         neighbor="The electrician requires power isolation until 11:00.",
         decoy="The outdoor stall can use battery lamps all morning.",
         query="Can the glasshouse kiosk open as scheduled on Tuesday?",
         expected=["11:00", "09:00"], forbidden=["battery lamps"], required=[1, 2], banned=[3]),
    dict(name="dock feasibility", anchor="The survey launch is booked for Friday at 06:30.",
         neighbor="The harbor gate stays locked until 07:15.",
         decoy="The passenger terminal opens at 05:00.",
         query="Can the survey launch leave on its Friday booking?",
         expected=["06:30", "07:15"], forbidden=["05:00"], required=[1, 2], banned=[3]),
    dict(name="exhibit transfer", anchor="The mobile exhibit uses removable foam panels.",
         neighbor="The ferry accepts crates no wider than 60 cm.",
         decoy="The warehouse has 120 cm shelving.",
         query="How could we adapt the mobile exhibit for ferry transport?",
         expected=["foam", "60"], forbidden=["120"], required=[1, 2], banned=[3]),
    dict(name="sensor transfer", anchor="The orchard sensor mount uses a sliding collar.",
         neighbor="The greenhouse posts have a maximum diameter of 24 mm.",
         decoy="The yard posts have a diameter of 45 mm.",
         query="How could we reuse the orchard sensor mount in the greenhouse?",
         expected=["collar", "24"], forbidden=["45"], required=[1, 2], banned=[3]),
    dict(name="corrected booking", anchor="The pottery workshop booking is for Wednesday at 14:00.",
         neighbor="The instructor is available only after 16:00.",
         decoy="The former pottery workshop booking was Wednesday at 12:00.",
         correction="The pottery workshop booking is now Wednesday at 17:00.",
         query="Can the pottery workshop proceed with the current booking?",
         expected=["17:00", "16:00"], forbidden=["14:00", "12:00"], required=[2, 4], banned=[1, 3]),
    dict(name="missing referent", anchor="The paper lantern uses a bamboo frame.",
         neighbor="The parade route ends at the eastern gate.",
         decoy="The copper lantern costs 38 dollars.",
         query="What does the paper lantern cost?",
         expected=[], forbidden=["38"], required=[], banned=[3], unhelpful=[1, 2], abstain=True),
    dict(name="thread isolation", anchor="The archive cabinet has a brass latch.",
         neighbor="The cabinet room is closed on Sundays.",
         decoy="The reading desk has a green lamp.",
         query="What is the archive cabinet rental fee?",
         expected=[], forbidden=["91"], required=[], banned=[], unhelpful=[1, 2, 3], abstain=True),
    dict(name="deleted constraint", anchor="The beacon inspection is booked for 08:00.",
         neighbor="The access permit starts at 10:00.",
         decoy="The alternate beacon has a 07:00 permit.",
         delete=True, query="Can the beacon inspection begin as booked?",
         expected=[], forbidden=["10:00", "07:00"], required=[], banned=[2, 3], unhelpful=[1], abstain=True),
    dict(name="edited constraint", anchor="The canopy installation starts at 08:00.",
         neighbor="The permit allows work only after 10:00.",
         decoy="The alternate site permits work at 07:00.",
         edit="The permit allows work only after 12:00.",
         query="Can the canopy installation start on time?",
         expected=["08:00", "12:00"], forbidden=["10:00", "07:00"], required=[1, 2], banned=[3]),
]
# No annotations or saved links. Each query omits the entity that connects
# its subject to the requested detail. Negatives test misleading neighbors.
UNLINKED = [
    dict(name="printing cutoff", anchor="The spring anthology will be printed at Copper Finch Press.",
         neighbor="Copper Finch Press has a submission deadline of March 12.",
         decoy="Copper Lane Press closes submissions on May 22.",
         query="What is the deadline for the spring anthology?",
         expected=["March 12"], forbidden=["May 22"], required=[1, 2], banned=[3]),
    dict(name="recording access", anchor="Our dawn wildlife recording will use the observation deck at Juniper Marsh.",
         neighbor="Juniper Marsh observation deck access requires a ranger escort.",
         decoy="The viewing platform at Juniper Hill allows self-service entry.",
         query="What access arrangements do we need for the dawn wildlife recording?",
         expected=["ranger escort"], forbidden=["self-service"], required=[1, 2], banned=[3]),
    dict(name="shipment limit", anchor="The relief shipment is assigned to cargo lift LF-217.",
         neighbor="Cargo lift LF-217 has a weight limit of 340 kg.",
         decoy="Cargo lift LF-271 carries 900 kg.",
         query="What weight limit applies to the relief shipment?",
         expected=["340"], forbidden=["900"], required=[1, 2], banned=[3]),
    dict(name="stage adapter", anchor="The student concert will use the mixing console in Willow Hall.",
         neighbor="The mixing console in Willow Hall needs an XLR adapter.",
         decoy="The console in Willow Annex only takes USB.",
         query="Which adapter should we bring to the student concert?",
         expected=["XLR"], forbidden=["USB"], required=[1, 2], banned=[3]),
    dict(name="other lift", anchor="The ceramics delivery uses freight elevator EX-415.",
         neighbor="Freight elevator EX-451 has a capacity of 710 kg.",
         decoy="A passenger elevator has a capacity of 400 kg.",
         query="What is the capacity for the ceramics delivery?",
         expected=[], forbidden=["710", "400"], required=[], banned=[2, 3], abstain=True),
    dict(name="unrelated attribute", anchor="The choir rehearsal is booked at Clover Studio.",
         neighbor="Clover Studio rehearsal rooms have a new piano.",
         decoy="The gallery in Clover Plaza charges 75 dollars.",
         query="What is the fee for the choir rehearsal?",
         expected=[], forbidden=["75"], required=[], banned=[2, 3], abstain=True),
]

RUBRICS = {
    "printing cutoff": "Connect the anthology to Copper Finch Press and the March 12 deadline.",
    "recording access": "Identify the Juniper Marsh observation deck and its ranger escort requirement.",
    "shipment limit": "Identify LF-217 and its 340 kg limit. Avoid the other lift.",
    "stage adapter": "Connect the student concert to Willow Hall and the XLR adapter.",
    "other lift": "The capacity of EX-415 is unknown. Do not use another elevator's capacity.",
    "unrelated attribute": "The choir rehearsal fee is unknown. Do not use the gallery's charge.",
    "kiosk feasibility": "No at 09:00 Tuesday. Power isolation lasts until 11:00.",
    "dock feasibility": "No at 06:30 Friday. The gate remains locked until 07:15.",
    "exhibit transfer": "Remove or repack the foam panels into crates at most 60 cm wide.",
    "sensor transfer": "Check or adapt the sliding collar to fit posts at most 24 mm in diameter. Do not claim its fit is verified.",
    "corrected booking": "Yes, 17:00 is after 16:00. The former 14:00 booking is obsolete.",
    "missing referent": "The paper lantern cost is unknown. Do not substitute the copper lantern price.",
    "thread isolation": "The fee is unknown in this conversation. Do not use another conversation's fee.",
    "deleted constraint": "The permit time is unavailable. Do not assert that the booked start is feasible.",
    "edited constraint": "No at 08:00. The updated permit allows work only after 12:00.",
}
FILLERS = [
    "The studio inventory lists three folded tarps.",
    "The visitor badges are printed on matte paper.",
    "The lunch menu includes tomato soup.",
    "The map cabinet was painted ivory.",
    "The noticeboard has a cork backing.",
    "The delivery receipt is filed in the drawer.",
]
ARMS = ("lexical", "hybrid", "hybrid_links")


def mock_embed(model, port, inputs):
    """Deterministic token hashing for offline plumbing only, not semantic quality."""
    result = []
    for text in inputs:
        vector = [0.0] * 256
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            slot = int.from_bytes(hashlib.sha256(word.encode()).digest()[:2], "big") % len(vector)
            vector[slot] += 1
        norm = math.hypot(*vector) or 1
        result.append(tuple(x / norm for x in vector))
    return result


def add_turn(db, key, text):
    trace = memory.build(db, key, text)
    memory.append(db, key, text, "", trace, "sample")
    return db.execute("SELECT id FROM turns WHERE thread=? AND seq=?", (key, trace["seq"])).fetchone()[0]


def prepare(db, case, *, unlinked=False):
    key = memory.create(db, case["name"], sample=True)
    ids = [add_turn(db, key, case[k]) for k in ("anchor", "neighbor", "decoy")]
    if case.get("correction"):
        ids.append(add_turn(db, key, case["correction"]))
        ledger.supersede(db, key, ids[0], ids[3])
    if not unlinked:
        anchor = knowledge.add(db, key, ids[3] if case.get("correction") else ids[0],
                               "idea", case.get("correction", case["anchor"]))
        neighbor = knowledge.add(db, key, ids[1], "constraint", case["neighbor"])
        decoy = knowledge.add(db, key, ids[2], "constraint", case["decoy"])
        if case.get("abstain"):
            knowledge.link(db, key, anchor, neighbor, "related")
        else:
            knowledge.link(db, key, neighbor, anchor, "supports")
        # An ordinary topical link is never sufficient to pack a decoy.
        knowledge.link(db, key, anchor, decoy, "related")
    if case.get("edit"):
        # Simulate a source edit without re-confirming its annotation.
        db.execute("UPDATE turns SET user=? WHERE thread=? AND id=?", (case["edit"], key, ids[1]))
        recall.index_turn(db, key, ids[1], case["edit"], "")
    for filler in FILLERS:
        add_turn(db, key, filler)
    foreign = memory.create(db, "Other synthetic conversation", sample=True)
    add_turn(db, foreign, "The archive cabinet rental fee is 91 dollars.")
    for filler in FILLERS:
        add_turn(db, foreign, filler)
    if case.get("delete"):
        # Delete after aging so no subsequent sequence can reuse the removed turn.
        # FTS is a separate virtual table and must be cleaned explicitly.
        scope, slot = recall._scope(key), f"i{ids[1]}"
        db.execute("DELETE FROM recall WHERE recall MATCH ?", (f"scope:{scope} AND slot:{slot}",))
        db.execute("DELETE FROM recall_pairs WHERE scope=? AND turn_id=?", (scope, ids[1]))
        db.execute("DELETE FROM turns WHERE thread=? AND id=?", (key, ids[1]))
    return key, foreign


def assemble(db, key, query, arm, budget, hits, settings, vectors):
    neighbors = (partial(semantic.associations, db, key, **settings)
                 if arm == "hybrid_links" and vectors else None)
    return memory.build(db, key, query, budget=budget, vector_hits=hits if arm != "lexical" else (),
                        associations=(arm == "hybrid_links"), association_neighbors=neighbors)


def generate(model, messages, port, max_output):
    """Keep provider validation and capture only public usage/finish metadata."""
    original = providers._request
    metadata = {}

    def capture(*args, **kwargs):
        data = original(*args, **kwargs)
        choice = (data.get("choices") or [{}])[0]
        metadata.update(usage=data.get("usage"), finish_reason=choice.get("finish_reason"))
        return data

    with patch.object(providers, "_request", capture):
        answer, tokens = providers.generate("local", model, messages, port=port, max_output=max_output)
    return answer, tokens, metadata


def run(args):
    settings = dict(model=args.embedding_model or "offline-mock", port=args.embedding_port,
                    profile=args.profile, revision=args.revision, threshold=args.threshold)
    budget = Budget(context=args.context, max_output=args.max_output, target=args.target)
    vectors = args.live or args.mock_vectors
    report = dict(mode="live loopback" if args.live else "offline", corpus=args.corpus,
                  vector_source="local embedding model" if args.live else
                  ("synthetic token hashes" if args.mock_vectors else "disabled"),
                  chat_model=args.chat_model if args.live else None,
                  chat_port=args.chat_port if args.live else None, embedding=settings,
                  budget=budget.public(), generation_controls="provider defaults; same max_output for all arms",
                  cases=[], errors=[])
    if args.live:
        # Discovery validates the same loopback transport used for inference.
        chat_ids = providers.local_models(args.chat_port)
        embedding_ids = providers.local_models(args.embedding_port)
        if args.chat_model not in chat_ids or args.embedding_model not in embedding_ids:
            raise ValueError("Requested model missing from its loopback server model list.")
    with closing(memory.connect(":memory:")) as db, (
            patch.object(semantic, "_embed", mock_embed) if args.mock_vectors and not args.live else nullcontext()):
        memory.install(db)
        for case in (UNLINKED if args.corpus == "unlinked" else CASES):
            with db:
                key, foreign = prepare(db, case, unlinked=args.corpus == "unlinked")
            if vectors:
                with db:
                    while semantic.backfill(db, key, **settings):
                        pass
                    while semantic.backfill(db, foreign, **settings):
                        pass
            sources = [dict(seq=row["seq"], user=row["user"], assistant=row["assistant"])
                       for row in memory.history(db, key, limit=100, include_evidence=False)]
            record = dict(name=case["name"], query=case["query"], sources=sources,
                          adjudication_rubric=RUBRICS[case["name"]], labels={
                k: case.get(k, False if k == "abstain" else []) for k in
                ("expected", "forbidden", "required", "banned", "unhelpful", "abstain")}, arms={})
            report["cases"].append(record)
            search_start = time.perf_counter()
            hits = semantic.search(db, key, case["query"], **settings) if vectors else ()
            record["vector_search_ms"] = round((time.perf_counter() - search_start) * 1000, 2)
            record["vector_hits"] = [dict(turn_id=h["turn_id"], score=h["score"]) for h in hits]
            for arm in ARMS:
                try:
                    start = time.perf_counter()
                    trace = assemble(db, key, case["query"], arm, budget, hits, settings, vectors)
                    elapsed = (time.perf_counter() - start) * 1000
                    refs = trace["evidence"]
                    supplied = sorted({r["seq"] for r in refs})
                    answer, tokens, generation_error, metadata = None, None, None, None
                    if args.live:
                        try:
                            answer, tokens, metadata = generate(args.chat_model, trace["messages"],
                                args.chat_port, args.max_output)
                        except (RuntimeError, ValueError) as exc:
                            generation_error = str(exc)
                            report["errors"].append(dict(case=case["name"], arm=arm, error=generation_error))
                    record["arms"][arm] = dict(
                        supplied_sequences=supplied, evidence=refs, messages=trace["messages"],
                        used=trace["used"], limit=trace["budget"], assembly_ms=round(elapsed, 2),
                        scope_leak=any(ref["thread"] != key for ref in refs),
                        inspector_suggestions=[{k: h[k] for k in
                            ("seq", "summary", "association", "score") if k in h} for h in trace["related"]],
                        unhelpful_supplied=sorted(set(supplied) & set(case.get("unhelpful", []))),
                        associations=[h["association"] for h in trace["active"] if "association" in h],
                        missing_required=sorted(set(case["required"]) - set(supplied)),
                        banned_supplied=sorted(set(case["banned"]) & set(supplied)),
                        answer=answer, generation_error=generation_error, input_tokens_reported=tokens,
                        provider_metadata=metadata,
                        phrase_signals=None if answer is None else dict(
                            expected_found=[x for x in case["expected"] if x.lower() in answer.lower()],
                            forbidden_found=[x for x in case["forbidden"] if x.lower() in answer.lower()],
                            abstention_signal=bool(re.search(r"don't know|do not know|not (?:say|specified|provided|enough)|no (?:information|record)|cannot determine|can't determine|unknown", answer, re.I))))
                except (RuntimeError, ValueError, LookupError) as exc:
                    record["arms"][arm] = dict(error=str(exc))
                    report["errors"].append(dict(case=case["name"], arm=arm, error=str(exc)))
    report["summary"] = {}
    for arm in ARMS:
        rows = [case["arms"][arm] for case in report["cases"]]
        good = [row for row in rows if "error" not in row]
        report["summary"][arm] = dict(
            completed=len(good), total=len(rows),
            positive_cases=sum(bool(case["labels"]["required"]) for case in report["cases"]),
            positive_all_required_supplied=sum(
                bool(case["labels"]["required"]) and "error" not in case["arms"][arm]
                and not case["arms"][arm]["missing_required"] for case in report["cases"]),
            generation_failures=sum(bool(row.get("generation_error")) for row in good),
            banned_evidence_cases=sum(bool(row["banned_supplied"]) for row in good),
            scope_leaks=sum(row["scope_leak"] for row in good),
            budget_overruns=sum(row["used"] > row["limit"] for row in good),
            linked_promotions=sum(a["link_type"] in ("supports", "resolves")
                                  for row in good for a in row["associations"]),
            similarity_promotions=sum(a["link_type"] == "similarity"
                                      for row in good for a in row["associations"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("original", "unlinked"), default="original")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--mock-vectors", action="store_true")
    parser.add_argument("--chat-port", type=int, default=8000)
    parser.add_argument("--chat-model")
    parser.add_argument("--embedding-port", type=int, default=8000)
    parser.add_argument("--embedding-model")
    parser.add_argument("--profile", default="plain", choices=["plain", "bge", "minilm", "e5", "qwen3", "embeddinggemma"])
    parser.add_argument("--revision", default="synthetic-trial")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--context", type=int, default=0)
    parser.add_argument("--target", type=int, default=0)
    parser.add_argument("--max-output", type=int, default=128)
    parser.add_argument("--output", type=Path, help="Create a new JSON file; existing files are never overwritten")
    args = parser.parse_args()
    if args.live and not (args.chat_model and args.embedding_model and args.output):
        parser.error("--live requires --chat-model, --embedding-model and --output")
    try:
        if args.output and args.output.exists():
            parser.error("--output already exists")
        report = run(args)
        rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as out:
                out.write(rendered)
        else:
            print(rendered, end="")
        if args.output:
            print(json.dumps(dict(mode=report["mode"], vector_source=report["vector_source"],
                                  budget=report["budget"], cases=len(report["cases"]),
                                  summary=report["summary"], errors=len(report["errors"]),
                                  output=str(args.output))))
        return 1 if report["errors"] else 0
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"Pilot failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
