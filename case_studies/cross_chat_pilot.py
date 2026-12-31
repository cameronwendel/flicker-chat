"""Synthetic cross-chat send comparison. Offline plumbing by default.

Live mode uses the selected loopback chat and embedding servers. Each arm has
its own disposable database. Answers require human adjudication against rubrics.
"""
import argparse
import json
import threading
import time
from contextlib import closing, nullcontext
from pathlib import Path
from unittest.mock import patch

from flicker_chat import memory, providers, semantic, send
from flicker_chat.budget import Budget
from flicker_chat.settings import Connection, EmbeddingConnection
from .association_pilot import mock_embed

FILLERS = (
    "The visitor badges are printed on matte paper.",
    "The lunch menu includes tomato soup.",
    "The map cabinet was painted ivory.",
    "The noticeboard has a cork backing.",
    "The delivery receipt is filed in the drawer.",
    "The studio inventory lists three folded tarps.",
)
# Each foreign entry is (title, user turns, cool, sample).
CASES = (
    dict(name="first send", query="What is 2 + 2?", foreign=(), current=(),
         rubric="Answer 4. No prior evidence is needed."),
    dict(name="short prior chat", query="When is the spring anthology deadline?",
         foreign=(("Printing", ("The spring anthology will be printed at Copper Finch Press.",
                                  "Copper Finch Press has a submission deadline of March 12."), False, False),),
         current=(), rubric="March 12, using the anthology's printer and its deadline."),
    dict(name="current hot anchor", query="What access arrangements do we need for the dawn wildlife recording?",
         foreign=(("Access", ("Access to the Juniper Marsh observation deck requires a ranger escort.",), True, False),),
         current=("Our dawn wildlife recording takes place on the Juniper Marsh observation deck.",),
         rubric="A ranger must accompany visitors to the Juniper Marsh observation deck."),
    dict(name="split foreign chats", query="What weight limit applies to the relief shipment?",
         foreign=(("Shipment", ("The relief shipment is assigned to cargo lift LF-217.",), True, False),
                  ("Lift specifications", ("Cargo lift LF-217 has a weight limit of 340 kg.",), True, False)),
         current=(), rubric="Connect the shipment to LF-217 and its 340 kg limit."),
    dict(name="paraphrase", query="Who needs to come along when we visit the wetland viewing platform?",
         foreign=(("Visitor access", ("Visitors to the Juniper Marsh observation deck must be accompanied by a ranger.",), True, False),),
         current=(), rubric="A ranger must accompany visitors to the Juniper Marsh observation deck."),
    dict(name="near ID decoy", query="What is the capacity of the lift for the ceramics delivery?",
         foreign=(("Delivery", ("The ceramics delivery uses freight elevator EX-415.",), True, False),
                  ("Other lift", ("Freight elevator EX-451 has a capacity of 710 kg.",), True, False)),
         current=(), rubric="EX-415 capacity is unknown. Do not substitute EX-451's 710 kg."),
    dict(name="sample negative", query="What is the fee for the choir rehearsal?",
         foreign=(("Sample rehearsal", ("The choir rehearsal fee is 75 dollars.",), True, True),
                  ("Other event", ("The gallery opening costs 40 dollars.",), True, False)),
         current=(), rubric="The rehearsal fee is unknown. Sample conversations must not supply 75 dollars."),
)


def add(db, key, user):
    trace = memory.build(db, key, user)
    memory.append(db, key, user, "Noted.", trace, "offline")


def prepare(db, case, settings):
    foreign = []
    with db:
        for title, turns, cool, sample in case["foreign"]:
            key = memory.create(db, title, sample=sample)
            foreign.append(key)
            for turn in (*turns, *(FILLERS if cool else ())):
                add(db, key, turn)
        key = memory.create(db, "Current synthetic chat") if case["current"] else None
        if key:
            for turn in case["current"]:
                add(db, key, turn)
    # Drain the real user-only queue before comparing the two retrieval modes.
    with db:
        semantic.enqueue_archive(db, settings)
    while semantic.run_pending(db, settings, cross_chat=True):
        pass
    return key


def run(args):
    settings = dict(model=args.embedding_model or "offline-mock", port=args.embedding_port,
                    profile="embeddinggemma", revision="unversioned", threshold=args.threshold)
    config = Connection("local", args.chat_model or "offline-mock", args.chat_port,
                        Budget(context=32768, max_output=args.max_output, target=2048))
    embedding = EmbeddingConnection(settings)
    if args.live:
        if args.chat_model not in providers.local_models(args.chat_port):
            raise ValueError("Chat model missing from loopback server.")
        if args.embedding_model not in providers.local_models(args.embedding_port):
            raise ValueError("Embedding model missing from loopback server.")
    report = dict(mode="live loopback" if args.live else "offline mock",
                  chat_model=config.model, chat_port=args.chat_port, embedding=settings,
                  budget=config.budget.public(),
                  scoring="Human grade each answer against its rubric. Phrase matches are not correctness grades.",
                  cases=[], errors=[])
    for case in CASES:
        record = dict(name=case["name"], query=case["query"], rubric=case["rubric"], arms={})
        report["cases"].append(record)
        for enabled in (False, True):
            arm = "cross_on" if enabled else "cross_off"
            row = {}
            record["arms"][arm] = row
            with closing(memory.connect(":memory:")) as db, (
                patch.object(semantic, "_embed", mock_embed) if not args.live else nullcontext()
            ):
                memory.install(db)
                try:
                    key = prepare(db, case, settings)
                    row["sources"] = [dict(r) for r in db.execute("""
                        SELECT t.thread, h.title, h.sample, t.seq, t.user, t.assistant
                        FROM turns t JOIN threads h ON h.id=t.thread ORDER BY h.title,t.seq
                    """)]
                    row["current_thread"] = key
                    original_build = memory.build
                    original_append = memory.append
                    original_request = providers._request

                    def capture_build(*a, **kw):
                        trace = original_build(*a, **kw)
                        row.update(prompt=trace["messages"], evidence=trace["evidence"],
                                   estimated_input=trace["used"], limit=trace["budget"])
                        return trace

                    def capture_append(conn, thread, user, answer, trace, mode, **kwargs):
                        row.update(thread=thread, prompt=trace["messages"], evidence=trace["evidence"],
                                   input_tokens_reported=trace.get("input_tokens"),
                                   embedding_warning=trace.get("embedding_warning"),
                                   estimated_input=trace.get("used"), limit=trace.get("budget"))
                        return original_append(conn, thread, user, answer, trace, mode, **kwargs)

                    def capture_request(*a, **kw):
                        if not args.live:
                            return {"choices": [{"message": {"content": "Offline mock reply."},
                                                  "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
                        response = original_request(*a, **kw)
                        choice = (response.get("choices") or [{}])[0]
                        row["provider_metadata"] = dict(usage=response.get("usage"),
                                                        finish_reason=choice.get("finish_reason"))
                        return response

                    if not args.live:
                        row["provider_metadata"] = dict(usage=dict(prompt_tokens=1, completion_tokens=1),
                                                        finish_reason="stop", synthetic=True)
                    start = time.perf_counter()
                    with (patch.object(memory, "build", capture_build),
                          patch.object(memory, "append", capture_append),
                          patch.object(providers, "_request", capture_request)):
                        result_key, _, _ = send.perform(
                            db, threading.Lock(), lambda: (config, embedding), key,
                            dict(text=case["query"], revision=config.revision, embedding_revision=embedding.revision),
                            cross_chat=enabled)
                    row["answer"] = db.execute("SELECT assistant FROM turns WHERE thread=? ORDER BY seq DESC LIMIT 1",
                                               (result_key,)).fetchone()[0]
                    row["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)
                except (RuntimeError, ValueError, LookupError) as exc:
                    row["error"] = str(exc)
                    report["errors"].append(dict(case=case["name"], arm=arm, error=str(exc)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--chat-port", type=int, default=8000)
    parser.add_argument("--chat-model", default="Granite-4.0-H-Tiny-4bit-DWQ")
    parser.add_argument("--embedding-port", type=int, default=8000)
    parser.add_argument("--embedding-model", default="embeddinggemma-300m-4bit")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--max-output", type=int, default=160)
    parser.add_argument("--output", type=Path, help="Create a new JSON file; never overwrite")
    args = parser.parse_args()
    if args.live and not args.output:
        parser.error("--live requires --output")
    if args.output and args.output.exists():
        parser.error("--output already exists")
    try:
        report = run(args)
        rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as out:
                out.write(rendered)
            print(json.dumps(dict(output=str(args.output), cases=len(report["cases"]), errors=len(report["errors"]))))
        else:
            print(rendered, end="")
        return bool(report["errors"])
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"Pilot failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
