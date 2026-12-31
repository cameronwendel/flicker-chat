"""Measure local recall on deterministic synthetic conversations.

Run `python -B benchmark.py` or `python -B benchmark.py --json` from the repo root.
The benchmark uses in-memory SQLite and makes no network requests.
"""

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass

from flicker_chat import recall

ACTIVE = "workbench"
RELATED = "field-notes"
EXCHANGES = 1200
RECENT_WINDOW = 20
RESULT_LIMIT = 5


@dataclass(frozen=True)
class Case:
    category: str
    query: str
    expected: int | None
    thread_id: str = ACTIVE
    watched_turn: int | None = None


# IDs are synthetic chronological positions. Most answers predate the recent
# window, including the newer conflicting value. Two are recent controls.
MEMORIES = {
    23: (ACTIVE, "Where is the recovery key for BRK-504?", "In locker L-17 at the observatory."),
    68: (ACTIVE, "What are the Orchid migration dates?", "Schema freeze is May 12 and rollout is May 19."),
    104: (ACTIVE, "Which vendor handles calibration for Northwind?", "Tiller Instruments will calibrate Northwind."),
    192: (ACTIVE, "Where did we leave the vehicle?", "The sedan is in bay seven."),
    261: (ACTIVE, "What is the Harbor nightly export limit?", "Harbor nightly export limit: 600 records."),
    305: (ACTIVE, "How do I contact the treasurer?", "Office number: 555-0142."),
    413: (ACTIVE, "Where is the Juniper incident retrospective?", "Find the Juniper incident retrospective under Reliability Reports."),
    677: (RELATED, "What did we name the Fern weather station?", "The Fern weather station is called Little Fox."),
    720: (RELATED, "Where is the Zinnia permit?", "Permit ZIN-908 is in the annex binder."),
    784: (ACTIVE, "What is the Harbor nightly export limit?", "Harbor nightly export limit: 850 records, effective immediately."),
    1181: (ACTIVE, "Who owns the Bluejay backup?", "The Bluejay backup owner is Morgan."),
    1195: (ACTIVE, "What day is the Saffron planning meeting?", "The Saffron planning meeting is Thursday."),
}

CASES = (
    Case("exact reference", "BRK-504 recovery key", 23),
    Case("exact reference", "Juniper incident retrospective", 413),
    Case("recent reference", "Bluejay backup owner", 1181),
    Case("recent reference", "Saffron planning meeting", 1195),
    Case("related terms", "Orchid deployment schedule", 68),
    Case("related terms", "Northwind calibration contractor", 104),
    Case("no-overlap paraphrase", "Which parking spot has my automobile?", 192),
    Case("no-overlap paraphrase", "Telephone for our finance officer?", 305),
    Case("conflicting values", "Harbor nightly export limit", 784, watched_turn=261),
    Case("no answer", "quasar phylactery TZQ-9007", None),
    Case("no answer", "Orchid database encryption key", None),
    Case("thread isolation", "ZIN-908", None, watched_turn=720),
    Case("thread isolation", "Fern weather station", None, watched_turn=677),
    Case("thread control", "ZIN-908", 720, thread_id=RELATED),
)

DISTRACTORS = (
    ("When is the {name} deployment rehearsal?", "We booked room {number} for Tuesday."),
    ("Can you check the {name} calibration log?", "The readings were within range on unit {number}."),
    ("Where is the {name} incident timeline?", "See page {number} in the service log."),
    ("Did the {name} team rotate the database encryption key?", "Operations marked request {number} complete."),
    ("Who is handling the {name} inventory count?", "The afternoon crew will recount shelf {number}."),
    ("Is desk {number} reserved for the {name} workshop?", "The booking ends at four."),
    ("What is the {name} nightly import limit?", "The intake script caps the batch at {number}."),
    ("Has legal reviewed the {name} permit?", "The signed copy is in cabinet {number}."),
)
DISTRACTOR_NAMES = ("Aspen", "Birch", "Cedar", "Dogwood", "Elm", "Hickory", "Maple")
TOKEN = re.compile(r"[a-z0-9]+")


def tokens(value: str) -> set[str]:
    return set(TOKEN.findall(value.casefold()))


def build_corpus(db: sqlite3.Connection) -> tuple[list[tuple[int, set[str]]], dict[int, str]]:
    recall.install(db)
    recent = []
    threads = {}
    with db:
        for turn_id in range(1, EXCHANGES + 1):
            if turn_id in MEMORIES:
                thread_id, user, assistant = MEMORIES[turn_id]
            else:
                thread_id = RELATED if turn_id % 3 == 0 else ACTIVE
                user_template, assistant_template = DISTRACTORS[turn_id % len(DISTRACTORS)]
                fields = {"name": DISTRACTOR_NAMES[turn_id % len(DISTRACTOR_NAMES)], "number": 10000 + turn_id}
                user, assistant = user_template.format(**fields), assistant_template.format(**fields)
            recall.index_turn(db, thread_id, turn_id, user, assistant)
            threads[turn_id] = thread_id
            if thread_id == ACTIVE:
                recent.append((turn_id, tokens(f"{user} {assistant}")))
    return recent[-RECENT_WINDOW:], threads


def recent_search(recent: list[tuple[int, set[str]]], query: str) -> list[int]:
    query_terms = tokens(query)
    matches = [
        (len(query_terms & terms), turn_id)
        for turn_id, terms in recent
        if query_terms & terms
    ]
    return [turn_id for _, turn_id in sorted(matches, reverse=True)[:RESULT_LIMIT]]


def summarize(rows: list[dict], result_key: str) -> dict:
    answerable = [row for row in rows if row["expected"] is not None]
    unanswerable = [row for row in rows if row["expected"] is None]
    return {
        "top1": sum(row["expected"] in row[result_key][:1] for row in answerable),
        "top3": sum(row["expected"] in row[result_key][:3] for row in answerable),
        "answerable": len(answerable),
        "false_hits": sum(bool(row[result_key]) for row in unanswerable),
        "unanswerable": len(unanswerable),
    }


def run() -> dict:
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    try:
        recent, threads = build_corpus(db)
        rows = []
        for case in CASES:
            active, related = recall.search(db, case.thread_id, case.query, limit=RESULT_LIMIT)
            active_ids = [hit["turn_id"] for hit in active]
            related_ids = [hit["turn_id"] for hit in related]
            ranked = active_ids[:RESULT_LIMIT]
            rows.append({
                "category": case.category,
                "query": case.query,
                "thread_id": case.thread_id,
                "expected": case.expected,
                "ranked": ranked,
                "active": active_ids,
                "related": related_ids,
                "foreign_active": [turn_id for turn_id in active_ids if threads.get(turn_id) != case.thread_id],
                "foreign_related": [turn_id for turn_id in related_ids if threads.get(turn_id) != case.thread_id],
                "recent": recent_search(recent, case.query) if case.thread_id == ACTIVE else [],
                "watched_turn": case.watched_turn,
                "watched_turn_rank": (
                    ranked.index(case.watched_turn) + 1 if case.watched_turn in ranked else None
                ),
            })
    finally:
        db.close()

    active_rows = [row for row in rows if row["thread_id"] == ACTIVE]
    challenge_categories = {"no-overlap paraphrase", "conflicting values", "thread isolation"}
    standard = [row for row in active_rows if row["category"] not in challenge_categories]
    challenges = [row for row in active_rows if row["category"] in challenge_categories]
    return {
        "exchanges": EXCHANGES,
        "recent_window": RECENT_WINDOW,
        "result_limit": RESULT_LIMIT,
        "active_all": {"recall": summarize(active_rows, "ranked"), "recent": summarize(active_rows, "recent")},
        "active_standard": {"recall": summarize(standard, "ranked"), "recent": summarize(standard, "recent")},
        "active_challenges": {"recall": summarize(challenges, "ranked"), "recent": summarize(challenges, "recent")},
        "cross_thread_hits": {
            "active": sum(len(row["foreign_active"]) for row in rows),
            "related": sum(len(row["foreign_related"]) for row in rows),
        },
        "cases": rows,
    }


def format_scores(stats: dict) -> str:
    return (
        f"top-1 {stats['top1']}/{stats['answerable']}, "
        f"top-3 {stats['top3']}/{stats['answerable']}, "
        f"false hits {stats['false_hits']}/{stats['unanswerable']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print deterministic results as JSON")
    args = parser.parse_args()
    report = run()
    if args.json:
        print(json.dumps(report, indent=2))
        return

    print(f"{EXCHANGES} synthetic exchanges across two threads, scoring up to {RESULT_LIMIT} results per query")
    print(f"Baseline ranks token overlap within the {RECENT_WINDOW} newest exchanges in the workbench thread.")
    for name, label in (
        ("active_all", "All workbench cases"),
        ("active_standard", "Standard workbench cases"),
        ("active_challenges", "Challenge workbench cases"),
    ):
        print(f"\n{label}")
        print(f"  Recall  {format_scores(report[name]['recall'])}")
        print(f"  Recent  {format_scores(report[name]['recent'])}")

    leaks = report["cross_thread_hits"]
    print(f"\nCross-thread hits across all queries: {leaks['active']} active, {leaks['related']} related")

    print("\nPer-query results (turn IDs)")
    for row in report["cases"]:
        expected = row["expected"] if row["expected"] is not None else "none"
        print(f"  {row['category']} | {row['query']} | expected {expected}, returned {row['ranked']}")
        if row["watched_turn"] is not None:
            print(f"    Watched turn {row['watched_turn']} ranked {row['watched_turn_rank']}")

    print("\nThis small fixture measures retrieval. Answer accuracy and production performance need separate tests.")


if __name__ == "__main__":
    main()
