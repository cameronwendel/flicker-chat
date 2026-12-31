"""Replay fictional dialogue authored in batches by the Hermes mixture on OpenRouter.

The companion JSON stores the selected dialogues, probes and generating model.
The three reference models wrote independent stories. The aggregator received
their replies and contributed additional stories. IDs encode batch, advisor
number (or agg), and story. Dialogue is verbatim. Some questions were narrowed
and some answer spans extended, with previous values in original_queries and
original_answers. Ambiguous prompts that failed screening were omitted.
No model calls occur during replay. Probe labels are one-based. Dates, labels
and split are fixture metadata, independent of relative times in the text.

The two splits use separate theme families but share a generation prompt, model
pool and story structure. Results measure retrieval on synthetic conversations.
They cannot establish answer accuracy on independent human conversations.
Each correction probe tests only the changed decision. The harness supersedes
the whole second turn when replaying the sixth. Other details in turn two can
therefore disappear even if the speaker retained them. A passing correction
score says nothing about retention of these unaffected details.
"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path


def generate():
    stories = json.loads(Path(__file__).with_name("hermes_dialogues.json").read_text(encoding="utf-8"))
    threads, questions = [], []
    origin = datetime(2025, 1, 6, 9, tzinfo=timezone.utc)
    for index, story in enumerate(stories):
        name = f"Hermes {story['id']} · {story['title']}"
        start = origin + timedelta(days=index, minutes=index * 13 % 720)
        turns = []
        for position, (user, assistant) in enumerate(story["turns"], 1):
            stamp = start + timedelta(days=3 * (position - 1), minutes=position * 37)
            turns.append(dict(date=stamp.isoformat().replace("+00:00", "Z"),
                              label=f"t{position}", user=user, assistant=assistant,
                              replaces="t2" if position == 6 else None))
        change = next(q for position, q, _ in story["probes"] if position == 6)
        threads.append(dict(name=name, turns=turns, family=story["family"],
                            correction_scope=dict(older="t2", newer="t6", decision_query=change,
                                                  replay="whole_turn", tested="changed_value"),
                            author=story["author"], language=story["lang"]))
        common = dict(thread=name, split=story["split"])
        for position, query, answer in story["probes"]:
            if answer not in turns[position - 1]["user"]:
                raise ValueError(f"Missing answer text in {name}, turn {position}")
            questions.append(dict(**common, query=query, expected_label=f"t{position}",
                                  expected_answer=answer,
                                  kind="correction" if position == 6 else "answerable"))
        for key, kind in (("absent", "unanswerable"), ("ambiguous", "ambiguous")):
            if story.get(key):
                questions.append(dict(**common, query=story[key], expected_label=None,
                                      expected_answer=None, kind=kind))
    return dict(threads=threads, questions=questions)
