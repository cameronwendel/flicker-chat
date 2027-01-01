"""Show how a correction changes recall in a disposable North Point chat."""

import threading
from contextlib import closing

from . import ledger, memory, send
from .settings import Connection, EmbeddingConnection


def run():
    question = "Where should we record the foghorn to avoid wind noise?"
    config = Connection(provider="offline")
    embedding = EmbeddingConnection()
    writer = threading.Lock()

    with closing(memory.connect(":memory:")) as db:
        with db:
            memory.install(db)
            key = memory.seed(db)

        def submit(text):
            trace = {}
            data = dict(text=text, revision=config.revision, embedding_revision=embedding.revision)
            send.perform(db, writer, lambda: (config, embedding), key, data, live_preview=trace)
            return trace

        def recall():
            print(f"\n  {question}")
            trace = submit(question)
            if not trace["active"]:
                raise RuntimeError("North Point recall returned no older source.")
            hit = trace["active"][0]
            print(f"  Turn {hit['seq']}  “{hit['question']}”")
            return hit

        print(memory.thread(db, key)["title"])
        print("Recall only · The sample replies are prewritten. No model runs.")
        print("\n1. Find the original decision.")
        original = recall()

        print("\n2. Mark the old decision as replaced.")
        submit("Move the recorder to the sheltered west steps.")
        replacement = memory.history(db, key, limit=1)[0]
        with db:
            ledger.supersede(db, key, original["turn_id"], replacement["id"])
        print(f"\n  Turn {replacement['seq']}  “{replacement['user']}”")
        print(f"  This replaces turn {original['seq']} and keeps the original in the archive.")

        # Move the correction out of recent context so the old wording has
        # to lead back to the replacement through the correction link.
        for note in ("Pack a dry bag for the camera.", "Label the spare cables.", "Bring the tide chart."):
            submit(note)
        print("\n3. After three unrelated notes, ask the same question.")
        current = recall()
        if current["turn_id"] != replacement["id"] or current.get("replaces") != original["seq"]:
            raise RuntimeError("North Point recall did not follow the correction link.")
        print(f"  Flicker followed the correction from turn {original['seq']} to turn {current['seq']}.")

    print("\nDemo complete. Your chat archive was never opened.")
