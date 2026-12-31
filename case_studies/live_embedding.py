"""Small, synthetic local embedding smoke evaluation. Never uses the user's database.

Run: python3 -m case_studies.live_embedding --model bge-small-en-v1.5-4bit --port 8000
"""
import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path
from contextlib import closing

from flicker_chat import memory, recall, semantic

CASES = [
    ('Reserve the east pier to record the foghorn away from wind.', 'Where will we capture the lighthouse horn?'),
    ('The ferry departs Alder Bay at seven in the morning.', 'What time does the boat leave Alder Bay?'),
    ('Mara Ellis has the spare headphones in a blue case.', 'Who has the backup earphones?'),
    ('The museum exhibition opens on Thursday at noon.', 'When does the gallery show begin?'),
    ('Pay the sound engineer 450 dollars after the final mix.', 'How much does the audio technician earn?'),
    ('A damaged bridge means we must drive by the southern road.', 'Why are we taking the south route?'),
    ('Keep the launch date private until the contract is signed.', 'When can we disclose the release date?'),
    ('The backup camera uses a 128 gigabyte memory card.', 'How large is the storage card for the spare camera?'),
    ('Use two low foghorn blasts followed by eight seconds of silence.', 'Describe the opening sound sequence.'),
    ('The recording permit expires on September 15.', 'When does permission to record run out?'),
]
NULLS = ['Who won the chess tournament?', 'What is the recipe for lentil soup?',
         'Which planet has the most moons?', 'What is the train ticket price?']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--profile', default='bge', choices=['plain', 'bge', 'minilm', 'e5', 'qwen3', 'embeddinggemma'])
    args = parser.parse_args()
    settings = dict(model=args.model, port=args.port, profile=args.profile, revision='synthetic-trial')
    with tempfile.TemporaryDirectory() as tmp, closing(memory.connect(Path(tmp) / 'evaluation.sqlite3')) as db:
        memory.install(db)
        with db:
            key = memory.create(db, 'Synthetic evaluation')
            foreign = memory.create(db, 'Synthetic unrelated')
            for note, _ in CASES:
                trace = memory.build(db, key, note)
                memory.append(db, key, note, '', trace, 'offline')
            for note in ('weather filler', 'second filler', 'third filler'):
                memory.append(db, key, note, '', memory.build(db, key, note), 'offline')
            for _, query in CASES:
                memory.append(db, foreign, 'Unrelated conversation: ' + query, '',
                              memory.build(db, foreign, query), 'offline')
        t = time.perf_counter()
        with db:
            count = semantic.backfill(db, key, **settings)
        index_ms = (time.perf_counter() - t) * 1000
        lexical, vector, hybrid, latencies = 0, 0, 0, []
        for target, (_, query) in enumerate(CASES, 1):
            lexical_hits, _ = recall.search(db, key, query, limit=5)
            t = time.perf_counter()
            vector_hits = semantic.search(db, key, query, **settings)
            latencies.append((time.perf_counter() - t) * 1000)
            trace = memory.build(db, key, query, vector_hits=vector_hits)
            lexical += target in [db.execute('SELECT seq FROM turns WHERE id=?', (h['turn_id'],)).fetchone()[0] for h in lexical_hits]
            vector += target in [db.execute('SELECT seq FROM turns WHERE id=?', (h['turn_id'],)).fetchone()[0] for h in vector_hits]
            hybrid += target in [h['seq'] for h in trace['active']]
        null_empty = 0
        null_matches = {}
        for query in NULLS:
            hits = semantic.search(db, key, query, **settings)
            null_empty += not bool(hits)
            if hits:
                null_matches[query] = [{"turn_id": hit["turn_id"], "score": round(hit["score"], 4)} for hit in hits]
        print(json.dumps(dict(model=args.model, profile=args.profile, source_turns=len(CASES),
                              indexed=count, index_ms=round(index_ms, 1), positives=len(CASES),
                              lexical_recall_at_5=lexical, vector_recall_at_5=vector,
                              hybrid_packed=hybrid, null_queries=len(NULLS), vector_abstentions=null_empty, null_matches=null_matches,
                              query_median_ms=round(statistics.median(latencies), 1),
                              query_max_ms=round(max(latencies), 1)), indent=2))

if __name__ == '__main__':
    main()
