"""Evaluate a synthetic year via the application and real local embedding endpoint.

Example: python3 -m case_studies.year_evaluation --model MODEL --profile bge --output /tmp/bge-year.json
All data is synthetic. Indexing is deferred until history ingestion completes; normal queue and worker code performs embedding writes.
"""
import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import ledger, memory, recall, semantic
from flicker_chat.__main__ import Handler, initialize
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions
from .expansive_corpus import generate


def select_hits(hits, cutoff):
    """Apply the same inclusive full-precision threshold as semantic.search."""
    return [hit for hit in hits if hit["similarity_raw"] >= cutoff]


def drain_embedding_jobs(db, settings):
    """Drain the production queue on an idle connection for one vector space."""
    space = semantic.fingerprint(**settings)
    remaining_sql = "SELECT coalesce(sum(through_seq-done_seq),0) FROM vector_jobs WHERE space=?"
    pending = db.execute(remaining_sql, (space,)).fetchone()[0]
    batches = 0
    while pending:
        semantic.run_pending(db, settings, limit=8)
        remaining = db.execute(remaining_sql, (space,)).fetchone()[0]
        if remaining >= pending:
            raise RuntimeError('Embedding queue stalled or is in retry backoff')
        batches += 1
        if batches % 20 == 0:
            print(f'Indexed {batches} batches, {remaining} positions pending', file=sys.stderr, flush=True)
        pending = remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--profile', required=True, choices=['plain', 'bge', 'minilm', 'e5', 'qwen3', 'embeddinggemma'])
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--threshold', type=float, default=.5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    settings = dict(model=args.model, port=args.port, profile=args.profile,
                    revision='expansive-evaluation-v1', threshold=args.threshold)
    semantic.validate_settings(**settings)
    corpus = generate()
    fingerprint = hashlib.sha256(json.dumps(corpus, ensure_ascii=False, sort_keys=True,
                                              separators=(',', ':')).encode()).hexdigest()
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='flicker-chat-year-') as temp:
        path = Path(temp) / 'synthetic.sqlite3'
        initialize(path)
        with closing(memory.connect(path)) as db:
            handler = object.__new__(Handler)
            handler.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(Connection()),
                                             embedding=EmbeddingConnection(settings))
            session = 'a' * 32
            def call(action, key=None, **fields):
                handler.path = '/api/' + action
                revision = handler.server.sessions.get(session).revision
                return handler.dispatch(db, dict(thread=key, session=session, revision=revision,
                    embedding_revision=handler.server.embedding.revision, **fields))
            call('settings', provider='local', model='synthetic-chat', port=1234,
                 context=32768, max_output=512, target=0)
            scoring_budget = handler.server.sessions.get(session).budget
            threads, labels = {}, {}
            with patch('flicker_chat.semantic.search', return_value=[]), patch('flicker_chat.providers.generate') as generated:
                for thread in corpus['threads']:
                    key = call('new')['current']
                    threads[thread['name']] = key
                    labels[thread['name']] = {}
                    for turn in thread['turns']:
                        date = datetime.fromisoformat(turn['date'].replace('Z', '+00:00'))
                        if date.tzinfo is None:
                            date = date.replace(tzinfo=timezone.utc)
                        stamp = int(date.timestamp() * 1000)
                        generated.return_value = (turn['assistant'], None)
                        with patch('time.time_ns', side_effect=[stamp * 1000000, (stamp + 1500) * 1000000]):
                            row = call('send', key, text=turn['user'])['turns'][-1]
                        if (row['started_ms'], row['completed_ms'], row['provider'], row['model'], row['mode']) != (stamp, stamp + 1500, 'local', 'synthetic-chat', 'model'):
                            raise RuntimeError('Synthetic turn metadata differs from application writes')
                        if turn.get('label'):
                            labels[thread['name']][turn['label']] = (row['id'], row['seq'])
                        if turn.get('replaces'):
                            old = labels[thread['name']][turn['replaces']][0]
                            call('correct', key, older=old, newer=row['id'])
                    print(f"Wrote {thread['name']}: {len(thread['turns'])} turns", file=sys.stderr, flush=True)
            index_start = time.perf_counter()
            with closing(memory.connect(path)) as worker:
                drain_embedding_jobs(worker, settings)
            indexing_ms = (time.perf_counter()-index_start)*1000
            durations, details, cached = [], [], []
            scan_settings = dict(settings, threshold=-1.0)
            for i, q in enumerate(corpus['questions'], 1):
                key = threads[q['thread']]
                expected = labels[q['thread']].get(q.get('expected_label')) if q.get('expected_label') else None
                if q.get('expected_label') and expected is None:
                    raise RuntimeError('Unknown expected source label')
                direct, _ = recall.search(db, key, q['query'], limit=5)
                started = time.perf_counter()
                vector = semantic.search(db, key, q['query'], **scan_settings)
                durations.append((time.perf_counter()-started)*1000)
                cached.append((q, key, expected, direct, vector))
                if i % 100 == 0:
                    print(f'Evaluated {i}/{len(corpus["questions"])} questions', file=sys.stderr, flush=True)
            calibration = [item for item in cached if item[0]['split'] == 'calibration']
            negatives = [item for item in calibration if item[2] is None]
            positives = [item for item in calibration if item[2] is not None]
            if not negatives or not positives:
                raise RuntimeError('Calibration needs both positive and negative questions')
            # Production compares full precision cosine with >=. Select only valid
            # thresholds and report when the target cannot be met, including ties.
            candidates = sorted({-1.0, 1.0} | {math.nextafter(h['similarity_raw'], math.inf)
                for _,_,_,_,hits in negatives for h in hits
                if -1.0 <= math.nextafter(h['similarity_raw'], math.inf) <= 1.0})
            threshold = next((t for t in candidates if sum(
                any(h['similarity_raw'] >= t for h in hits)
                for _,_,_,_,hits in negatives) / len(negatives) <= .05), None)
            metrics = defaultdict(lambda: defaultdict(int))
            for q, key, expected, direct, raw_vector in cached:
                for label, cutoff in [('fixed', args.threshold)] + ([('calibrated', threshold)] if threshold is not None else []):
                    vector = select_hits(raw_vector, cutoff)
                    trace = memory.build(db, key, q['query'], budget=scoring_budget, vector_hits=vector)
                    lexical_ids = [hit['turn_id'] for hit in direct]
                    vector_ids = [hit['turn_id'] for hit in vector]
                    packed_ids = [hit['turn_id'] for hit in trace['active']] + [hit['turn_id'] for hit in trace['hot']]
                    original = memory.source(db, key, expected[0]) if expected else None
                    spans = [original[e['role']][e['start']:e['end']] for e in trace.get('evidence', []) if original and e['seq'] == original['seq']]
                    answer = q.get('expected_answer')
                    answer_in_span = bool(answer and any(answer.casefold() in span.casefold() for span in spans))
                    replaced = set(ledger.links(db, key))
                    for group in (f"{q['split']}:{label}:total", f"{q['split']}:{label}:{q['kind']}"):
                        m = metrics[group]; m['questions'] += 1
                        if expected:
                            m['positive'] += 1
                            m['lexical_at_5'] += expected[0] in lexical_ids
                            m['vector_at_5'] += expected[0] in vector_ids
                            m['hybrid_packed'] += expected[0] in packed_ids
                            m['answer_in_packed_span'] += answer_in_span
                        else:
                            m['negative'] += 1
                            m['vector_nonempty'] += bool(vector)
                            m['hybrid_active_nonempty'] += bool(trace['active'])
                        m['superseded_packed'] += bool(replaced.intersection(packed_ids))
                    details.append(dict(split=q['split'], cutoff=label, kind=q['kind'], thread=q['thread'],
                        query=q['query'], expected_label=q.get('expected_label'),
                        lexical_hit=bool(expected and expected[0] in lexical_ids),
                        vector_hit=bool(expected and expected[0] in vector_ids),
                        hybrid_packed=bool(expected and expected[0] in packed_ids), answer_in_packed_span=answer_in_span,
                        vector_scores=[h['similarity_raw'] for h in vector]))
            vectors = db.execute('SELECT count(*) FROM vector_data WHERE space=?', (semantic.fingerprint(**settings),)).fetchone()[0]
            sorted_times = sorted(durations)
            report = dict(evaluation_version=2, scoring_budget=scoring_budget.public(),
                          model=args.model, profile=args.profile, threshold=args.threshold,
                          dataset_sha256=fingerprint, calibrated_threshold=threshold, calibration_feasible=threshold is not None, calibration_negative_count=len(negatives),
                          query_prefix=semantic._PREFIXES[args.profile][0], embedding_revision=settings['revision'],
                          batch_size=8, conversations=len(threads),
                          turns=sum(len(t['turns']) for t in corpus['threads']),
                          vector_count=vectors, indexing_ms=round(indexing_ms, 1),
                          query_median_ms=round(statistics.median(durations), 1),
                          query_p95_ms=round(sorted_times[max(0, (len(sorted_times)*95+99)//100-1)], 1),
                          query_max_ms=round(max(durations), 1), metrics={k: dict(v) for k,v in metrics.items()},
                          details=details, elapsed_seconds=round(time.perf_counter()-start,1),
                          limitations='Synthetic prewritten history, mocked chat replies, deferred embedding queue; question set is not independent human data.')
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
            print(json.dumps({k:v for k,v in report.items() if k != 'details'}, indent=2))


if __name__ == '__main__':
    main()
