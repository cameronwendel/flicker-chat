"""Compare synthetic full history, lexical recall and optional embedding recall.

No model calls by default. Phrase checks are review signals, not accuracy.
"""
import argparse
from contextlib import closing, ExitStack
from datetime import datetime
from functools import partial
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from case_studies import independent_corpus
from case_studies.__main__ import load_cases, populate_thread, answer_check
from case_studies.expansive_eval import drain_embedding_jobs
from flicker_chat import evidence, ledger, memory, providers, recall, semantic
from flicker_chat.__main__ import Handler
from flicker_chat.budget import Budget
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


def compare(case, budget, *, model=None, port=8000, index=0, diagnostics=False):
    with ExitStack() as stack:
        db = stack.enter_context(closing(memory.connect(':memory:')))
        memory.install(db)
        with db:
            key = memory.create(db, case['id'], sample=True)
            names = populate_thread(db, key, case['archive'], case.get('tail', 8))
            if 'other_thread' in case:
                other = memory.create(db, 'Other thread', sample=True)
                populate_thread(db, other, case['other_thread'], case.get('other_tail', 8))
            mapping = {name: turn_id for turn_id, name in names.items()}
            for old, new in case.get('supersedes', []):
                ledger.supersede(db, key, mapping[old], mapping[new])
        if case.get('restart', False):
            recovered = stack.enter_context(closing(memory.connect(':memory:')))
            db.backup(recovered)
            db.close()
            db = recovered
        return _compare_thread(db, key, names, case, budget, model=model, port=port, index=index,
                               diagnostics=diagnostics)


def _hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _prompt_hashes(messages):
    return (hashlib.sha256(memory.encode(messages)).hexdigest(),
            [hashlib.sha256(memory.encode(m)).hexdigest() for m in messages])


def _diag_context(db, key, query):
    """Snapshot the inputs memory.build would see (read-only; diagnostics only)."""
    window = memory.history(db, key, limit=memory.HOT, include_evidence=False)
    links = ledger.links(db, key)
    recent = [row for row in window if row['id'] not in links]
    direct, neighbors = recall.search(db, key, query, limit=5)
    seq_by_id = {}
    for row in db.execute("SELECT id, seq FROM turns WHERE thread=?", (key,)):
        seq_by_id[row['id']] = row['seq']
    return dict(window=window, links=links, recent=recent, direct=direct,
                neighbors=neighbors, seq_by_id=seq_by_id)


def _classify(hit, ctx, trace, kind, identifier_rejected=False, stale_reason=None):
    turn_id = hit.get('turn_id')
    hot_ids = {h['turn_id'] for h in trace.get('hot', ())} if trace else set()
    active_ids = {h['turn_id'] for h in trace.get('active', ())} if trace else set()
    related_ids = {h['turn_id'] for h in trace.get('related', ())} if trace else set()
    recent_ids = {row['id'] for row in ctx['recent']}
    skipped_seqs = set(trace.get('skipped', ())) if trace else set()
    seq_by_id = ctx['seq_by_id']
    if identifier_rejected:
        return 'rejected', 'identifier_mismatch', None
    if stale_reason:
        return 'rejected', stale_reason, turn_id
    if turn_id in ctx['links']:
        current = _current_id(ctx, turn_id)
        if kind == 'neighbor':
            return 'rejected', 'superseded_neighbor_excluded', current
        if trace is None:
            # Assembly failed, but correction provenance is determinable from ctx.
            if current in recent_ids:
                return 'rejected', 'superseded_correction_in_recent', current
            return 'rejected', 'correction_not_selected_assembly_failed', current
        if current in active_ids:
            return 'selected_active', 'selected_via_correction', current
        if current in hot_ids:
            return 'rejected', 'superseded_correction_in_hot', current
        if seq_by_id.get(current) in skipped_seqs:
            return 'rejected', 'correction_skipped_budget', current
        if current in recent_ids:
            return 'rejected', 'superseded_correction_in_recent', current
        return 'rejected', 'correction_not_selected', current
    if trace is None:
        return 'rejected', 'assembly_failed', turn_id
    if kind == 'neighbor' and turn_id in active_ids:
        return 'selected_active', 'selected_via_direct_or_correction', turn_id
    if turn_id in active_ids:
        return 'selected_active', 'selected_active', turn_id
    if turn_id in related_ids:
        return 'related_passive', 'related_not_packed', turn_id
    # Align with the correction branch: a budget-skipped recent turn was not
    # packed, so skipped takes precedence over already_in_recent.
    if seq_by_id.get(turn_id) in skipped_seqs:
        return 'rejected', 'skipped_budget', turn_id
    if turn_id in hot_ids:
        return 'selected_hot', 'already_in_hot', turn_id
    if turn_id in recent_ids:
        return 'rejected', 'already_in_recent', turn_id
    return 'rejected', 'not_selected_after_ranking', turn_id


def _current_id(ctx, turn_id):
    cache = ctx.setdefault('_current_cache', {})
    if turn_id not in cache:
        cache[turn_id] = ctx['links'].get(turn_id, turn_id)
        # Resolve chains through the direct links map.
        seen = cache[turn_id]
        while seen in ctx['links']:
            seen = ctx['links'][seen]
        cache[turn_id] = seen
    return cache[turn_id]


def _candidate_record(hit, ctx, trace, names, query, kind, source, db=None, key=None):
    turn_id = hit.get('turn_id')
    identifier_rejected = False
    stale_reason = None
    if source == 'vector':
        codes = recall.identifiers(recall._words(query))
        if codes:
            if db is not None and key is not None:
                try:
                    row = memory.source(db, key, turn_id)
                    words = set(recall._words(row['user'] + ' ' + row['assistant']))
                except Exception:
                    words = set(recall._words(str(hit.get('question', '')) + ' ' + str(hit.get('answer', ''))))
            else:
                words = set(recall._words(str(hit.get('question', '')) + ' ' + str(hit.get('answer', ''))))
            identifier_rejected = not codes.intersection(words)
        if hit.get('source_hash') is not None and db is not None and key is not None and not identifier_rejected:
            try:
                row = memory.source(db, key, turn_id)
            except Exception:
                stale_reason = 'unknown_turn'
            else:
                actual = hit.get('source_hash')
                if isinstance(actual, bytes):
                    try:
                        actual = actual.decode()
                    except Exception:
                        actual = actual.hex()
                if actual != evidence.turn_hash(row['user'], row['assistant']):
                    stale_reason = 'stale_source_hash'
    outcome, reason, effective_id = _classify(hit, ctx, trace, 'neighbor' if kind == 'neighbor' else 'direct',
                                              identifier_rejected, stale_reason)
    record = dict(
        turn_id=turn_id, seq=hit.get('seq', ctx['seq_by_id'].get(turn_id)),
        label=names.get(turn_id), source=source, outcome=outcome, reason=reason,
        score=hit.get('score'), terms=hit.get('terms', []),
        source_hash=hit.get('source_hash'),
    )
    if hit.get('similarity') is not None:
        record['similarity'] = hit['similarity']
    if hit.get('similarity_raw') is not None:
        record['similarity_raw'] = hit['similarity_raw']
    if hit.get('semantic'):
        record['semantic'] = True
    if hit.get('clipped') is not None:
        record['clipped'] = hit['clipped']
    for field in ('question_start', 'question_end', 'answer_start', 'answer_end'):
        if hit.get(field) is not None:
            record[field] = hit[field]
    if hit.get('replaces') is not None:
        record['replaces_seq'] = hit['replaces']
    if effective_id is not None and effective_id != turn_id:
        record['effective_turn_id'] = effective_id
        record['effective_seq'] = ctx['seq_by_id'].get(effective_id)
        record['effective_label'] = names.get(effective_id)
    return record


def _corrections(ctx, names, hot_ids, active_ids):
    corrections = []
    window_ids = {row['id'] for row in ctx['window']}
    for old_id in sorted(ctx['links'], key=lambda i: ctx['seq_by_id'].get(i, i)):
        current_id = _current_id(ctx, old_id)
        corrections.append(dict(
            superseded_seq=ctx['seq_by_id'].get(old_id), superseded_label=names.get(old_id),
            current_seq=ctx['seq_by_id'].get(current_id), current_label=names.get(current_id),
            direct_newer_seq=ctx['seq_by_id'].get(ctx['links'][old_id]),
            superseded_in_recent_window=old_id in window_ids,
            superseded_excluded_from_recent=old_id in window_ids,
            current_in_recent_window=current_id in window_ids,
            current_in_hot=current_id in hot_ids,
            current_in_active=current_id in active_ids,
            current_selected_active=current_id in active_ids,
        ))
    return corrections


def _hot_handling(ctx, names, hot_ids, active_ids, packed_hot_seqs, skipped_seqs):
    return dict(
        recent_window_seqs=[row['seq'] for row in ctx['window']],
        recent_seqs=[row['seq'] for row in ctx['recent']],
        superseded_excluded_seqs=[ctx['seq_by_id'][row['id']] for row in ctx['window']
                                  if row['id'] in ctx['links']],
        packed_hot_seqs=list(packed_hot_seqs),
        skipped_seqs=list(skipped_seqs),
        corrections=_corrections(ctx, names, hot_ids, active_ids),
    )


def _vector_fields(state):
    """(vector_status, vector_raw_or_None) from tracked diagnostics state."""
    if state is None:
        return 'not_called', None
    status = state.get('status', 'not_called')
    if status in ('returned', 'returned_empty'):
        return status, list(state.get('raw', []))
    if status == 'raised':
        return 'raised', None
    return 'not_called', None


def _attach_diagnostics(exc, arm, diag, arms):
    snapshot = {name: item['diagnostics'] for name, item in arms.items()
                if isinstance(item, dict) and 'diagnostics' in item}
    snapshot[arm] = diag
    try:
        exc.diagnostics = diag
        exc.diagnostic_arm = arm
        exc.arm_diagnostics = snapshot
    except Exception:
        pass


def _arm_diagnostics(messages, trace, ctx, names, query, *, vector_raw=None, vector_status=None, db=None, key=None):
    prompt_sha256, message_sha256 = _prompt_hashes(messages)
    hot_ids = {h['turn_id'] for h in trace['hot']}
    active_ids = {h['turn_id'] for h in trace['active']}
    diag = dict(
        prompt_sha256=prompt_sha256, message_sha256=message_sha256,
        lexical_candidates=[_candidate_record(h, ctx, trace, names, query, 'direct', 'lexical')
                            for h in ctx['direct']],
        lexical_neighbors=[_candidate_record(h, ctx, trace, names, query, 'neighbor', 'lexical')
                           for h in ctx['neighbors']],
        selected_candidates=[dict(
            turn_id=h['turn_id'], seq=h.get('seq', ctx['seq_by_id'].get(h['turn_id'])),
            label=names.get(h['turn_id']), score=h.get('score'), terms=h.get('terms', []),
            source_hash=h.get('source_hash'), clipped=h.get('clipped'),
            replaces_seq=h.get('replaces'), kind_label=h.get('label'),
            **({'similarity': h['similarity']} if h.get('similarity') is not None else {}),
            **({'similarity_raw': h['similarity_raw']} if h.get('similarity_raw') is not None else {}),
        ) for h in trace['active']],
        related_candidates=[dict(
            turn_id=h['turn_id'], seq=h.get('seq', ctx['seq_by_id'].get(h['turn_id'])),
            label=names.get(h['turn_id']), score=h.get('score'), terms=h.get('terms', []),
            source_hash=h.get('source_hash'), outcome='related_passive', reason='related_not_packed',
        ) for h in trace['related']],
        hot_turns=[dict(
            turn_id=h['turn_id'], seq=h.get('seq', ctx['seq_by_id'].get(h['turn_id'])),
            label=names.get(h['turn_id']), clipped=h.get('clipped'), retention=h.get('retention'),
            outcome='selected_hot', reason='packed_recent',
        ) for h in trace['hot']],
        packed_coords=[{f: v for f, v in r.items() if f != 'thread'} for r in trace['evidence']],
        hot_handling=_hot_handling(ctx, names, hot_ids, active_ids,
                                   [h['seq'] for h in trace['hot']], trace['skipped']),
        skipped_seqs=list(trace['skipped']),
    )
    if vector_status is not None:
        diag['vector_status'] = vector_status
        diag['vector_candidates'] = ([_candidate_record(h, ctx, trace, names, query, 'direct', 'vector', db=db, key=key)
                                     for h in (vector_raw or [])]
                                    if vector_status in ('returned', 'returned_empty') else None)
    elif vector_raw is not None:
        diag['vector_candidates'] = [_candidate_record(h, ctx, trace, names, query, 'direct', 'vector', db=db, key=key)
                                     for h in vector_raw]
    return diag


def _failed_diagnostics(ctx, names, query, *, vector_raw=None, vector_status=None, db=None, key=None):
    diag = dict(prompt_sha256=None, message_sha256=[],
                lexical_candidates=[_candidate_record(h, ctx, None, names, query, 'direct', 'lexical')
                                    for h in ctx['direct']],
                lexical_neighbors=[_candidate_record(h, ctx, None, names, query, 'neighbor', 'lexical')
                                   for h in ctx['neighbors']],
                selected_candidates=[], related_candidates=[], hot_turns=[],
                packed_coords=[], skipped_seqs=[],
                hot_handling=_hot_handling(ctx, names, set(), set(), [], []))
    if vector_status is not None:
        diag['vector_status'] = vector_status
        diag['vector_candidates'] = ([_candidate_record(h, ctx, None, names, query, 'direct', 'vector', db=db, key=key)
                                     for h in (vector_raw or [])]
                                    if vector_status in ('returned', 'returned_empty') else None)
    elif vector_raw is not None:
        diag['vector_candidates'] = [_candidate_record(h, ctx, None, names, query, 'direct', 'vector', db=db, key=key)
                                     for h in vector_raw]
    return diag


def _compare_thread(db, key, names, case, budget, *, model, port, index,
                    vector_search=None, index_error=None, diagnostics=False):
    rows = list(db.execute(
        "SELECT seq,user,assistant,started_ms,completed_ms,mode,provider,model "
        "FROM turns WHERE thread=? ORDER BY seq", (key,),
    ))
    query = case['query']
    if suffix := case.get('query_suffix'):
        query += suffix['character'] * suffix['repeat']
    full = [memory.message('system', memory.SYSTEM)]
    for row in rows:
        full.append(memory.message('user', row['user']))
        if row['assistant']:
            full.append(memory.message('assistant', row['assistant']))
    full.append(memory.message('user', query))
    full_size = budget.measure(memory.encode(full), len(full))
    full_fits = full_size + budget.max_output <= budget.context
    arms = {'full': dict(estimated_input_tokens=full_size, fits_estimate=full_fits,
                         status='assembled' if full_fits else 'context_overflow')}
    prompts = {'full': full}
    diag_ctx = _diag_context(db, key, query) if diagnostics else None
    if diagnostics:
        prompt_sha256, message_sha256 = _prompt_hashes(full)
        arms['full']['diagnostics'] = dict(prompt_sha256=prompt_sha256, message_sha256=message_sha256)
    for arm in ('harness', 'embedding') if vector_search is not None else ('harness',):
        if arm == 'embedding' and index_error is not None:
            arms[arm] = dict(status='index_error', fits_estimate=None, error=index_error)
            if diagnostics:
                arms[arm]['diagnostics'] = _failed_diagnostics(diag_ctx, names, query, vector_raw=None,
                                                               vector_status='not_called', db=db, key=key)
            continue
        vector_state = dict(status='not_called', raw=[]) if diagnostics else None
        try:
            start = perf_counter()
            if arm == 'embedding':
                if diagnostics:
                    def vector_hits(_vs=vector_search, _db=db, _key=key, _q=query, _state=vector_state):
                        try:
                            hits = list(_vs(_db, _key, _q))
                        except Exception:
                            _state['status'] = 'raised'
                            raise
                        _state['raw'].extend(dict(h) for h in hits)
                        _state['status'] = 'returned' if hits else 'returned_empty'
                        return hits
                else:
                    vector_hits = (lambda: vector_search(db, key, query))
            else:
                vector_hits = ()
            trace = memory.build(db, key, query, budget=budget, vector_hits=vector_hits)
        except ValueError as exc:
            message = str(exc)
            status = 'input_refused'
            if message.startswith('Message too long. With instructions') or message == 'The request exceeds the context budget.':
                status = 'input_budget_refused'
            arms[arm] = dict(status=status, fits_estimate=False, error=message)
            if diagnostics:
                v_status, v_raw = _vector_fields(vector_state)
                arms[arm]['diagnostics'] = _failed_diagnostics(diag_ctx, names, query, vector_raw=v_raw,
                                                               vector_status=v_status, db=db, key=key)
        except RuntimeError as exc:
            if arm != 'embedding':
                if diagnostics:
                    v_status, v_raw = _vector_fields(vector_state)
                    _attach_diagnostics(exc, arm, _failed_diagnostics(
                        diag_ctx, names, query, vector_raw=v_raw, vector_status=v_status, db=db, key=key), arms)
                raise
            arms[arm] = dict(status='query_error', fits_estimate=None, error=str(exc))
            if diagnostics:
                v_status, v_raw = _vector_fields(vector_state)
                arms[arm]['diagnostics'] = _failed_diagnostics(diag_ctx, names, query, vector_raw=v_raw,
                                                               vector_status=v_status, db=db, key=key)
        except LookupError as exc:
            if diagnostics:
                v_status, v_raw = _vector_fields(vector_state)
                _attach_diagnostics(exc, arm, _failed_diagnostics(
                    diag_ctx, names, query, vector_raw=v_raw, vector_status=v_status, db=db, key=key), arms)
            raise
        else:
            prompts[arm] = trace['messages']
            arms[arm] = dict(
                status='assembled', fits_estimate=True, estimated_input_tokens=trace['used'],
                packed_sources=[dict(seq=hit['seq'], label=names.get(hit['turn_id']), clipped=hit['clipped'])
                                for hit in trace['hot'] + trace['active']],
                packed_evidence=[{field: value for field, value in receipt.items() if field != 'thread'}
                                 for receipt in trace['evidence']],
            )
            if diagnostics:
                v_status, v_raw = _vector_fields(vector_state)
                arms[arm]['diagnostics'] = _arm_diagnostics(trace['messages'], trace, diag_ctx, names, query,
                                                            vector_raw=v_raw, vector_status=v_status, db=db, key=key)
        arms[arm]['assembly_seconds'] = round(perf_counter() - start, 6)

    # Rotate and reverse a three-arm order to balance positions and carryover.
    order = list(arms)
    rotation = index % len(order)
    order = order[rotation:] + order[:rotation]
    if len(order) == 3 and index % 6 >= 3:
        order.reverse()
    if model:
        for arm in order:
            item = arms[arm]
            if not item['fits_estimate']:
                continue
            start = perf_counter()
            try:
                answer, usage = providers.generate(
                    'local', model, prompts[arm], port=port,
                    api_key=os.environ.get('FLICKER_CHAT_LOCAL_KEY', ''), max_output=budget.max_output,
                )
            except (ValueError, RuntimeError) as exc:
                item.update(status='provider_error', error=str(exc))
            else:
                item.update(status='answered', answer=answer, provider_input_tokens=usage,
                            phrase_review_signal=answer_check(case, answer), human_review_required=True)
            item['generation_seconds'] = round(perf_counter() - start, 3)

    # Keep the historical full-vs-lexical pair even when a third arm is enabled.
    full_answered = 'answer' in arms['full']
    result = dict(
        id=case['id'], category=case['category'], query=query, fixture_sha256=_hash(case),
        required_source_labels=case['required'],
        paired_answers_available=full_answered and 'answer' in arms['harness'],
        expected_answer=case['answer'], source_exchange_count=len(rows),
        reopened=bool(case.get('restart', False)),
        source_timestamps=[dict(seq=row['seq'], started_ms=row['started_ms'],
                                completed_ms=row['completed_ms']) for row in rows],
        arm_order=order, arms=arms,
    )
    if 'embedding' in arms:
        result['embedding_pair_available'] = full_answered and 'answer' in arms['embedding']
    if 'split' in case:
        result.update(thread=case['thread'], split=case['split'],
                      source_metadata=[{field: row[field] for field in ('seq', 'mode', 'provider', 'model')}
                                       for row in rows])
    return result


def replay_dated(db, corpus, *, embedding=None):
    """Replay fictional sends and corrections through the application routes."""
    handler = object.__new__(Handler)
    handler.server = SimpleNamespace(writer=Lock(), sessions=Sessions(Connection()),
                                     embedding=EmbeddingConnection(embedding))
    session = 'a' * 32

    def call(action, key=None, **fields):
        handler.path = '/api/' + action
        config = handler.server.sessions.get(session)
        return handler.dispatch(db, dict(thread=key, session=session, revision=config.revision,
                                         embedding_revision=handler.server.embedding.revision, **fields))

    call('settings', provider='local', model='synthetic-chat', port=1234,
         context=32768, max_output=512, target=0)
    threads = {}
    with patch('flicker_chat.semantic.search', return_value=[]), patch('flicker_chat.providers.generate') as generate:
        for thread in corpus['threads']:
            turns = thread['turns']
            first_stamp = int(datetime.fromisoformat(turns[0]['date']).timestamp() * 1000)
            with patch('time.time_ns', return_value=first_stamp * 1000000):
                key = call('new')['current']
            by_label = {}
            for turn in turns:
                started = int(datetime.fromisoformat(turn['date']).timestamp() * 1000)
                completed = started + 1500
                generate.return_value = (turn['assistant'], None)
                with patch('time.time_ns', side_effect=[started * 1000000, completed * 1000000]):
                    row = call('send', key, text=turn['user'])['turns'][-1]
                expected = (started, completed, 'local', 'synthetic-chat', 'model')
                if tuple(row[field] for field in ('started_ms', 'completed_ms', 'provider', 'model', 'mode')) != expected:
                    raise RuntimeError('Synthetic turn metadata differs from application writes.')
                by_label[turn['label']] = row['id']
                if turn.get('replaces'):
                    call('correct', key, older=by_label[turn['replaces']], newer=row['id'])
            threads[thread['name']] = key, {turn_id: label for label, turn_id in by_label.items()}
    return threads


def dated_cases(corpus):
    cases = []
    counts = {}
    for question in corpus['questions']:
        thread = question['thread']
        counts[thread] = counts.get(thread, 0) + 1
        expected = question.get('expected_label')
        cases.append(dict(id=f"{thread}:{counts[thread]}", category=question['kind'], thread=thread,
                          split=question['split'], query=question['query'],
                          required=[expected] if expected else [], answer=question.get('expected_answer')))
    return cases


def compare_dated(corpus, budget, *, model=None, port=8000, split='holdout', case_ids=(),
                  embedding=None, prepare_index=None, vector_search=None, diagnostics=False):
    """Return results and explicitly excluded cases for a frozen fictional corpus."""
    selected, excluded = [], []
    cases = dated_cases(corpus)
    unknown = set(case_ids) - {case['id'] for case in cases}
    if unknown:
        raise ValueError('Unknown dated case selection: ' + ', '.join(sorted(unknown)))
    for case in cases:
        reason = None
        if split != 'all' and case['split'] != split:
            reason = 'outside_selected_split'
        elif case_ids and case['id'] not in case_ids:
            reason = 'outside_case_filter'
        if reason:
            excluded.append(dict(id=case['id'], split=case['split'], reason=reason))
        else:
            selected.append(case)
    if not selected:
        raise ValueError('No dated cases match the selected split and case filter.')
    with closing(memory.connect(':memory:')) as db:
        memory.install(db)
        threads = replay_dated(db, corpus, embedding=embedding)
        index_error = None
        if prepare_index is not None:
            try:
                prepare_index(db)
            except RuntimeError as exc:
                index_error = str(exc)
        results = [
            _compare_thread(db, *threads[case['thread']], case, budget, model=model, port=port,
                            index=index, vector_search=vector_search, index_error=index_error,
                            diagnostics=diagnostics)
            for index, case in enumerate(selected)
        ]
    return results, excluded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local', action='store_true')
    p.add_argument('--model', default='Granite-4.0-H-Tiny-4bit-DWQ')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--context', type=int, default=32768)
    p.add_argument('--target', type=int, default=0)
    p.add_argument('--max-output', type=int, default=512)
    p.add_argument('--corpus', choices=['fixtures', 'independent'], default='fixtures')
    p.add_argument('--split', choices=['calibration', 'holdout', 'all'],
                   help='Dated corpus split (default: holdout).')
    p.add_argument('--embedding-model', help='Enable the embedding arm using this loopback model.')
    p.add_argument('--embedding-port', type=int)
    p.add_argument('--embedding-profile')
    p.add_argument('--embedding-revision')
    p.add_argument('--embedding-threshold', type=float)
    p.add_argument('--case', action='append', default=[], help='Case ID; repeat to select more than one.')
    p.add_argument('--diagnostics', action='store_true',
                   help='Emit opt-in candidate-to-prompt diagnostics (never enters prompts).')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    budget = Budget(args.context, args.max_output, args.target)
    if not budget.context:
        p.error('A known context window is required to evaluate overflow.')
    model = args.model if args.local else None
    embedding = None
    prepare_index = vector_search = None
    if args.embedding_model is not None:
        if args.corpus != 'independent':
            p.error('--embedding-model requires --corpus independent.')
        embedding = dict(model=args.embedding_model,
                         port=args.port if args.embedding_port is None else args.embedding_port,
                         profile='plain' if args.embedding_profile is None else args.embedding_profile,
                         revision='unversioned' if args.embedding_revision is None else args.embedding_revision,
                         threshold=0.5 if args.embedding_threshold is None else args.embedding_threshold)
        try:
            fingerprint = semantic.fingerprint(**embedding)
        except ValueError as exc:
            p.error(str(exc))
        prepare_index = partial(drain_embedding_jobs, settings=embedding)
        vector_search = partial(semantic.search, **embedding)
    elif any(value is not None for value in (args.embedding_port, args.embedding_profile,
                                              args.embedding_revision, args.embedding_threshold)):
        p.error('Embedding settings require --embedding-model.')
    if args.corpus == 'independent':
        corpus = independent_corpus.generate()
        split = args.split or 'holdout'
        try:
            results, excluded = compare_dated(corpus, budget, model=model, port=args.port,
                                              split=split, case_ids=args.case, embedding=embedding,
                                              prepare_index=prepare_index, vector_search=vector_search,
                                              diagnostics=args.diagnostics)
        except ValueError as exc:
            p.error(str(exc))
        dataset = dict(corpus=args.corpus, corpus_sha256=_hash(corpus), split=split,
                       excluded_cases=excluded)
        replay = ('History uses corpus UTC dates, synthetic 1.5-second completion offsets and prewritten replies. '
                  'The authored expected answers have yet to be independently annotated.')
    else:
        if args.split is not None:
            p.error('--split requires --corpus independent.')
        cases = [c for c in load_cases() if not args.case or c['id'] in args.case]
        if not cases or set(args.case) - {c['id'] for c in cases}:
            p.error('Unknown or empty case selection.')
        results = [compare(c, budget, model=model, port=args.port, index=i, diagnostics=args.diagnostics)
                   for i, c in enumerate(cases)]
        dataset = dict(corpus=args.corpus)
        replay = 'Fixture timestamps are generated during replay, not historical dates.'
    retrieval = 'lexical and embedding-backed arms' if embedding else 'lexical only'
    result = dict(synthetic=True, retrieval=retrieval, mode='local' if args.local else 'assembly only',
                  model=model, port=args.port if args.local else None, budget=budget.public(), cases=results,
                  limitations=f'Token estimates may undercount. Phrase checks require human review. {replay}',
                  **dataset)
    if embedding:
        result['embedding_settings'] = dict(embedding, fingerprint=fingerprint)
    if args.diagnostics:
        result['diagnostics'] = True
    payload = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(payload)
    print(payload, end='')


if __name__ == '__main__':
    main()
