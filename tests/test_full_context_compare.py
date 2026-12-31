from contextlib import redirect_stdout
from io import StringIO
import hashlib
import json
import unittest
from unittest.mock import patch

from case_studies import independent_corpus
from case_studies.__main__ import load_cases
from case_studies.full_context_compare import compare, compare_dated, main, populate_thread
from flicker_chat import memory, recall, semantic
from flicker_chat.budget import Budget


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.case = next(c for c in load_cases() if c['id'] == 'correction-chain')

    def test_no_network_by_default_and_shared_question(self):
        with patch('flicker_chat.providers.generate', side_effect=AssertionError('network')):
            result = compare(self.case, Budget(32768, 512))
        self.assertEqual(result['source_exchange_count'], 11)
        self.assertTrue(result['arms']['full']['fits_estimate'])
        self.assertNotIn('answer', result['arms']['full'])

    def test_paired_calls_and_alternating_order(self):
        with patch('flicker_chat.providers.generate', return_value=('August 13', 123)) as generate:
            result = compare(self.case, Budget(32768, 512), model='synthetic', index=1)
        self.assertEqual(result['arm_order'], ['harness', 'full'])
        self.assertEqual(generate.call_count, 2)
        first, second = [call.args[2] for call in generate.call_args_list]
        self.assertEqual(first[0], second[0])
        self.assertTrue(first[-1]['content'].endswith(self.case['query']))
        self.assertEqual(second[-1]['content'], self.case['query'])
        self.assertEqual(result['arms']['full']['provider_input_tokens'], 123)
        self.assertTrue(result['paired_answers_available'])

    def test_overflow_not_sent(self):
        case = dict(self.case, tail=300)
        with patch('flicker_chat.providers.generate', return_value=('x', None)) as generate:
            result = compare(case, Budget(2048, 512), model='synthetic')
        self.assertFalse(result['arms']['full']['fits_estimate'])
        self.assertFalse(result['paired_answers_available'])
        self.assertLessEqual(generate.call_count, 1)

    def test_foreign_conversation_not_in_full_transcript(self):
        case = dict(self.case, other_thread=[['foreign', 'FOREIGN SECRET MARKER', 'ack']], other_tail=0)
        with patch('flicker_chat.providers.generate', return_value=('x', None)) as generate, \
             patch('case_studies.full_context_compare.populate_thread', wraps=populate_thread) as populate:
            compare(case, Budget(32768, 512), model='synthetic')
        self.assertEqual(populate.call_count, 2)
        for call in generate.call_args_list:
            self.assertNotIn('FOREIGN SECRET MARKER', repr(call.args[2]))

    def test_restart_reopens_snapshot_before_packing(self):
        case = dict(self.case, restart=True)
        with patch('flicker_chat.memory.connect', wraps=__import__('flicker_chat.memory', fromlist=['connect']).connect) as connect:
            result = compare(case, Budget(32768, 512))
        self.assertEqual(connect.call_count, 2)
        self.assertTrue(result['reopened'])
        self.assertEqual(result['source_exchange_count'], 11)

    def test_dated_replay_preserves_archived_roles_dates_and_correction(self):
        corpus = independent_corpus.generate()
        with patch('flicker_chat.providers.generate', return_value=('Depot 19', None)) as generate:
            results, excluded = compare_dated(corpus, Budget(32768, 512), model='synthetic',
                                              case_ids=['holdout-correction:1'])
        result, = results
        self.assertEqual(len(excluded), 81)
        self.assertEqual({case['reason'] for case in excluded}, {'outside_selected_split', 'outside_case_filter'})
        self.assertEqual(result['source_timestamps'][0],
                         dict(seq=1, started_ms=1754740800000, completed_ms=1754740801500))
        self.assertEqual(result['source_metadata'][0],
                         dict(seq=1, mode='model', provider='local', model='synthetic-chat'))
        history = generate.call_args_list[0].args[2]
        self.assertEqual((history[1]['role'], history[2]['role']), ('user', 'assistant'))
        self.assertIn('depot 12', history[1]['content'])
        self.assertNotIn('amber hall', repr(history))
        harness = result['arms']['harness']
        self.assertIn('new', {source['label'] for source in harness['packed_sources']})
        self.assertNotIn('old', {source['label'] for source in harness['packed_sources']})
        receipt = next(item for item in harness['packed_evidence'] if item['seq'] == 2 and item['role'] == 'user')
        self.assertEqual(receipt['start'], 0)
        self.assertEqual(len(receipt['source_hash']), 64)

    def test_provider_failure_retains_other_arm_and_full_case(self):
        with patch('flicker_chat.providers.generate',
                   side_effect=[RuntimeError('fixture timeout'), ('test answer', 12)]):
            result = compare(self.case, Budget(32768, 512), model='synthetic')
        self.assertEqual(result['arms']['full']['status'], 'provider_error')
        self.assertEqual(result['arms']['harness']['status'], 'answered')
        self.assertFalse(result['paired_answers_available'])

    def test_embedding_failures_retain_lexical_comparison(self):
        corpus = independent_corpus.generate()
        for stage, status in [('index', 'index_error'), ('query', 'query_error')]:
            with self.subTest(stage=stage):
                def unavailable(*args):
                    raise RuntimeError('fixture embedding error')

                prepare_index = unavailable if stage == 'index' else None
                results, _ = compare_dated(
                    corpus, Budget(32768, 512), case_ids=['travel:1'],
                    prepare_index=prepare_index, vector_search=unavailable,
                )
                arms = results[0]['arms']
                self.assertEqual(arms['embedding']['status'], status)
                self.assertEqual(arms['full']['status'], 'assembled')
                self.assertEqual(arms['harness']['status'], 'assembled')

    def test_embedding_cli_runs_production_queue_and_queries_configured_space(self):
        args = ['comparison', '--corpus', 'independent', '--case', 'travel:1',
                '--embedding-model', 'fixture-encoder', '--embedding-port', '8001',
                '--embedding-profile', 'e5', '--embedding-revision', 'test-revision',
                '--embedding-threshold', '0.3']
        output = StringIO()
        with (patch('sys.argv', args), redirect_stdout(output),
              patch('flicker_chat.semantic._embed',
                    side_effect=lambda model, port, inputs: [(1.0, 0.0) for _ in inputs]) as embed):
            main()
        result = json.loads(output.getvalue())
        settings = dict(model='fixture-encoder', port=8001, profile='e5',
                        revision='test-revision', threshold=0.3)
        self.assertEqual(result['embedding_settings'],
                         dict(settings, fingerprint=semantic.fingerprint(**settings)))
        case, = result['cases']
        self.assertEqual(case['arms']['embedding']['status'], 'assembled')
        self.assertTrue(all(call.args[:2] == ('fixture-encoder', 8001) for call in embed.call_args_list))
        self.assertTrue(any(text.startswith('passage: ') for call in embed.call_args_list[:-1]
                            for text in call.args[2]))
        self.assertEqual(embed.call_args.args[2], ['query: ' + case['query']])

class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.case = next(c for c in load_cases() if c['id'] == 'correction-chain')

    def _strip(self, result):
        import copy
        result = copy.deepcopy(result)
        for stamp in result.get('source_timestamps', []):
            stamp['started_ms'] = stamp['completed_ms'] = 0
        for arm in result['arms'].values():
            arm.pop('diagnostics', None)
            arm.pop('assembly_seconds', None)
            arm.pop('generation_seconds', None)
            for receipt in arm.get('packed_evidence', []):
                receipt['started_ms'] = 0
        return result

    def test_diagnostics_disabled_by_default(self):
        plain = compare(self.case, Budget(32768, 512))
        explicit = compare(self.case, Budget(32768, 512), diagnostics=False)
        self.assertEqual(self._strip(plain), self._strip(explicit))
        for result in (plain, explicit):
            self.assertNotIn('diagnostics', result)
            for arm in result['arms'].values():
                self.assertNotIn('diagnostics', arm)

    def test_diagnostics_do_not_change_prompts_or_arms(self):
        prompts = {}
        results = {}
        for label, kwargs in (('off', {}), ('on', dict(diagnostics=True))):
            with patch('flicker_chat.providers.generate', return_value=('x', None)) as generate:
                results[label] = compare(self.case, Budget(32768, 512), model='synthetic', **kwargs)
            prompts[label] = [call.args[2] for call in generate.call_args_list]
        self.assertEqual(prompts['off'], prompts['on'])
        self.assertEqual(self._strip(results['off']), self._strip(results['on']))
        for arm in results['on']['arms'].values():
            self.assertIn('prompt_sha256', arm['diagnostics'])
            self.assertEqual(len(arm['diagnostics']['prompt_sha256']), 64)

    def test_diagnostics_prompt_hash_matches_rendered_prompt(self):
        with patch('flicker_chat.providers.generate', return_value=('x', None)) as generate:
            result = compare(self.case, Budget(32768, 512), model='synthetic', diagnostics=True)
        # arm_order[0] is the first generated call.
        first_arm = result['arm_order'][0]
        prompt = generate.call_args_list[0].args[2]
        expected = hashlib.sha256(memory.encode(prompt)).hexdigest()
        self.assertEqual(result['arms'][first_arm]['diagnostics']['prompt_sha256'], expected)
        per_message = result['arms'][first_arm]['diagnostics']['message_sha256']
        self.assertEqual(per_message, [hashlib.sha256(memory.encode(m)).hexdigest() for m in prompt])
        self.assertNotIn('diagnostics', repr(prompt))

    def test_diagnostics_correction_hot_and_packed_coords(self):
        corpus = independent_corpus.generate()
        with patch('flicker_chat.providers.generate', return_value=('Depot 19', None)):
            results, _ = compare_dated(corpus, Budget(32768, 512), model='synthetic',
                                       case_ids=['holdout-correction:1'], diagnostics=True)
        diag = results[0]['arms']['harness']['diagnostics']
        selected = {c['label'] for c in diag['selected_candidates']}
        self.assertIn('new', selected)
        self.assertNotIn('old', selected)
        corrections = diag['hot_handling']['corrections']
        entry = next(c for c in corrections if c['superseded_label'] == 'old')
        self.assertEqual(entry['current_label'], 'new')
        self.assertTrue(entry['current_selected_active'])
        old_candidates = [c for c in diag['lexical_candidates'] if c['label'] == 'old']
        if old_candidates:
            self.assertTrue(any('correction' in c['reason'] for c in old_candidates))
        self.assertTrue(any(h['label'] == 'fill1' for h in diag['hot_turns']))
        coords = diag['packed_coords']
        receipt = next(c for c in coords if c['seq'] == 2 and c['role'] == 'user')
        self.assertEqual((receipt['start'], receipt['end'], receipt['tier']), (0, 69, 'active'))
        self.assertEqual(coords, results[0]['arms']['harness']['packed_evidence'])
        for cand in diag['lexical_candidates'] + diag['lexical_neighbors']:
            self.assertIn('outcome', cand)
            self.assertIn('reason', cand)
            self.assertIn('label', cand)

    def test_diagnostics_vector_candidates_captured(self):
        corpus = independent_corpus.generate()

        def fake_vector(db, key, query):
            row = db.execute("SELECT id FROM turns WHERE thread=? ORDER BY seq LIMIT 1", (key,)).fetchone()
            turn = memory.source(db, key, row['id'])
            card = recall.excerpt_card(turn, {'depot'}, 0.9)
            card.update(semantic=True, similarity_raw=0.9)
            return [card]

        results, _ = compare_dated(corpus, Budget(32768, 512), case_ids=['travel:1'],
                                   vector_search=fake_vector, diagnostics=True)
        diag = results[0]['arms']['embedding']['diagnostics']
        self.assertTrue(diag['vector_candidates'])
        self.assertEqual(diag['vector_candidates'][0]['score'], 0.9)
        self.assertIn('outcome', diag['vector_candidates'][0])
        self.assertFalse(results[0]['arms']['harness']['diagnostics'].get('vector_candidates'))

    def test_failed_diagnostics_include_hot_handling_and_correction_reasons(self):
        corpus = independent_corpus.generate()

        def bad_prepare(db):
            raise RuntimeError('index boom')

        results, _ = compare_dated(corpus, Budget(32768, 512), case_ids=['holdout-correction:1'],
                                   prepare_index=bad_prepare, vector_search=lambda db, k, q: [],
                                   diagnostics=True)
        diag = results[0]['arms']['embedding']['diagnostics']
        self.assertIn('hot_handling', diag)
        entry = next(c for c in diag['hot_handling']['corrections'] if c['superseded_label'] == 'old')
        self.assertEqual(entry['current_label'], 'new')
        self.assertIn('recent_window_seqs', diag['hot_handling'])
        self.assertIn('recent_seqs', diag['hot_handling'])
        self.assertIn('superseded_excluded_seqs', diag['hot_handling'])
        self.assertEqual(diag['hot_handling']['packed_hot_seqs'], [])
        old_candidates = [c for c in diag['lexical_candidates'] if c['label'] == 'old']
        self.assertTrue(old_candidates)
        for cand in old_candidates:
            self.assertNotEqual(cand['reason'], 'assembly_failed')
            self.assertTrue('correction' in cand['reason'] or 'superseded' in cand['reason'],
                            cand)
        # Vector was never called on the index_error path.
        self.assertEqual(diag.get('vector_status'), 'not_called')
        self.assertIsNone(diag.get('vector_candidates'))

    def test_vector_status_distinguishes_states_and_single_call(self):
        corpus = independent_corpus.generate()

        def counting(behavior):
            calls = []

            def fake(db, key, query):
                calls.append(query)
                return behavior(db, key, query)

            return fake, calls

        def empty(db, key, query):
            return []

        def boom(db, key, query):
            raise RuntimeError('embedding boom')

        def nonempty(db, key, query):
            row = db.execute("SELECT id FROM turns WHERE thread=? ORDER BY seq LIMIT 1", (key,)).fetchone()
            turn = memory.source(db, key, row['id'])
            card = recall.excerpt_card(turn, {'depot'}, 0.9)
            card.update(semantic=True, similarity_raw=0.9)
            return [card]

        def bad_prepare(db):
            raise RuntimeError('index boom')

        # index_error: not called.
        fake, calls = counting(empty)
        results, _ = compare_dated(corpus, Budget(32768, 512), case_ids=['travel:1'],
                                   prepare_index=bad_prepare, vector_search=fake, diagnostics=True)
        diag = results[0]['arms']['embedding']['diagnostics']
        self.assertEqual(calls, [])
        self.assertEqual(diag['vector_status'], 'not_called')
        self.assertIsNone(diag['vector_candidates'])
        self.assertIn('hot_handling', diag)

        # ValueError before vector_hits: long query refused before search runs.
        long_corpus = independent_corpus.generate()
        for question in long_corpus['questions']:
            if question['thread'] == 'travel' and question.get('expected_label'):
                question['query'] = question['query'] + ' depot' * 3000
                break
        fake, calls = counting(empty)
        results, _ = compare_dated(long_corpus, Budget(2048, 512), case_ids=['travel:1'],
                                   vector_search=fake, diagnostics=True)
        emb = results[0]['arms']['embedding']
        self.assertEqual(emb['status'], 'input_budget_refused')
        self.assertEqual(calls, [])
        self.assertEqual(emb['diagnostics']['vector_status'], 'not_called')
        self.assertIsNone(emb['diagnostics']['vector_candidates'])

        # RuntimeError during search: raised, not empty.
        fake, calls = counting(boom)
        results, _ = compare_dated(corpus, Budget(32768, 512), case_ids=['travel:1'],
                                   vector_search=fake, diagnostics=True)
        emb = results[0]['arms']['embedding']
        self.assertEqual(emb['status'], 'query_error')
        self.assertEqual(len(calls), 1)
        self.assertEqual(emb['diagnostics']['vector_status'], 'raised')
        self.assertIsNone(emb['diagnostics']['vector_candidates'])

        # Successful empty.
        fake, calls = counting(empty)
        results, _ = compare_dated(corpus, Budget(32768, 512), case_ids=['travel:1'],
                                   vector_search=fake, diagnostics=True)
        diag = results[0]['arms']['embedding']['diagnostics']
        self.assertEqual(len(calls), 1)
        self.assertEqual(diag['vector_status'], 'returned_empty')
        self.assertEqual(diag['vector_candidates'], [])

        # Successful nonempty; harness is not_called.
        fake, calls = counting(nonempty)
        results, _ = compare_dated(corpus, Budget(32768, 512), case_ids=['travel:1'],
                                   vector_search=fake, diagnostics=True)
        diag = results[0]['arms']['embedding']['diagnostics']
        self.assertEqual(len(calls), 1)
        self.assertEqual(diag['vector_status'], 'returned')
        self.assertTrue(diag['vector_candidates'])
        harness_diag = results[0]['arms']['harness']['diagnostics']
        self.assertEqual(harness_diag['vector_status'], 'not_called')
        self.assertIsNone(harness_diag['vector_candidates'])

        # Diagnostics-off: still exactly one underlying call, no diag fields.
        fake, calls = counting(nonempty)
        results, _ = compare_dated(corpus, Budget(32768, 512), case_ids=['travel:1'],
                                   vector_search=fake)
        self.assertEqual(len(calls), 1)
        self.assertNotIn('diagnostics', results[0]['arms']['embedding'])

    def test_diagnostics_harness_runtime_error_attaches_diagnostics(self):
        def boom(*args, **kwargs):
            raise RuntimeError('synthetic harness boom')

        with patch('flicker_chat.memory.build', side_effect=boom):
            with self.assertRaises(RuntimeError) as ctx:
                compare(self.case, Budget(32768, 512), diagnostics=True)
        exc = ctx.exception
        self.assertEqual(str(exc), 'synthetic harness boom')
        self.assertTrue(hasattr(exc, 'diagnostics'))
        self.assertEqual(exc.diagnostic_arm, 'harness')
        self.assertIn('hot_handling', exc.diagnostics)
        self.assertTrue(exc.diagnostics['hot_handling']['corrections'])
        self.assertIn('harness', exc.arm_diagnostics)
        self.assertIs(exc.arm_diagnostics['harness'], exc.diagnostics)

        with patch('flicker_chat.memory.build', side_effect=boom):
            with self.assertRaises(RuntimeError) as ctx_off:
                compare(self.case, Budget(32768, 512))
        self.assertEqual(str(ctx_off.exception), 'synthetic harness boom')
        self.assertFalse(hasattr(ctx_off.exception, 'diagnostics'))

    def test_diagnostics_lookup_error_from_stale_vector_attaches(self):
        corpus = independent_corpus.generate()

        def stale(db, key, query):
            return [dict(turn_id=999999, seq=999, score=0.99, terms=[], question='zzz',
                         answer='yyy', source_hash='0' * 64, semantic=True)]

        with self.assertRaises(LookupError) as ctx:
            compare_dated(corpus, Budget(32768, 512), case_ids=['travel:1'],
                          vector_search=stale, diagnostics=True)
        exc = ctx.exception
        self.assertEqual(str(exc), 'Source not found')
        self.assertTrue(hasattr(exc, 'diagnostics'))
        self.assertEqual(exc.diagnostic_arm, 'embedding')
        self.assertIn('hot_handling', exc.diagnostics)
        self.assertEqual(exc.diagnostics['vector_status'], 'returned')
        self.assertIsNotNone(exc.diagnostics['vector_candidates'])
        self.assertTrue(any(c['turn_id'] == 999999 for c in exc.diagnostics['vector_candidates']))

        with self.assertRaises(LookupError) as ctx_off:
            compare_dated(corpus, Budget(32768, 512), case_ids=['travel:1'], vector_search=stale)
        self.assertFalse(hasattr(ctx_off.exception, 'diagnostics'))

    def test_recent_budget_skipped_not_mislabeled_already_in_recent(self):
        from case_studies.full_context_compare import _classify
        ctx = dict(links={}, recent=[dict(id=10)], seq_by_id={10: 5}, window=[dict(id=10)], direct=[], neighbors=[])
        trace = dict(hot=[], active=[], related=[], skipped=[5])
        outcome, reason, _ = _classify(dict(turn_id=10), ctx, trace, 'direct')
        self.assertEqual((outcome, reason), ('rejected', 'skipped_budget'))

    def test_stale_hash_vector_hit_labeled_distinctly(self):
        corpus = independent_corpus.generate()

        def stale_hash(db, key, query):
            row = db.execute("SELECT id FROM turns WHERE thread=? ORDER BY seq LIMIT 1", (key,)).fetchone()
            turn = memory.source(db, key, row['id'])
            card = recall.excerpt_card(turn, {'depot'}, 0.9)
            card.update(semantic=True, similarity_raw=0.9, source_hash='0' * 64)
            return [card]

        results, _ = compare_dated(corpus, Budget(32768, 512), case_ids=['travel:1'],
                                   vector_search=stale_hash, diagnostics=True)
        cand = results[0]['arms']['embedding']['diagnostics']['vector_candidates'][0]
        self.assertEqual(cand['outcome'], 'rejected')
        self.assertEqual(cand['reason'], 'stale_source_hash')

    def test_diagnostics_cli_opt_in(self):
        for flag, expect in (([], False), (['--diagnostics'], True)):
            output = StringIO()
            with patch('sys.argv', ['comparison', '--case', 'correction-chain'] + flag), redirect_stdout(output):
                main()
            result = json.loads(output.getvalue())
            if expect:
                self.assertTrue(result['diagnostics'])
                diag = result['cases'][0]['arms']['harness']['diagnostics']
                self.assertEqual(len(diag['prompt_sha256']), 64)
                self.assertIn('lexical_candidates', diag)
            else:
                self.assertNotIn('diagnostics', result)
                self.assertNotIn('diagnostics', result['cases'][0]['arms']['harness'])


if __name__ == '__main__':
    unittest.main()
