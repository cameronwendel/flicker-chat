"""Hand-authored lexical challenge; synthetic content, no model calls.

Run with python3 -m case_studies.adversarial_recall. Missing a source is distinct
from admitting an irrelevant candidate; neither measures generated-answer accuracy.
"""
import json
from collections import defaultdict
from contextlib import closing

from flicker_chat import ledger, memory, recall

# Each item is independently written. The expected source is not passed to search.
CASES = [
    ('one_word', 'The kestrel workshop begins at dawn.', 'kestrel', True),
    ('exact_identifier', 'Package ZX-412 belongs in the cold room.', 'Where is ZX-412?', True),
    ('detail_present', 'For Project Morrow, the launch budget is 450 dollars.', 'What is the budget for Project Morrow?', True),
    ('topic_only_missing', 'For Project Morrow, the launch budget is 450 dollars.', 'What is the password for Project Morrow?', False),
    ('topic_only_missing', 'At Briar Farm we will collect apples on Friday.', 'What is Briar Farm’s bank account?', False),
    ('partial_query', 'The map was packed in the yellow satchel.', 'Where did we pack the map?', True),
    ('morphology', 'The delay in preparations came from rain.', 'Why were preparations delayed?', True),
    ('unsupported_attribute', 'Leonie will manage the school exhibit.', 'What time will Leonie arrive at the school exhibit?', False),
    ('question_mark', 'Where should the brass key go?', 'brass key', True),
    ('distinct_subject', 'The Cedar code is 723; the Aspen code is 519.', 'What is the Aspen code?', True),
    ('generic_noun', 'The blue train leaves from platform four.', 'What is the blue train ticket price?', False),
    ('one_word', 'The windscreen is in the black backpack.', 'windscreen', True),
    ('explicit_id_mismatch', 'Case AB-123 has a signed receipt.', 'Where is receipt AB-124?', False),
    ('partial_query', 'Keep the inventory on the upper shelf.', 'Where is the inventory?', True),
    ('ambiguous_pronoun', 'The photographer hired a driver.', 'Where did we leave it?', False),
]


def main():
    result = defaultdict(lambda: dict(total=0, passed=0))
    details = []
    for kind, source, query, expected in CASES:
        with closing(memory.connect(':memory:')) as db, db:
            memory.install(db)
            key = memory.create(db)
            memory.append(db, key, source, '', memory.build(db, key, source), 'offline')
            for text in ('The meeting ended.', 'We can continue tomorrow.', 'The weather is clear.'):
                memory.append(db, key, text, '', memory.build(db, key, text), 'offline')
            active = memory.build(db, key, query)['active']
            found = any(h['seq'] == 1 for h in active)
            ok = found == expected
            result[kind]['total'] += 1
            result[kind]['passed'] += ok
            details.append(dict(kind=kind, query=query, expected=expected, found=found, passed=ok))
    # Verify a replacement is resolved to its later turn, and the predecessor is not packed.
    with closing(memory.connect(':memory:')) as db, db:
        memory.install(db)
        key = memory.create(db)
        for text in ('The lantern uses a red battery.', 'Use a blue battery for the lantern instead.',
                     'We paused.', 'No other changes.', 'The team went home.'):
            memory.append(db, key, text, '', memory.build(db, key, text), 'offline')
        ids = db.execute('SELECT id FROM turns WHERE thread=? ORDER BY seq', (key,)).fetchall()
        ledger.supersede(db, key, ids[0][0], ids[1][0])
        trace = memory.build(db, key, 'Which battery for the lantern?')
        seqs = [h['seq'] for h in trace['active']]
        ok = 2 in seqs and 1 not in seqs
        result['correction']['total'] += 1
        result['correction']['passed'] += ok
        details.append(dict(kind='correction', expected='turn 2 only', found=seqs, passed=ok))
    # Inject a semantic candidate with different vocabulary to guard against
    # requiring a lexical overlap for all vector-sourced evidence.
    with closing(memory.connect(':memory:')) as db, db:
        memory.install(db)
        key = memory.create(db)
        for text in ('Take the red bicycle to the ferry.', 'The rain stopped.',
                     'We spoke with the keeper.', 'Pack an extra coat.'):
            memory.append(db, key, text, '', memory.build(db, key, text), 'offline')
        row = db.execute('SELECT * FROM turns WHERE thread=? AND seq=1', (key,)).fetchone()
        hit = recall.excerpt_card(row, set(), .9)
        hit['semantic'] = True
        trace = memory.build(db, key, 'Which vehicle are we bringing?', vector_hits=[hit])
        ok = any(h['seq'] == 1 for h in trace['active'])
        result['semantic_paraphrase']['total'] += 1
        result['semantic_paraphrase']['passed'] += ok
        details.append(dict(kind='semantic_paraphrase', expected=True, found=ok, passed=ok))
    print(json.dumps(dict(groups=dict(result), details=details,
                          limitation='Small hand-authored diagnostic; semantic candidate is simulated, no generation or real vector model.'), indent=2))


if __name__ == '__main__':
    main()
