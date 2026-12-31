"""Compare the budget estimator with a local Granite tokenizer on synthetic requests.

This optional diagnostic needs a local Transformers installation and model tokenizer.
It makes no network calls. Tokenization uses the stored chat template and does not
measure provider usage, output, hidden prompts, caching, or API billing.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path

from flicker_chat import ledger, memory
from flicker_chat.budget import Budget
from . import year_corpus


def count_chat_tokens(tokenizer, messages):
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    return len(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', required=True, help='Local Granite tokenizer directory')
    parser.add_argument('--output', type=Path, help='Optional path to save JSON results')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if not tokenizer.chat_template:
        raise ValueError('Tokenizer does not provide a chat template')
    budget = Budget(32768, 512)
    thread = year_corpus.generate()['threads'][0]
    results = []
    with closing(memory.connect(':memory:')) as db:
        memory.install(db)
        key = memory.create(db)
        prior, ids = [], {}
        for i, row in enumerate(thread['turns'], 1):
            trace = memory.build(db, key, row['user'], budget=budget)
            full = [memory.message('system', memory.SYSTEM), *prior, memory.message('user', row['user'])]
            if i in (1, 10, 30, 100, 200, 360):
                def measure(messages):
                    return dict(estimated=budget.measure(memory.encode(messages), len(messages)),
                                granite_template_tokens=count_chat_tokens(tokenizer, messages))
                results.append(dict(turn=i, harness=measure(trace['messages']), full_history=measure(full)))
            memory.append(db, key, row['user'], row['assistant'], trace, 'model')
            prior.extend(memory.message(role, row[role]) for role in ('user', 'assistant') if row[role])
            ids[row['label']] = db.execute('SELECT id FROM turns WHERE thread=? AND seq=?', (key, i)).fetchone()[0]
            if row.get('replaces'):
                ledger.supersede(db, key, ids[row['replaces']], ids[row['label']])
    result = dict(model=Path(args.tokenizer).resolve().name, samples=results,
                  limitations='Six synthetic checkpoints from one thread. Local tokenizer and template, not API usage or billing.')
    payload = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding='utf-8')
    print(payload, end='')


if __name__ == '__main__':
    main()
