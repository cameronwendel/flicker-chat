"""Live synthetic send, incremental index, restart and recall smoke test.

Uses only a temporary database and locally served models. Results are a small
integration check, not a measurement of model accuracy.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

from flicker_chat import memory, semantic
from flicker_chat.__main__ import Handler, initialize
from flicker_chat.budget import Budget
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chat-model', default='Granite-4.0-H-Tiny-4bit-DWQ')
    parser.add_argument('--embedding-model', default='Qwen3-Embedding-0.6B-4bit-DWQ')
    parser.add_argument('--profile', default='qwen3')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    embedding = dict(model=args.embedding_model, port=args.port, profile=args.profile,
                     revision='live-pipeline-smoke', threshold=.5)
    config = Connection('local', args.chat_model, args.port, Budget(32768, 128, 0))
    session = 'a' * 32
    with tempfile.TemporaryDirectory(prefix='flicker-chat-live-smoke-') as temp:
        path = Path(temp) / 'synthetic.sqlite3'
        initialize(path)
        def handler():
            instance = object.__new__(Handler)
            instance.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(config),
                                              embedding=EmbeddingConnection(embedding))
            return instance
        instance = handler()
        def call(db, action, key=None, **fields):
            instance.path = '/api/' + action
            return instance.dispatch(db, dict(thread=key, session=session,
                embedding_revision=instance.server.embedding.revision,
                revision=instance.server.sessions.get(session).revision, **fields))
        started = time.perf_counter()
        with closing(memory.connect(path)) as db:
            key = call(db, 'new')['current']
            texts = ['For the fictional expedition, the emergency phrase is violet otter. Remember this phrase.',
                     'The fictional weather report says light rain.',
                     'Our pretend supply list includes rope.',
                     'The fictional team will travel on a Tuesday.',
                     'The imaginary field station is by the lake.']
            for text in texts:
                call(db, 'send', key, text=text)
                with closing(memory.connect(path)) as worker:
                    while semantic.run_pending(worker, embedding):
                        pass
            indexed_before_restart = db.execute('SELECT count(*) FROM vector_data WHERE thread=?', (key,)).fetchone()[0]
        # Reopen every database connection and reconstruct all in-memory handler state.
        initialize(path)
        instance = handler()
        with closing(memory.connect(path)) as db:
            previous = call(db, 'state', key)
            result = call(db, 'send', key, text='What is the emergency phrase for our fictional expedition?')
            row = result['turns'][-1]
            trace = result['trace']
            evidence = [h['seq'] for h in trace['active']]
            answer = row['assistant']
            report = dict(chat_model=args.chat_model, embedding_model=args.embedding_model,
                          turns_before_restart=len(previous['turns']), indexed_before_restart=indexed_before_restart,
                          source_turn_in_active=1 in evidence, answer=answer,
                          answer_contains_phrase='violet otter' in answer.lower(),
                          source_timestamps_present=all(r['started_ms'] and r['completed_ms'] for r in previous['turns']),
                          provider=row['provider'], model=row['model'], elapsed_seconds=round(time.perf_counter()-started, 2),
                          limitation='One synthetic conversation; no inference about general accuracy.')
            print(json.dumps(report, indent=2))
            if indexed_before_restart < 2 or 1 not in evidence or not report['source_timestamps_present']:
                raise SystemExit('Pipeline did not retain the expected indexed source.')


if __name__ == '__main__':
    main()
