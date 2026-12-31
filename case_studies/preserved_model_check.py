"""Exercise an explicitly preserved passage through each local embedding model.

Uses an isolated synthetic database and the actual handler, queue and encoder.
The chat provider is offline. Run with --model MODEL --profile PROFILE.
"""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace

from flicker_chat import memory, semantic
from flicker_chat.__main__ import Handler, initialize
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    settings = dict(model=args.model, port=args.port, profile=args.profile,
                    revision='passage-smoke-v1', threshold=0.5)
    semantic.validate_settings(**settings)
    with tempfile.TemporaryDirectory(prefix='harness-passage-') as tmp:
        path = Path(tmp) / 'test.sqlite3'
        initialize(path)
        handler = object.__new__(Handler)
        handler.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(Connection()),
                                         embedding=EmbeddingConnection())
        session = 'a' * 32
        def call(db, route, key=None, **fields):
            handler.path = '/api/' + route
            return handler.dispatch(db, dict(thread=key, session=session,
                embedding_revision=handler.server.embedding.revision,
                revision=handler.server.sessions.get(session).revision, **fields))
        with closing(memory.connect(path)) as db:
            key = call(db, 'new')['current']
            old_text = 'The depot is in the back yard; pickup is Tuesday.'
            new_text = 'Change pickup to Thursday.'
            old = call(db, 'send', key, text=old_text)['turns'][-1]['id']
            new = call(db, 'send', key, text=new_text)['turns'][-1]['id']
            call(db, 'correct', key, older=old, newer=new)
            for text in ('Weather is cloudy.', 'Please check the gate.', 'The notebook is ready.'):
                call(db, 'send', key, text=text)
            handler.server.embedding = EmbeddingConnection(settings)
            with db:
                semantic.enqueue(db, key, settings)
            with closing(memory.connect(path)) as worker:
                while semantic.run_pending(worker, settings):
                    pass
            space = semantic.fingerprint(**settings)
            count = db.execute('SELECT count(*) FROM vector_data WHERE thread=? AND space=?', (key, space)).fetchone()[0]
            assert count == 2 and semantic.status(db, key, settings)['pending'] == 0
            span = 'The depot is in the back yard'
            start = old_text.index(span)
            selection = dict(source_id=old, replacement_id=new, start=start, end=start+len(span),
                text=span, source_hash=hashlib.sha256(old_text.encode()).hexdigest(),
                replacement_hash=hashlib.sha256(new_text.encode()).hexdigest())
            result = call(db, 'send', key, text='Where is the depot?', preserved_passage=selection)
            trace = result['trace']
            assert trace['embedding_warning'] is None
            assert 'pickup is Tuesday' not in str(trace['messages'])
            notes = trace['messages'][-1]['content']
            assert notes.count(span) == 1 and notes.count(new_text) == 1
            assert old_text not in notes and 'pickup is Tuesday' not in notes
            refs = result['turns'][-1]['evidence']
            assert any(r['seq'] == 1 and (r['start'], r['end']) == (start, start + len(span)) for r in refs)
            assert any(r['seq'] == 2 and r['start'] == 0 and r['end'] == len(new_text) for r in refs)
            next_result = call(db, 'send', key, text='What is the weather?')
            assert span not in str(next_result['trace']['messages'])
            saved = call(db, 'retain-passage', key, selection=selection)
            assert len(saved['retained']) == 1
            automatic = call(db, 'send', key, text='Where is the depot?')
            assert any(hit.get('label') == 'user-confirmed surviving passage' for hit in automatic['trace']['active'])
            assert span in str(automatic['trace']['messages'])
            assert 'pickup is Tuesday' not in str(automatic['trace']['messages'])
            call(db, 'revoke-passage', key, passage_id=saved['retained'][0]['id'])
            print(json.dumps(dict(model=args.model, profile=args.profile, indexed=True,
                exact_passage_and_correction=True, original_superseded_text_excluded=True,
                receipts_verified=True, attachment_not_reused=True, confirmed_recall=True,
                revoked=True)))


if __name__ == '__main__':
    main()
