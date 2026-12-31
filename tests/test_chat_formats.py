import io
import json
import unittest
import zipfile

from flicker_chat import chat_formats


def raw(obj):
    return json.dumps(obj).encode()


def zipped(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for name, obj in entries:
            z.writestr(name, raw(obj))
    return buf.getvalue()


class ChatFormatTests(unittest.TestCase):
    def test_chatgpt_graph_and_omissions(self):
        source = {'id': 'c', 'title': 'Branch', 'current_node': 'b', 'mapping': {
            'root': {'message': None, 'parent': None},
            'a': {'parent': 'root', 'message': {'id': 'a', 'author': {'role': 'user'},
                 'create_time': 12.5, 'content': {'parts': ['hi', {'asset_pointer': 'x'}]}}},
            'b': {'parent': 'a', 'message': {'id': 'b', 'author': {'role': 'assistant'},
                 'content': {'parts': ['hello']}, 'metadata': {'model_slug': 'model'}}},
            'alt': {'parent': 'a', 'message': {'id': 'alt', 'author': {'role': 'assistant'},
                 'content': {'parts': ['alternative']}}}}}
        result, = chat_formats.parse(raw(source))
        self.assertEqual(('ChatGPT', 'c', 'b'), (result['provider'], result['external_id'], result['active_id']))
        self.assertEqual(['a', 'b', 'alt'], [m['id'] for m in result['messages']])
        self.assertEqual(('a', 'model'), (result['messages'][1]['parent_id'], result['messages'][1]['model']))
        self.assertEqual('hi', result['messages'][0]['text'])
        self.assertIn('Non-text content omitted', result['warnings'])
        self.assertIn('Some parent messages are missing from imported messages', result['warnings'])
        json.dumps(result, allow_nan=False).encode('utf-8')

    def test_chatgpt_numbered_zip_ignores_other_entries(self):
        item = {'mapping': {}, 'title': 'x'}
        result = chat_formats.parse(zipped([('conversations-1.json', [item]),
                                             ('conversations-2.json', [item]),
                                             ('private.json', {'other': True})]))
        self.assertEqual(2, len(result))
        self.assertIn('Other archive entries omitted', result[0]['warnings'])

    def test_open_webui_history(self):
        source = {'id': 'chat-id', 'chat': {'title': 'History', 'history': {'currentId': 'b', 'messages': {
            'a': {'id': 'a', 'role': 'user', 'content': 'first', 'timestamp': 123},
            'b': {'id': 'b', 'parentId': 'a', 'role': 'assistant', 'content': 'next', 'model': 'm'}}}}}
        c, = chat_formats.parse(raw([source]))
        self.assertEqual(('Open WebUI', 'chat-id', 'b'), (c['provider'], c['external_id'], c['active_id']))
        self.assertEqual(('a', 123), (c['messages'][1]['parent_id'], c['messages'][0]['timestamp']))
        self.assertEqual([], c['warnings'])

    def test_claude_and_unknown_parent(self):
        source = {'uuid': 'c', 'name': 'Example', 'chat_messages': [
            {'uuid': 'a', 'sender': 'human', 'text': 'hello', 'created_at': '2025-01-01'},
            {'uuid': 'b', 'sender': 'assistant', 'content': [{'type': 'text', 'text': 'hi'}, {'type': 'image'}]}]}
        c, = chat_formats.parse(zipped([('conversations.json', [source])]))
        self.assertEqual('Claude', c['provider'])
        self.assertEqual(('human', None, 'hi'), (c['messages'][0]['role'], c['messages'][1]['parent_id'], c['messages'][1]['text']))
        self.assertIn('Non-text content omitted', c['warnings'])
        self.assertIn('Some parent links are unavailable', c['warnings'])

    def test_ancillary_records_and_bare_webui_history(self):
        chat, = chat_formats.parse(raw([{"mapping": {}}, {"folder": "unrelated"}]))
        self.assertIn("Non-conversation records omitted", chat["warnings"])
        chat, = chat_formats.parse(raw({"history": {"messages": {"m": {"role": "user", "content": "hi"}}}}))
        self.assertEqual("hi", chat["messages"][0]["text"])

    def test_unsafe_zip_member_is_never_followed(self):
        buf = io.BytesIO()
        entry = zipfile.ZipInfo("conversations.json")
        entry.external_attr = 0o120777 << 16
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(entry, raw({"mapping": {}}))
        with self.assertRaises(ValueError):
            chat_formats.parse(buf.getvalue())

    def test_invalid_and_limits(self):
        for data in (b'{', b'[]', b'{"mapping":{},"x":"\\ud800"}', b'{"mapping":{},"x":NaN}', b'PK\x03\x04garbage', b'{}', b'{"mapping":{},"mapping":{}}', raw({'messages': []})):
            with self.subTest(data=data), self.assertRaises(ValueError):
                chat_formats.parse(data)
        with self.assertRaises(ValueError):
            chat_formats.parse(b'x' * (chat_formats.MAX_BYTES + 1))
        with self.assertRaises(ValueError):
            chat_formats.parse(raw({'chat': {'history': {}, 'messages': None}}))

    def test_archive_paths_and_graph_key_mismatch(self):
        item = {'mapping': {}}
        for entries in ([('../conversations.json', [item])],
                        [('a/conversations.json', [item]), ('b/conversations.json', [item])],
                        [('conversations.json', [item]), ('CONVERSATIONS.JSON', [item])]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                chat_formats.parse(zipped(entries))
        with self.assertRaises(ValueError):
            chat_formats.parse(raw({'mapping': {'a': {'message': {'id': 'b'}}}}))
        c, = chat_formats.parse(raw({'conversation_id': 'cid', 'mapping': {}}))
        self.assertEqual('cid', c['external_id'])

    def test_duplicate_and_cycle(self):
        duplicate = {'chat': {'messages': [{'id': 'x'}, {'id': 'x'}]}}
        with self.assertRaises(ValueError):
            chat_formats.parse(raw(duplicate))
        cycle = {'chat': {'history': {'currentId': 'missing', 'messages': {
            'a': {'id': 'a', 'parentId': 'b'}, 'b': {'id': 'b', 'parentId': 'a'}}}}}
        with self.assertRaises(ValueError):
            chat_formats.parse(raw(cycle))
        cycle['chat']['history']['messages']['b']['parentId'] = None
        c, = chat_formats.parse(raw(cycle))
        self.assertIn('Active message is missing from imported messages', c['warnings'])


if __name__ == '__main__':
    unittest.main()
