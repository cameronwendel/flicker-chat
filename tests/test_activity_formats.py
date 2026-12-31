import unittest

from flicker_chat import activity_formats as activity


class ActivityFormatTests(unittest.TestCase):
    def test_copilot_explicit_fields_and_separate_records(self):
        records = activity.parse_csv(b'provider,role,content,timestamp,other\nMicrosoft Copilot,user,Hello,2025-01-01,secret\nMicrosoft Copilot,assistant,Hi,,secret\n')
        self.assertEqual(2, len(records))
        self.assertEqual(('user', 'Hello', '2025-01-01'), tuple(records[0]['messages'][0][k] for k in ('role', 'text', 'timestamp')))
        self.assertIsNone(records[1]['messages'][0]['timestamp'])
        self.assertIsNone(records[1]['messages'][0]['parent_id'])
        self.assertNotIn('secret', str(records))
        self.assertTrue(records[0]['warnings'])

    def test_copilot_rejects_ambiguous_and_mixed(self):
        for raw in (b'role,content\nuser,hello\n',
                    b'provider,role,content\nOther,user,hello\n',
                    b'provider,role,content\nMicrosoft Copilot,user,ok\nOther,user,no\n',
                    b'provider,role,content,content\nMicrosoft Copilot,user,a,b\n',
                    b'provider,role,content\nMicrosoft Copilot,unknown,hello\n',
                    b'provider,role,content\nMicrosoft Copilot,user,"unterminated'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                activity.parse_csv(raw)

    def test_gemini_prompt_and_unknown_timestamp(self):
        records = activity.parse_activity([{'products': ['Gemini Apps'], 'title': 'Prompted Why?', 'time': '2025-01-01T00:00:00Z', 'details': [{'name': 'private'}]},
                                           {'products': ['Gemini Apps'], 'title': 'Prompted Again'}])
        self.assertEqual(('user', 'Why?', '2025-01-01T00:00:00Z'), tuple(records[0]['messages'][0][k] for k in ('role', 'text', 'timestamp')))
        self.assertIsNone(records[1]['messages'][0]['timestamp'])
        self.assertIsNone(records[0]['external_id'])
        self.assertNotIn('private', str(records))

    def test_gemini_rejects_unrelated_mixed_and_unsupported(self):
        valid = {'products': ['Gemini Apps'], 'title': 'Prompted Hi'}
        for data in ([], {}, [valid, {'products': ['Search'], 'title': 'Prompted Hi'}],
                     [{'products': ['Gemini Apps'], 'title': 'Visited Gemini Apps'}],
                     [{'products': ['Gemini Apps'], 'title': 'Prompted \ud800'}],
                     [{'products': ['Gemini Apps'], 'title': 'Prompted Hi', 'time': 2}]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                activity.parse_activity(data)


if __name__ == '__main__':
    unittest.main()
