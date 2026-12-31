"""Synthetic provider quota observations; no network traffic."""
import json
import unittest
from unittest.mock import patch
from flicker_chat import providers, quota_metadata


class Response:
    def __init__(self, status=200, headers=None, body=None):
        self.status, self.headers, self.body = status, headers or {}, body
    def getheader(self, name):
        return self.headers.get(name.lower())
    def read(self, size):
        if self.body is None:
            raise AssertionError('error body must not be read')
        return json.dumps(self.body).encode()


class QuotaMetadataTests(unittest.TestCase):
    def test_header_formats_and_bounded_values(self):
        response = Response(429, {'x-ratelimit-limit-requests': '100',
            'x-ratelimit-remaining-requests': '0', 'x-ratelimit-reset-requests': '1m30s',
            'x-ratelimit-limit-tokens': '1000', 'x-ratelimit-remaining-tokens': '200',
            'x-ratelimit-reset-tokens': '500ms', 'retry-after': '3'})
        for provider in ('openai', 'openrouter', 'groq'):
            self.assertEqual(quota_metadata.response_metadata(provider, response, now=1000),
                {'http_status': 429, 'request_limit': 100, 'remaining_requests': 0,
                 'reset_requests_seconds': 90, 'token_limit': 1000, 'remaining_tokens': 200,
                 'reset_tokens_seconds': .5, 'retry_after_seconds': 3})
        self.assertEqual(quota_metadata.response_metadata('openai', Response(429, {'retry-after': '3', 'retry-after-ms': '1250'}), now=1000)['retry_after_seconds'], 1.25)
        response = Response(429, {'anthropic-ratelimit-requests-limit': '100',
            'anthropic-ratelimit-requests-reset': '1970-01-01T00:17:00Z',
            'anthropic-ratelimit-tokens-remaining': '9000', 'retry-after': '12'})
        self.assertEqual(quota_metadata.response_metadata('anthropic', response, now=1000),
            {'http_status': 429, 'request_limit': 100, 'reset_requests_seconds': 20,
             'remaining_tokens': 9000, 'retry_after_seconds': 12})
        response = Response(429, {'x-ratelimit-limit': '10', 'x-ratelimit-remaining': '0',
                                  'x-ratelimit-reset': '1020000'})
        self.assertEqual(quota_metadata.response_metadata('openrouter', response, now=1000),
            {'http_status': 429, 'request_limit': 10, 'remaining_requests': 0, 'reset_requests_seconds': 20})
        response = Response(429, {'x-ratelimit-limit-tokens': '9' * 10000,
            'x-ratelimit-reset-requests': '2hgarbage', 'retry-after': '999999999'})
        self.assertEqual(quota_metadata.response_metadata('openai', response, now=1000), {'http_status': 429})

    def test_missing_header_accessor_and_non_object_usage(self):
        response = type('MinimalResponse', (), {'status': 200})()
        self.assertEqual(quota_metadata.response_metadata('openai', response), {'http_status': 200})
        self.assertIsNone(quota_metadata.total_tokens('openai', []))

    def test_usage_requires_complete_actual_total_and_handles_cache(self):
        self.assertEqual(quota_metadata.total_tokens('anthropic', {'usage': {'input_tokens': 5,
            'output_tokens': 4, 'cache_read_input_tokens': 7, 'cache_creation_input_tokens': 2}}), 18)
        self.assertEqual(quota_metadata.total_tokens('anthropic', {'usage': {'input_tokens': 5, 'output_tokens': 4}}), 9)
        for provider, usage in [('anthropic', {'input_tokens': 5}), ('google', {'promptTokenCount': 5, 'candidatesTokenCount': 4}),
                                ('openai', {'prompt_tokens': 5})]:
            self.assertIsNone(quota_metadata.total_tokens(provider, {'usageMetadata' if provider == 'google' else 'usage': usage}))
        self.assertEqual(9, quota_metadata.total_tokens('openai',
                         {'usage': {'prompt_tokens': 5, 'completion_tokens': 4, 'prompt_tokens_details': {'cached_tokens': 3}}}))
        for provider, field in [('google', 'totalTokenCount'), ('openai', 'total_tokens'), ('xai', 'total_tokens'), ('openrouter', 'total_tokens')]:
            key = 'usageMetadata' if provider == 'google' else 'usage'
            self.assertEqual(quota_metadata.total_tokens(provider, {key: {field: 44}}), 44)
            for bad in (True, -1, 2**63, '44'):
                self.assertIsNone(quota_metadata.total_tokens(provider, {key: {field: bad}}))

    def test_chat_observes_status_and_usage_without_reading_error_body(self):
        response = Response(200, {'x-ratelimit-remaining-requests': '2'},
                            {'choices': [{'message': {'content': 'ok'}}], 'usage': {'prompt_tokens': 5, 'total_tokens': 9}})
        events = []
        with patch('http.client.HTTPSConnection') as conn, providers.chat_observer(events.append):
            conn.return_value.getresponse.return_value = response
            self.assertEqual(providers.generate('openai', 'model', [{'role': 'user', 'content': 'hi'}], api_key='key'), ('ok', 5))
        self.assertIn({'http_status': 200, 'remaining_requests': 2}, events)
        self.assertIn({'total_tokens': 9}, events)
        response = Response(402, {'retry-after': '10'})
        events = []
        with patch('http.client.HTTPSConnection') as conn, providers.chat_observer(events.append):
            conn.return_value.getresponse.return_value = response
            with self.assertRaisesRegex(RuntimeError, 'HTTP 402'):
                providers.generate('openrouter', 'model', [{'role': 'user', 'content': 'hi'}], api_key='key')
        self.assertIn({'http_status': 402, 'retry_after_seconds': 10}, events)

    def test_oauth_and_discovery_do_not_observe_quota(self):
        response = Response(200, {'retry-after': '10'}, {'data': []})
        events = []
        with patch('http.client.HTTPConnection') as conn, providers.chat_observer(events.append):
            conn.return_value.getresponse.return_value = response
            providers.local_models(1234)
        self.assertEqual(events, [])


if __name__ == '__main__':
    unittest.main()
