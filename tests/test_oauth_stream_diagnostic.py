import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from case_studies import oauth_stream_diagnostic as d
from flicker_chat import oauth_openai, providers


class StreamDiagnosticTests(unittest.TestCase):
    def test_records_only_allowlisted_terminal_category(self):
        failure = dict(type="response.failed", response=dict(error=dict(
            code="subscription_sharing_usage_unavailable", message="secret text")))
        events = [dict(type="response.output_text.delta", delta="private answer"), failure]
        responses = [io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)),
                     io.BytesIO(b'data: {"type":"error","error":{"code":"secret-token-value"}}\n\n'),
                     io.BytesIO(b'{"error":{"code":"invalid_request_error","param":"model","message":"secret"}}')]
        conn = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "categories.jsonl"
            with d.record_failures(path), patch.object(providers, "model_connection", return_value=conn):
                for response, status in zip(responses, [200, 200, 400]):
                    response.status = status
                    conn.getresponse.return_value = response
                    with self.assertRaises(RuntimeError):
                        oauth_openai.generate("model", [dict(role="user", content="private prompt")],
                                              api_key="secret-key", port=1234, max_output=4096)
            with self.assertRaises(FileExistsError), d.record_failures(path):
                self.fail("must not replace prior diagnostics")
            text = path.read_text()
            self.assertEqual([json.loads(line) for line in text.splitlines()], [
                dict(status=200, event="response.failed", code="subscription_sharing_usage_unavailable"),
                dict(status=200, event="error", code="other_or_missing"),
                dict(status=400, event="http_error", code="invalid_request_error", param="model"),
            ])
            self.assertNotRegex(text, "private|secret")


if __name__ == "__main__":
    unittest.main()
