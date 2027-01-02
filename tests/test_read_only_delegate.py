import threading
import unittest
from unittest.mock import patch

from flicker_chat import read_only_delegate as delegate


class ReadOnlyDelegateTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(task="Find mistakes", source="Only this source", label="excerpt")
        self.options = dict(model="local-model", port=1234, parent_budget=12000, share=6000)
        self.response = {"choices": [{"message": {"content": "No mistakes found."},
                                     "finish_reason": "stop"}]}

    def test_single_fresh_request_only_contains_selected_source(self):
        with patch.object(delegate.providers, "_request", return_value=self.response) as request:
            result = delegate.run(self.data, **self.options)
        args = request.call_args.args
        self.assertEqual(args[:4], ("local", 1234, "", "/v1/chat/completions"))
        payload = args[4]
        self.assertEqual(len(payload["messages"]), 2)
        self.assertNotIn("tools", payload)
        self.assertIn("Only this source", payload["messages"][1]["content"])
        self.assertEqual(result["state"], "completed")
        self.assertLessEqual(result["allocation_units"], result["delegated_share"])

    def test_invalid_allocation_never_dispatches(self):
        for options in (dict(self.options, share=10), dict(self.options, share=13000)):
            with self.subTest(options=options), patch.object(delegate.providers, "_request") as request:
                with self.assertRaises(ValueError):
                    delegate.run(self.data, **options)
                request.assert_not_called()

    def test_cancellation_before_and_after_dispatch(self):
        cancelled = threading.Event()
        cancelled.set()
        with patch.object(delegate.providers, "_request") as request:
            with self.assertRaises(delegate.Cancelled):
                delegate.run(self.data, cancelled=cancelled, **self.options)
            request.assert_not_called()
        cancelled.clear()
        def response(*args, **kwargs):
            cancelled.set()
            return self.response
        with patch.object(delegate.providers, "_request", side_effect=response):
            with self.assertRaises(delegate.Cancelled):
                delegate.run(self.data, cancelled=cancelled, **self.options)

    def test_tool_calls_are_rejected(self):
        response = {"choices": [{"message": {"content": "x", "tool_calls": [{"id": "1"}]},
                                 "finish_reason": "stop"}]}
        with patch.object(delegate.providers, "_request", return_value=response):
            with self.assertRaises(RuntimeError):
                delegate.run(self.data, **self.options)


if __name__ == "__main__":
    unittest.main()
