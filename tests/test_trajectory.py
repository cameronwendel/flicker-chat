"""Synthetic-only capture tests. No provider connections or private data."""

import json
import unittest

from flicker_chat.trajectory import SyntheticTrajectory


class TrajectoryTests(unittest.TestCase):
    def test_exact_approved_values_are_detached(self):
        request = {"messages": [{"role": "user", "content": "synthetic task"}]}
        response = {"text": "synthetic reply"}
        capture = SyntheticTrajectory(lambda body: response, approved_requests=[request],
                                      approved_responses=[response])
        self.assertEqual(response, capture(request))
        request["messages"][0]["content"] = "changed"
        exported = capture.export()
        self.assertEqual("synthetic task", exported["records"][0]["request"]["value"]["messages"][0]["content"])
        exported["records"].clear()
        self.assertEqual(1, len(capture.export()["records"]))

    def test_unknown_payload_and_exception_are_never_retained(self):
        private = "private fixture sentinel"
        def fail(body):
            raise RuntimeError(private)
        capture = SyntheticTrajectory(fail)
        with self.assertRaises(RuntimeError):
            capture({"content": private})
        record = capture.export()
        self.assertNotIn(private, json.dumps(record))
        self.assertEqual("unapproved", record["records"][0]["request"]["omitted"])
        self.assertEqual("failed", record["records"][0]["outcome"])

    def test_credential_like_approval_rejected(self):
        for fixture in ({"api_key": "anything"}, {"content": "sk-abcdefghijklm"},
                        {"Authorization": "anything"}, {"content": "Bearer abcdefghijk"}):
            with self.subTest(fixture=fixture), self.assertRaises(ValueError):
                SyntheticTrajectory(lambda body: body, approved_requests=[fixture])

    def test_bounded_capture_does_not_change_responder(self):
        body, reply = {"text": "a" * 20}, {"text": "b" * 20}
        capture = SyntheticTrajectory(lambda value: reply, approved_requests=[body],
                                      approved_responses=[reply], max_rounds=1, max_bytes=40)
        self.assertEqual(reply, capture(body))
        self.assertEqual(reply, capture(body))
        record = capture.export()
        self.assertEqual(2, record["rounds"])
        self.assertEqual(1, record["omitted_rounds"])
        self.assertEqual("capture_limit", record["records"][0]["response"]["omitted"])

    def test_invalid_json_is_omitted(self):
        capture = SyntheticTrajectory(lambda body: object())
        capture(object())
        record = capture.export()["records"][0]
        self.assertEqual("invalid_json", record["request"]["omitted"])
        self.assertEqual("invalid_json", record["response"]["omitted"])

    def test_wraps_synthetic_planning_responder(self):
        from flicker_chat import provider_tools, tool_loop
        from flicker_chat.projects import ProjectSnapshot
        names = dict(zip((d.name for d in sorted(tool_loop.TOOLS, key=lambda t: t.name)),
                         (t["function"]["name"] for t in provider_tools.encode(
                             "openai", tool_loop.TOOLS, supports_tools=True)[0])))
        responses = [
            {"choices": [{"message": {"tool_calls": [{"id": "a", "type": "function",
                "function": {"name": names["project.read"], "arguments": '{"path":"a.py","start":1,"end":1}'}}]}}]},
            {"choices": [{"message": {"tool_calls": [{"id": "b", "type": "function",
                "function": {"name": names["project.propose"], "arguments":
                    '{"path":"a.py","start":1,"end":1,"replacement":"x = 2\\n"}'}}]}}]},
        ]
        iterator = iter(responses)
        capture = SyntheticTrajectory(lambda body: next(iterator), approved_responses=responses)
        snapshot = ProjectSnapshot.create("fixture", {"a.py": "x = 1\n"})
        plan = tool_loop.plan(snapshot, "Change x", capture)
        self.assertEqual("x = 2\n", plan.edit.apply(snapshot).content("a.py"))
        record = capture.export()
        self.assertEqual(2, record["rounds"])
        self.assertEqual("unapproved", record["records"][0]["request"]["omitted"])
        self.assertEqual(responses[1], record["records"][1]["response"]["value"])
