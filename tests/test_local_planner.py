"""Offline local planning with a real audit owner and fake HTTP transport."""

from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flicker_chat import backup, chat_trace, egress, local_planner, memory, owner, provider_tools, runtime_startup, tool_loop
from flicker_chat.__main__ import initialize
from flicker_chat.projects import ProjectSnapshot


class LocalPlannerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = root / "fixture.sqlite3"
        self.lease = self.enterContext(backup.lease(self.path))
        initialize(self.path, admission=self.lease, agent_mode=True)
        self.pair = runtime_startup.startup(self.lease)
        self.snapshot = ProjectSnapshot.create("fixture", {"a.py": "x = 1\n"})
        self.binding = local_planner.Binding("mock", 1234, self.snapshot.digest, "r1")
        self.confirmed = []
        self.requests = []
        self.models = ["mock"]
        self.malformed = False
        self.on_confirm = lambda action, request: True
        self.owner = owner.Owner(egress.EgressPolicy(offline_only=True), self.pair,
                                 verify=self.verify, confirm=self.confirm)
        self.enterContext(patch("socket.socket", side_effect=AssertionError("real network")))
        self.enterContext(patch("http.client.HTTPConnection", side_effect=lambda *a, **k: FakeConnection(self)))

    def verify(self):
        self.pair[0].assert_association(runtime_startup.association(self.lease))

    def confirm(self, action, request):
        self.confirmed.append((action.capability, request.purpose))
        return self.on_confirm(action, request)

    def plan(self, **changes):
        args = dict(model="mock", port=1234, input_limit=8192, max_output=512,
                    check_live=lambda: self.binding, owner=self.owner)
        args.update(changes)
        return local_planner.plan(self.snapshot, "Change x", **args)

    def response(self, method, path, body):
        self.requests.append((method, path, body))
        if path == "/v1/models":
            return {"data": [{"id": m} for m in self.models]}
        payload = json.loads(body)
        if self.malformed:
            return {"choices": []}
        if "tool_choice" in payload:
            name = payload["tools"][0]["function"]["name"]
            args = {"value": "ok"}
        else:
            names = dict(zip((d.name for d in sorted(tool_loop.TOOLS, key=lambda d: d.name)),
                             (t["function"]["name"] for t in payload["tools"])))
            if not any(m["role"] == "tool" for m in payload["messages"]):
                name, args = names["project.read"], dict(path="a.py", start=1, end=1)
            else:
                name, args = names["project.propose"], dict(path="a.py", start=1, end=1,
                                                           replacement="x = 2\n")
        return {"model": "mock", "choices": [{"message": {"tool_calls": [{"id": "call_" + name, "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}]}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3,
                          "prompt_tokens_details": {"cached_tokens": 2}}}

    def test_round_trip_all_requests_are_owner_admitted(self):
        plan = self.plan()
        self.assertEqual("x = 2\n", plan.edit.apply(self.snapshot).content("a.py"))
        self.assertEqual(4, len(self.requests))
        self.assertEqual("/v1/models", self.requests[0][1])
        self.assertEqual(2, len(plan.rounds))
        self.assertEqual(12, plan.rounds[0]["usage"]["input_tokens"])
        self.assertEqual(2, plan.rounds[0]["usage"]["cached_tokens"])
        self.assertEqual(1, plan.rounds[0]["discovery_requests"])
        self.assertEqual(4, sum(cap == "net_egress" for cap, _ in self.confirmed))
        self.assertFalse(self.pair[0].unresolved())
        for method, path, body in self.requests[1:]:
            self.assertEqual(512, json.loads(body)["max_tokens"])
            self.assertLessEqual(len(body), 8192)

    def test_private_receipts_link_the_actual_payload_and_report_usage(self):
        with closing(memory.connect(self.path)) as db:
            def approve(*args):
                self.assertFalse(db.in_transaction)
                return True
            self.on_confirm = approve
            plan = self.plan(receipt_db=db)
            rows = list(reversed(chat_trace.recent(db)))
        self.assertEqual(3, len(rows))
        self.assertEqual("planner_probe_response_received", rows[0]["status"])
        self.assertEqual(rows[0]["id"], plan.rounds[0]["probe_transport"]["receipt_id"])
        for row, request in zip(rows, self.requests[1:]):
            self.assertEqual(hashlib.sha256(request[2]).hexdigest(), row["request_sha256"])
            self.assertEqual((12, 3, 2), (row["input_tokens"], row["output_tokens"], row["cached_input_tokens"]))
            self.assertNotIn("a.py", repr(row))
            self.assertNotIn("Change x", repr(row))
        for row, item in zip(rows[1:], plan.rounds):
            self.assertEqual(row["id"], item["receipt_id"])
            self.assertEqual(row["assembly_sha256"], item["request_sha256"])
            self.assertEqual(row["request_sha256"], item["wire_sha256"])

    def test_planner_approval_refusal_has_no_wire_hash(self):
        self.on_confirm = lambda action, request: len(self.requests) == 0
        with closing(memory.connect(self.path)) as db:
            with self.assertRaises(egress.EgressDenied):
                self.plan(receipt_db=db)
            row, = chat_trace.recent(db)
            self.assertEqual("planner_probe_failed_before_dispatch", row["status"])
            self.assertIsNone(row["request_sha256"])

    def test_unknown_model_and_missing_owner_fail_closed(self):
        with self.assertRaises(ValueError):
            self.plan(owner=None)
        self.assertFalse(self.requests)
        self.models = ["different"]
        with self.assertRaisesRegex(ValueError, "not observed"):
            self.plan()
        self.assertEqual(1, len(self.requests))

    def test_stale_binding_before_and_during_approval(self):
        self.binding = replace(self.binding, source_digest="0" * 64)
        with self.assertRaises(ValueError):
            self.plan()
        self.assertFalse(self.requests)
        self.binding = replace(self.binding, source_digest=self.snapshot.digest)
        def mutate(action, request):
            self.binding = replace(self.binding, revision="r2")
            return True
        self.on_confirm = mutate
        with self.assertRaises((ValueError, egress.EgressDenied)):
            self.plan()
        self.assertFalse(self.requests)

    def test_missing_approval_and_malformed_probe(self):
        self.on_confirm = lambda action, request: False
        with self.assertRaises(egress.EgressDenied):
            self.plan()
        self.assertFalse(self.requests)
        self.on_confirm = lambda action, request: True
        self.malformed = True
        with self.assertRaises(ValueError):
            self.plan()
        self.assertEqual(2, len(self.requests))

    def test_limits_and_invalid_model_never_dispatch_planning(self):
        for args in (dict(model="https://host"), dict(port=0), dict(max_output=0),
                     dict(input_limit=100), dict(max_output=5000)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.plan(**args)
        self.assertFalse(self.requests)
        with self.assertRaisesRegex(ValueError, "Essential context"):
            self.plan(input_limit=1024)
        self.assertTrue(all(path == "/v1/models" or "tool_choice" in json.loads(body)
                            for _, path, body in self.requests))

    def test_wrong_model_and_oversized_response_stop_before_planning(self):
        original = self.response
        for change in (lambda r: dict(r, model="other"), lambda r: dict(r, noise="x" * 65536)):
            self.requests.clear()
            def altered(method, path, body):
                response = original(method, path, body)
                return change(response) if path == "/v1/chat/completions" else response
            with patch.object(self, "response", side_effect=altered):
                with self.assertRaisesRegex(ValueError, "Unexpected local model response"):
                    self.plan()
            self.assertEqual(2, len(self.requests))

    def test_probe_without_native_call_is_not_support(self):
        original = self.response
        def no_call(method, path, body):
            response = original(method, path, body)
            if path == "/v1/chat/completions":
                return {"model": "mock", "choices": [{"message": {"content": "ok"}}]}
            return response
        with patch.object(self, "response", side_effect=no_call):
            with self.assertRaisesRegex(ValueError, "native tool support"):
                self.plan()
        self.assertEqual(2, len(self.requests))

    def test_reported_output_over_limit_is_rejected(self):
        original = self.response
        def over_limit(method, path, body):
            response = original(method, path, body)
            if path == "/v1/chat/completions":
                response["usage"]["completion_tokens"] = 513
            return response
        with patch.object(self, "response", side_effect=over_limit):
            with self.assertRaisesRegex(ValueError, "output allowance"):
                self.plan()
        self.assertEqual(2, len(self.requests))

    def test_later_round_denial_never_sends_that_round(self):
        def deny_after_probe(action, request):
            return not (request.purpose == "chat" and len(self.requests) >= 2)
        self.on_confirm = deny_after_probe
        with self.assertRaises(egress.EgressDenied):
            self.plan()
        self.assertEqual(2, len(self.requests))


class FakeConnection:
    def __init__(self, test):
        self.test = test
        self.data = None

    def set_debuglevel(self, level):
        pass

    def request(self, method, path, body, headers):
        self.data = self.test.response(method, path, body)

    def getresponse(self):
        return FakeResponse(self.data)

    def close(self):
        pass


class FakeResponse:
    status = 200

    def __init__(self, value):
        self.value = value

    def read(self, limit):
        return json.dumps(self.value).encode()[:limit]
