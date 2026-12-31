"""Offline synthetic receipts for the coding response audit."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from case_studies import coding_response_audit as audit


def digest(data, sort=False):
    wire = json.dumps(data, sort_keys=sort, separators=(",", ":")).encode()
    return hashlib.sha256(wire).hexdigest()


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.run = self.root / "fixture"
        self.run.mkdir()
        self.records = []
        self.rounds = [dict(round=0, injected=True)]
        self.summary = dict(result=dict(trials=[dict(rounds=self.rounds, preview_performed=True)]),
                            metrics=dict(attempts=0, responses=0))

    def pair(self, name=None, *, error=None, finish="tool_calls", probe=False, errors=()):
        phase = "probe" if probe else "planning"
        tools = json.loads(json.dumps(audit._WIRE[phase]))
        body = dict(tools=tools, messages=[dict(role="user", content="private-fixture")])
        if probe:
            body["tool_choice"] = dict(type="function", function=dict(name=tools[0]["function"]["name"]))
        else:
            self.rounds.append(dict(round=len(self.rounds), injected=False, request_sha256=digest(body, True),
                                    tools=["project.propose"], errors=list(errors)))
        payload = dict(body, model="synthetic", stream=False, max_tokens=1024)
        number = len(self.records) // 2 + 1
        self.records.append(dict(event="request", phase=phase, call=number, payload=payload,
                                 request_sha256=digest(payload)))
        self.summary["metrics"]["attempts"] += 1
        if error:
            self.records.append(dict(event="error", call=number, error=error))
            return
        message = {}
        if name:
            args = dict(path="fixture.py", start=1, end=2, replacement="raise SystemExit()")
            function = dict(name=name, arguments=json.dumps(args))
            message["tool_calls"] = [dict(id="reused", type="function", function=function)]
        reply = dict(choices=[dict(message=message, finish_reason=finish)])
        self.records.append(dict(event="response", call=number, response=reply))
        self.summary["metrics"]["responses"] += 1

    def check_cli(self, expected):
        raw = "".join(json.dumps(row) + "\n" for row in self.records)
        (self.run / "raw.jsonl").write_text(raw)
        (self.run / "summary.json").write_text(json.dumps(self.summary))
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(audit.main([str(self.run), str(self.root), str(self.root)]), expected)
        self.assertEqual((self.run / "raw.jsonl").read_text(), raw)
        self.assertNotIn("private-fixture", out.getvalue() + err.getvalue())
        if expected:
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue())
        else:
            return json.loads(out.getvalue())

    def test_disjoint_outcomes_and_overlapping_roots(self):
        self.pair(probe=True, error="server_invalid_tool_call")
        self.pair(error="private-fixture")
        self.pair(finish="length")
        self.pair(finish="stop")
        self.pair("undeclared")
        proposal = audit._WIRE["planning"][0]["function"]["name"]
        self.pair(proposal, errors=["invalid_python"])
        self.pair(proposal)
        self.rounds = []
        self.summary["result"]["trials"].append(dict(rounds=self.rounds, preview_performed=True))
        self.pair(proposal)
        report = self.check_cli(0)
        self.assertEqual((report["runs"], report["requests"], report["responses"]), (1, 8, 6))
        self.assertEqual(report["injected_rounds"], 1)
        self.assertEqual(report["probe"], {"server_invalid_tool_call": 1})
        self.assertEqual(report["planning"], dict(accepted=2, parser_rejected=1, absent_call=1,
                                                 planner_rejected=1, truncated=1, other_transport_error=1))
        self.assertEqual(report["reported_proposals"], dict(invalid_python=1, preview=1))

    def test_misaligned_and_missing_receipts(self):
        self.pair()
        self.records[1]["call"] = 2
        self.check_cli(2)
        self.records[1]["call"] = 1
        self.rounds[-1]["request_sha256"] = "bad"
        self.check_cli(2)
        self.rounds.pop()
        self.check_cli(2)
        self.records.pop()
        self.check_cli(2)

    def test_changed_payload_and_rehashed_probe_schema(self):
        self.pair(probe=True)
        request = self.records[0]
        request["payload"]["model"] = "changed"
        self.check_cli(2)
        request["payload"]["tools"][0]["function"]["parameters"]["required"] = []
        request["request_sha256"] = digest(request["payload"])
        self.check_cli(2)
