"""Replay saved local coding matrix receipts offline, without running any tools or edits.

Each request has one outcome in its phase. Proposal outcomes and non-edit
errors are subsets of accepted planning replies, copied from trial receipts.
Hashes check request alignment. Responses and reported results are unsigned.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from flicker_chat import provider_tools, tool_loop, tool_protocol


_PROBE = tool_protocol.ToolDefinition(
    "probe.check", "Return the value ok.",
    '{"type":"object","properties":{"value":{"type":"string"}},"required":["value"],"additionalProperties":false}')
_TOOLS = {"probe": (_PROBE,), "planning": tool_loop.TOOLS}
_WIRE = {phase: provider_tools.encode("openai", tools, supports_tools=True)[0]
         for phase, tools in _TOOLS.items()}
_TRANSPORT = {"wall_clock_timeout", "server_invalid_tool_call", "server_incomplete_tool_call"}
_ERRORS = {"invalid_path", "invalid_python", "bad_range", "invalid_edit", "invalid_tool_input"}


def _encode(value, *, sorted_keys=False):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=sorted_keys,
                      separators=(",", ":")).encode()


def _require(condition):
    if not condition:
        raise ValueError("Inconsistent coding receipts.")


def _replay(phase, reply, seen):
    try:
        choice = reply["choices"][0]
        reason, refusal = choice.get("finish_reason"), choice["message"].get("refusal")
    except (LookupError, AttributeError, TypeError):
        return "parser_rejected", ()
    if reason == "content_filter" or refusal:
        return "refused", ()
    if reason == "length":
        return "truncated", ()
    if phase == "planning" and len(_encode(reply)) > 65536:
        return "oversized", ()
    try:
        _, calls = provider_tools.parse("openai", reply, _TOOLS[phase], supports_tools=True)
    except tool_protocol.ToolProtocolError:
        return "parser_rejected", ()
    if not calls:
        return "absent_call", ()
    if phase == "probe":
        passed = len(calls) == 1 and json.loads(calls[0].arguments_json) == {"value": "ok"}
        return ("passed" if passed else "wrong_probe_result"), ()
    if (any(c.call_id in seen for c in calls)
            or (len(calls) > 1 and any(c.name == "project.propose" for c in calls))):
        return "planner_rejected", ()
    seen.update(c.call_id for c in calls)
    return "accepted", [c.name for c in calls]


def _rounds(summary, report):
    for trial in summary.get("result", {}).get("trials", []):
        seen = set()
        for index, row in enumerate(trial["rounds"]):
            _require(row["round"] == index and type(row["injected"]) is bool)
            if row["injected"]:
                report["injected_rounds"] += 1
            else:
                yield row, seen, trial.get("preview_performed") and index == len(trial["rounds"]) - 1


def _run(path, report):
    summary = json.loads((path.parent / "summary.json").read_bytes())
    metrics = summary.get("metrics", summary)
    rounds = _rounds(summary, report)
    attempts = responses = 0
    with path.open("rb") as raw:
        for line in raw:
            request = json.loads(line)
            result = json.loads(raw.readline())
            attempts += 1
            _require(request["event"] == "request" and result["event"] in ("response", "error")
                     and request["call"] == result["call"] == attempts)
            phase, payload = request["phase"], request["payload"]
            _require(phase in _TOOLS
                     and _encode(payload["tools"], sorted_keys=True) == _encode(_WIRE[phase], sorted_keys=True)
                     and hashlib.sha256(_encode(payload)).hexdigest() == request["request_sha256"])
            seen, row, preview = set(), None, False
            if phase == "planning":
                aligned = next(rounds, None)
                _require(aligned is not None)
                row, seen, preview = aligned
                body = {k: v for k, v in payload.items() if k not in ("model", "stream", "max_tokens")}
                _require(hashlib.sha256(_encode(body, sorted_keys=True)).hexdigest() == row["request_sha256"])
            else:
                _require(payload["tool_choice"] == {"type": "function", "function": {
                    "name": _WIRE["probe"][0]["function"]["name"]}})
            _require(("response" in result) != ("error" in result))
            if result["event"] == "error":
                reason = result["error"]
                outcome = reason if reason in _TRANSPORT else "other_transport_error"
            else:
                responses += 1
                outcome, names = _replay(phase, result["response"], seen)
                if outcome == "accepted":
                    _require(row["tools"] == names)
                    errors = [e for e in row["errors"] if e in _ERRORS]
                    if names == ["project.propose"]:
                        status = errors[0] if errors else ("preview" if preview else "unconfirmed")
                        report["reported_proposals"][status] += 1
                    else:
                        report["reported_non_edit_errors"].update(errors)
            report[phase][outcome] += 1
    _require(next(rounds, None) is None and attempts > 0
             and attempts == metrics["attempts"] and responses == metrics["responses"])
    report["requests"] += attempts
    report["responses"] += responses


def audit(roots):
    """Accept a standalone run or a batch of immediate run directories."""
    paths = set()
    for root in map(Path, roots):
        runs = [root] if (root / "raw.jsonl").is_file() else [
            child for child in root.iterdir() if (child / "raw.jsonl").is_file()
            or (child / "summary.json").is_file()]
        _require(runs)
        paths.update((run / "raw.jsonl").resolve(strict=True) for run in runs)
    _require(paths)
    report = dict(runs=len(paths), requests=0, responses=0, injected_rounds=0,
                  probe=Counter(), planning=Counter(), reported_proposals=Counter(),
                  reported_non_edit_errors=Counter())
    for path in sorted(paths):
        _run(path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    try:
        report = audit(parser.parse_args(argv).roots)
    except (OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError):
        print("Missing, unsupported or inconsistent local coding receipts.", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
