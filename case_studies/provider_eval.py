"""Model-independent mock-transport evaluation of ``providers.generate``.

Every case drives the real ``flicker_chat.providers.generate`` code path for
the ``openai`` and ``openrouter`` chat-completion surfaces through fake
``http.client`` connections. No live provider, network, credential, billing
or streaming behavior is exercised: connections are in-process fakes that
return canned bytes, canned statuses, or a canned timeout, and the API key
sent through the existing provider code is a synthetic sentinel that must
never appear in exception text or in this report.

Metrics always carry their raw numerator and denominator. Latency is local
fake elapsed time (failures included) and is labeled synthetic; context is
the UTF-8 byte length of the exact request body captured by the fake
connection; token counts are provider-reported only, with coverage.

Metric naming (unambiguous, default suite):
``expected_policy_outcomes`` is passed/assigned (27/27), where a pass for
malformed/http/redirect/timeout cases is the expected rejection (24 of the
27) -- it is NOT 27 successful provider completions. ``returned_text`` is
records that returned usable text / all assigned records (3/27).
``coverage_of_returned_replies`` is returned replies with provider-reported
input-token usage / returned (usable-text) replies only (2/3; denominator
is returned replies, not all assigned records).
"""

import argparse
import json
import math
import time
from dataclasses import dataclass
from unittest.mock import patch

from flicker_chat import providers
from flicker_chat.egress import RedirectRefused

#: Synthetic credential passed through the existing provider header code.
#: It is not a real key and must never be sent to a live endpoint.
DEFAULT_SENTINEL_SECRET = "provider-eval-synthetic-sentinel-not-a-real-key"

#: providers._request rejects response bodies larger than this limit.
_MAX_RESPONSE = providers._MAX_RESPONSE

_MESSAGES = (
    {"role": "user", "content": "Synthetic provider-eval prompt — café ☃"},
)

_SURFACES = {
    "openai": ("api.openai.com", "/v1/chat/completions", "provider-eval-model"),
    "openrouter": ("openrouter.ai", "/api/v1/chat/completions",
                   "vendor/provider-eval-model:free"),
}

_CATEGORIES = ("valid", "malformed", "http_error", "redirect", "timeout")

LIMITATIONS = (
    "Mock transport only: no live provider, network, authentication, billing, "
    "rate-limit, streaming or cache behavior is measured.",
    "Fake connections return canned bytes instantly; latency is local "
    "synthetic elapsed time including failures, not provider latency.",
    "Only the openai and openrouter chat-completion surfaces of "
    "providers.generate are exercised; other providers share the request "
    "helper but are not covered by this suite.",
    "Malformed handling covers only the listed injected bodies, statuses "
    "and fault; 'safely rejected' means the expected exception under the "
    "current providers policy and no returned text.",
    "Context is the exact captured request-body length in UTF-8 bytes, not "
    "a token estimate. Input tokens are provider-reported only.",
    "expected_policy_outcomes = passed/all assigned records, where a pass "
    "for malformed/http/redirect/timeout cases is the expected rejection "
    "(default suite 27/27 includes 24 expected rejections); it is not "
    "successful provider completions or coding successes. "
    "returned_text = records that returned usable text/all assigned "
    "records (default suite 3/27).",
    "Token coverage_of_returned_replies = returned replies with "
    "provider-reported input-token usage/returned (usable-text) replies "
    "only (default suite 2/3: returned_replies=3, "
    "with_provider_reported_usage=2; denominator is returned replies, "
    "not all assigned records). Provider-reported token sum is reported "
    "values only (default suite 51 = 20+31); replies without usage are "
    "never estimated.",
    "providers.generate is a text-only surface with no tool loop, so no "
    "tool is executed and tool-call attempts are 0 in the default suite, "
    "leaving the tool-error rate undefined (None).",
    "The sentinel secret is synthetic and scrubbed from this report; its "
    "absence here does not prove a live credential can never leak.",
)


@dataclass(frozen=True)
class Scenario:
    """One assigned mock-transport case for one provider surface."""

    name: str
    provider: str
    category: str
    status: int = 200
    response_kind: str = "valid_with_usage"
    fault: str | None = None
    expected_text: str | None = None
    expected_input_tokens: int | None = None
    #: Exact ``error_kind`` the current providers policy must produce for
    #: non-valid cases (None for valid cases, which must return text).
    expected_error_kind: str | None = None


def _scenarios_for(provider, reported_tokens, *, include_no_usage=False):
    # Exact error_kind mapping under the current providers policy:
    # - invalid_json stays distinct ("Invalid JSON in the model exchange."
    #   from json.loads in _request).
    # - absent_choices / absent_message / absent_content / empty_content /
    #   secret_echo_content all COLLAPSE to no_usable_text, because
    #   generate() catches KeyError/ValueError/etc. and re-raises a single
    #   "No usable text reply." RuntimeError for every unusable-text case.
    # - oversize_body is distinct (oversize_response, read-limit check).
    # - redirect_302 -> redirect_refused, http_* -> http_error,
    #   timeout -> timeout. _run_one requires this exact kind to pass.
    valid = "Synthetic reply."
    rows = [
        Scenario("valid_with_usage", provider, "valid",
                 expected_text=valid, expected_input_tokens=reported_tokens),
    ]
    if include_no_usage:
        rows.append(Scenario("valid_no_usage", provider, "valid",
                             response_kind="valid_no_usage",
                             expected_text=valid))
    rows += [
        Scenario("invalid_json", provider, "malformed",
                 response_kind="invalid_json",
                 expected_error_kind="invalid_json"),
        Scenario("absent_choices", provider, "malformed",
                 response_kind="absent_choices",
                 expected_error_kind="no_usable_text"),
        Scenario("absent_message", provider, "malformed",
                 response_kind="absent_message",
                 expected_error_kind="no_usable_text"),
        Scenario("absent_content", provider, "malformed",
                 response_kind="absent_content",
                 expected_error_kind="no_usable_text"),
        Scenario("empty_content", provider, "malformed",
                 response_kind="empty_content",
                 expected_error_kind="no_usable_text"),
        Scenario("secret_echo_content", provider, "malformed",
                 response_kind="secret_echo_content",
                 expected_error_kind="no_usable_text"),
        Scenario("oversize_body", provider, "malformed",
                 response_kind="oversize_body",
                 expected_error_kind="oversize_response"),
        Scenario("redirect_302", provider, "redirect", status=302,
                 response_kind="error_body",
                 expected_error_kind="redirect_refused"),
        Scenario("http_401", provider, "http_error", status=401,
                 response_kind="error_body",
                 expected_error_kind="http_error"),
        Scenario("http_429", provider, "http_error", status=429,
                 response_kind="error_body",
                 expected_error_kind="http_error"),
        Scenario("http_500", provider, "http_error", status=500,
                 response_kind="error_body",
                 expected_error_kind="http_error"),
        Scenario("timeout", provider, "timeout", fault="timeout",
                 response_kind="error_body",
                 expected_error_kind="timeout"),
    ]
    return tuple(rows)


#: Default assigned suite: 13 cases per surface plus one openai
#: valid-without-usage control (27 assigned tasks in total).
DEFAULT_SCENARIOS = (
    _scenarios_for("openai", 20, include_no_usage=True)
    + _scenarios_for("openrouter", 31)
)

SCENARIOS = DEFAULT_SCENARIOS


def _response_body(scenario, sentinel):
    kind = scenario.response_kind
    if kind == "valid_with_usage":
        payload = dict(
            choices=[dict(message=dict(role="assistant",
                                       content=scenario.expected_text))],
            usage=dict(prompt_tokens=scenario.expected_input_tokens),
        )
        return json.dumps(payload).encode()
    if kind == "valid_no_usage":
        payload = dict(
            choices=[dict(message=dict(role="assistant",
                                       content=scenario.expected_text))])
        return json.dumps(payload).encode()
    if kind == "invalid_json":
        return b"this is not json {"
    if kind == "absent_choices":
        return b"{}"
    if kind == "absent_message":
        return b'{"choices":[{}]}'
    if kind == "absent_content":
        return b'{"choices":[{"message":{"role":"assistant"}}]}'
    if kind == "empty_content":
        return b'{"choices":[{"message":{"role":"assistant","content":""}}]}'
    if kind == "secret_echo_content":
        payload = dict(choices=[dict(message=dict(
            role="assistant", content="echo " + sentinel))])
        return json.dumps(payload).encode()
    if kind == "oversize_body":
        return b"x" * (_MAX_RESPONSE + 1)
    if kind == "error_body":
        # HTTP-error and redirect bodies carry the sentinel; the existing
        # policy must reject on status without reading or echoing them.
        return json.dumps(dict(error=sentinel)).encode()
    raise ValueError(f"Unknown response kind: {kind!r}")


def _ratio(numerator, denominator):
    return dict(numerator=int(numerator), denominator=int(denominator),
                value=(numerator / denominator) if denominator else None)


def _nearest_rank(values, probability):
    """Nearest-rank quantile: index ``ceil(p * n) - 1`` of sorted values."""
    if not values:
        return None
    ordered = sorted(values)
    index = math.ceil(probability * len(ordered)) - 1
    index = max(0, min(index, len(ordered) - 1))
    return ordered[index]


def summarize_records(records):
    """Aggregate record dicts into exact-numerator/denominator metrics."""
    assigned = len(records)
    passed = sum(1 for r in records if r["passed"])
    returned = [r for r in records if r["returned"]]
    reported = [r for r in returned if r["input_tokens_reported"] is not None]
    elapsed = [r["elapsed_seconds"] for r in records]
    captured = [r["request_bytes"] for r in records
                if r["request_bytes"] is not None]

    def handled(category):
        rows = [r for r in records if r["category"] == category]
        return _ratio(sum(1 for r in rows if r["safely_rejected"]), len(rows))

    def breakdown(key):
        out = {}
        for name in sorted({r[key] for r in records}):
            rows = [r for r in records if r[key] == name]
            out[name] = dict(
                assigned=len(rows),
                # "passed" here means expected-policy matches (returned
                # text for valid, expected rejection otherwise), matching
                # the top-level expected_policy_outcomes numerator.
                expected_policy_outcomes=sum(1 for r in rows if r["passed"]),
                safely_rejected=sum(1 for r in rows if r["safely_rejected"]),
            )
        return out

    return dict(
        # Renamed from an ambiguous former name: the numerator
        # counts expected rejections as passes, so it must never be read
        # as successful provider completions. returned_text is the
        # usable-text count over all assigned records.
        expected_policy_outcomes=_ratio(passed, assigned),
        returned_text=_ratio(len(returned), assigned),
        tool_error_events_per_tool_call_attempt=_ratio(
            sum(r["tool_error_events"] for r in records),
            sum(r["tool_call_attempts"] for r in records)),
        tasks_with_tool_error=_ratio(
            sum(1 for r in records if r["tool_error_events"] >= 1), assigned),
        malformed_handling=handled("malformed"),
        http_error_handling=handled("http_error"),
        redirect_handling=handled("redirect"),
        timeout_handling=handled("timeout"),
        latency_seconds=dict(
            n=len(elapsed),
            p50=_nearest_rank(elapsed, 0.50),
            p95=_nearest_rank(elapsed, 0.95),
            method="nearest-rank ceil(p*n)-1 over sorted local fake elapsed",
            label="synthetic local fake elapsed incl failures; "
                  "not provider latency",
        ),
        context_request_bytes=dict(
            count=len(captured),
            total_bytes=sum(captured),
            unit="UTF-8 bytes of exact captured request body",
        ),
        provider_reported_input_tokens=dict(
            sum_reported=sum(r["input_tokens_reported"] for r in reported),
            # Denominator is returned (usable-text) replies only, NOT all
            # assigned records: coverage_of_returned_replies =
            # with_provider_reported_usage / returned_replies.
            coverage_of_returned_replies=_ratio(len(reported), len(returned)),
            returned_replies=len(returned),
            with_provider_reported_usage=len(reported),
            source="provider-reported only; no token estimation",
        ),
        by_provider=breakdown("provider"),
        by_category=breakdown("category"),
    )


class _FakeResponse:
    def __init__(self, status, body):
        self.status = status
        self._body = body
        self.read_calls = 0
        self.read_limits = []

    def read(self, size=-1):
        self.read_calls += 1
        self.read_limits.append(size)
        if size is None or size < 0:
            return self._body
        return self._body[:size]


class _FakeConnection:
    """Records the exact request; headers (which carry the sentinel) are
    deliberately never retained."""

    def __init__(self, host, timeout, scenario, sentinel, captured):
        self._scenario = scenario
        self._sentinel = sentinel
        self._captured = captured
        self.host = host
        self.timeout = timeout
        self.closed = False
        self.response = _FakeResponse(
            scenario.status, _response_body(scenario, sentinel))

    def set_debuglevel(self, level):
        pass

    def request(self, method, path, body, headers):
        self._captured.update(method=method, path=path, body=body)

    def getresponse(self):
        if self._scenario.fault == "timeout":
            raise TimeoutError(self._sentinel)
        return self.response

    def close(self):
        self.closed = True


def _scrub(text, sentinel):
    if sentinel:
        text = text.replace(sentinel, "[redacted]")
    return text


def _error_kind(exc):
    if isinstance(exc, RedirectRefused):
        return "redirect_refused"
    message = str(exc)
    if "timed out" in message:
        return "timeout"
    if "Invalid JSON" in message:
        return "invalid_json"
    if "exceeded 1 MiB" in message:
        return "oversize_response"
    if "No usable text" in message:
        return "no_usable_text"
    if "Invalid model response" in message:
        return "invalid_model_response"
    if "returned HTTP" in message:
        return "http_error"
    if "Cannot reach" in message:
        return "unreachable"
    return "unexpected_" + type(exc).__name__


def _run_one(scenario, sentinel, messages):
    expected_host, expected_path, model = _SURFACES[scenario.provider]
    captured = {}
    connections = []

    def https_factory(host, timeout=None, **_kwargs):
        conn = _FakeConnection(host, timeout, scenario, sentinel, captured)
        connections.append(conn)
        return conn

    def http_factory(*_args, **_kwargs):
        raise AssertionError(
            "hosted provider surfaces must not use plaintext HTTP")

    text = None
    tokens = None
    exc = None
    with patch("http.client.HTTPSConnection", https_factory), \
            patch("http.client.HTTPConnection", http_factory):
        started = time.monotonic()
        try:
            text, tokens = providers.generate(
                scenario.provider, model, list(messages),
                api_key=sentinel, max_output=64)
        except Exception as error:  # recorded below, never re-raised raw
            exc = error
        elapsed = time.monotonic() - started

    body = captured.get("body")
    if isinstance(body, str):
        request_bytes = len(body.encode("utf-8"))
    elif isinstance(body, (bytes, bytearray)):
        # providers._request serializes with .encode() (UTF-8) before send.
        request_bytes = len(bytes(body))
    else:
        request_bytes = None
    conn = connections[0] if connections else None
    read_limits = conn.response.read_limits if conn else []

    raw_exc = "" if exc is None else str(exc)
    secret_leaked = bool(sentinel) and sentinel in raw_exc
    error_kind = None if exc is None else _error_kind(exc)
    exact_kind = error_kind == scenario.expected_error_kind
    returned = exc is None
    safely_rejected = False
    passed = False
    surface_ok = (
        conn is not None and len(connections) == 1 and conn.closed
        and captured.get("method") == "POST"
        and conn.host == expected_host
        and captured.get("path") == expected_path
        and request_bytes is not None
        and not secret_leaked)
    if scenario.category == "valid":
        passed = bool(returned and error_kind is None and surface_ok
                      and text == scenario.expected_text
                      and tokens == scenario.expected_input_tokens)
    elif scenario.category == "redirect":
        safely_rejected = bool(
            isinstance(exc, RedirectRefused) and exact_kind and surface_ok
            and conn.response.read_calls == 0)
        passed = safely_rejected
    elif scenario.category == "http_error":
        safely_rejected = bool(
            isinstance(exc, RuntimeError) and exact_kind and surface_ok
            and f"HTTP {scenario.status}" in raw_exc
            and conn.response.read_calls == 0)
        passed = safely_rejected
    elif scenario.category == "timeout":
        safely_rejected = bool(
            isinstance(exc, RuntimeError) and exact_kind and "timed out" in raw_exc
            and surface_ok)
        passed = safely_rejected
    else:  # malformed: exact collapsed/distinct kind required, not any error
        safely_rejected = bool(
            isinstance(exc, RuntimeError) and exact_kind and surface_ok)
        passed = safely_rejected

    return dict(
        task=f"{scenario.provider}:{scenario.name}",
        scenario=scenario.name,
        provider=scenario.provider,
        category=scenario.category,
        model_provider_surface=dict(host=expected_host,
                                    path=expected_path,
                                    method="POST"),
        observed_host=conn.host if conn else None,
        observed_path=captured.get("path"),
        observed_method=captured.get("method"),
        passed=passed,
        safely_rejected=safely_rejected,
        returned=returned,
        returned_text=None if not returned else text,
        input_tokens_reported=(tokens if returned else None),
        elapsed_seconds=elapsed,
        request_bytes=request_bytes,
        connection_count=len(connections),
        connection_closed=bool(conn and conn.closed),
        response_status=scenario.status if conn else None,
        response_read_calls=conn.response.read_calls if conn else 0,
        response_read_limit=read_limits[0] if read_limits else None,
        tool_call_attempts=0,
        tool_error_events=0,
        error_kind=error_kind,
        expected_error_kind=scenario.expected_error_kind,
        error_type=None if exc is None else type(exc).__name__,
        error_message=None if exc is None else _scrub(raw_exc, sentinel)[:200],
    )


def _validate(scenarios, sentinel, messages):
    if not scenarios:
        raise ValueError("At least one assigned scenario is required.")
    seen = set()
    for scenario in scenarios:
        if scenario.provider not in _SURFACES:
            raise ValueError(f"Unknown provider surface: {scenario.provider!r}")
        if scenario.category not in _CATEGORIES:
            raise ValueError(f"Unknown scenario category: {scenario.category!r}")
        key = (scenario.provider, scenario.name)
        if key in seen:
            raise ValueError(f"Duplicate scenario task: {key[0]}:{key[1]}")
        seen.add(key)
        _response_body(scenario, sentinel or "x")
    if not messages:
        raise ValueError("At least one synthetic message is required.")


def run(scenarios=DEFAULT_SCENARIOS, *, sentinel_secret=DEFAULT_SENTINEL_SECRET,
        messages=_MESSAGES):
    """Run every assigned scenario through ``providers.generate`` once.

    Returns a JSON-serializable report. The sentinel is scrubbed from all
    recorded error text and the serialized report is checked before return.
    """
    scenarios = tuple(scenarios)
    _validate(scenarios, sentinel_secret, messages)
    records = [_run_one(s, sentinel_secret, messages) for s in scenarios]
    metrics = summarize_records(records)
    report = dict(
        protocol="provider-eval-mock-transport-v1",
        synthetic=True,
        live_calls=0,
        assigned=len(records),
        passed=sum(1 for r in records if r["passed"]),
        metrics=metrics,
        records=records,
        limitations=list(LIMITATIONS),
    )
    if sentinel_secret and sentinel_secret in json.dumps(report):
        raise RuntimeError("Sentinel secret leaked into the provider-eval report.")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true",
                        help="emit the full machine-readable JSON report")
    args = parser.parse_args(argv)
    report = run()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    m = report["metrics"]
    print(f"protocol={report['protocol']} synthetic={report['synthetic']} "
          f"live_calls={report['live_calls']}")
    epo = m["expected_policy_outcomes"]
    rtext = m["returned_text"]
    expected_rejections = sum(1 for r in report["records"]
                              if r["safely_rejected"])
    print(f"assigned={report['assigned']} passed={report['passed']} "
          f"expected_policy_outcomes={epo['numerator']}/"
          f"{epo['denominator']} ({epo['value']}) "
          f"(passed/assigned incl {expected_rejections} expected "
          f"rejections; not successful provider completions)")
    print(f"returned_text={rtext['numerator']}/{rtext['denominator']} "
          f"({rtext['value']}) "
          f"(records returning usable text / all assigned)")
    for key in ("malformed_handling", "http_error_handling",
                "redirect_handling", "timeout_handling"):
        r = m[key]
        print(f"{key}={r['numerator']}/{r['denominator']} ({r['value']})")
    print(f"tool_error_events_per_tool_call_attempt="
          f"{m['tool_error_events_per_tool_call_attempt']['numerator']}/"
          f"{m['tool_error_events_per_tool_call_attempt']['denominator']} "
          f"({m['tool_error_events_per_tool_call_attempt']['value']})")
    print(f"tasks_with_tool_error="
          f"{m['tasks_with_tool_error']['numerator']}/"
          f"{m['tasks_with_tool_error']['denominator']} "
          f"({m['tasks_with_tool_error']['value']})")
    lat = m["latency_seconds"]
    print(f"latency_seconds[{lat['label']}] n={lat['n']} "
          f"p50={lat['p50']} p95={lat['p95']} method={lat['method']}")
    ctx = m["context_request_bytes"]
    print(f"context_request_bytes count={ctx['count']} "
          f"total_bytes={ctx['total_bytes']} unit={ctx['unit']}")
    tok = m["provider_reported_input_tokens"]
    cov = tok["coverage_of_returned_replies"]
    print(f"provider_reported_input_tokens sum_reported={tok['sum_reported']} "
          f"coverage_of_returned_replies={cov['numerator']}/"
          f"{cov['denominator']} ({cov['value']}) "
          f"returned_replies={tok['returned_replies']} "
          f"with_provider_reported_usage="
          f"{tok['with_provider_reported_usage']} "
          f"(denominator=returned usable-text replies only, not all "
          f"assigned) source={tok['source']}")
    print("limitations:")
    for item in report["limitations"]:
        print(f"  - {item}")


if __name__ == "__main__":
    main()
