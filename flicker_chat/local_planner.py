"""Owner-gated, loopback-only native planning. No tool effects are executed.

A fresh native-call probe is required for each plan. The input limit is a bound
on serialized UTF-8 request bytes, not a model tokenizer or context guarantee.
"""

from dataclasses import dataclass, replace
import hashlib
import json
import time

from . import chat_trace, egress, owner as owner_module, provider_tools, providers, tool_loop, tool_protocol
from .projects import ProjectSnapshot


@dataclass(frozen=True)
class Binding:
    model: str
    port: int
    source_digest: str
    revision: str

    def __post_init__(self):
        providers.validate_model("local", self.model)
        providers.validate_port(self.port)
        if (not isinstance(self.source_digest, str) or len(self.source_digest) != 64
                or any(c not in "0123456789abcdef" for c in self.source_digest)
                or not isinstance(self.revision, str) or not 1 <= len(self.revision) <= 256):
            raise ValueError("Invalid local planning binding.")


def _bytes(body):
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _usage(response):
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return {"input_tokens": None, "output_tokens": None, "cached_tokens": None}
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    def count(value):
        return value if type(value) is int and 0 <= value < 2**63 else None
    return dict(input_tokens=count(usage.get("prompt_tokens")),
                output_tokens=count(usage.get("completion_tokens")), cached_tokens=count(cached))


def plan(snapshot, goal, *, model, port, input_limit, max_output, check_live, owner, receipt_db=None):
    """Plan using one observed local model and the host's audited owner.

    check_live() returns the current Binding, including the source digest.
    The owner must be constructed by the trusted host with a verified audit
    association. Every discovery, probe and planning request is independently
    admitted by that owner. No key, hosted provider or fallback is accepted.
    """
    if type(owner) is not owner_module.Owner or not callable(check_live):
        raise ValueError("An audited owner and live binding are required.")
    if type(snapshot) is not ProjectSnapshot:
        raise ValueError("A project snapshot is required.")
    if not isinstance(goal, str) or not goal.strip() or len(goal.encode()) > 4096:
        raise ValueError("Invalid planning goal.")
    if (type(input_limit) is not int or not 1024 <= input_limit <= 65536
            or type(max_output) is not int or not 1 <= max_output <= 4096):
        raise ValueError("Invalid planning limits.")
    providers.validate_model("local", model)
    providers.validate_port(port)
    binding = check_live()
    if (type(binding) is not Binding or binding.model != model or binding.port != port
            or binding.source_digest != snapshot.digest):
        raise ValueError("Local planning binding does not match the snapshot.")

    deadline = time.monotonic() + 600

    def check():
        if time.monotonic() >= deadline:
            raise egress.EgressDenied("dispatch_changed", "Local planning deadline expired.")
        if check_live() != binding or snapshot.digest != binding.source_digest:
            raise egress.EgressDenied("dispatch_changed", "Local planning binding changed.")

    def revision():
        check()
        return hashlib.sha256(_bytes([binding.model, binding.port, binding.source_digest,
                                      binding.revision])).hexdigest()

    transport_records = []
    persist = receipt_db is not None and chat_trace.available(receipt_db)
    if persist and receipt_db.in_transaction:
        raise ValueError("Planning receipts require an idle archive connection.")

    def send(body):
        check()
        payload = dict(body, model=model, max_tokens=max_output, stream=False)
        size = len(_bytes(payload))
        if size > input_limit:
            raise ValueError("Serialized planning input exceeds the byte limit.")
        phase = "probe" if "tool_choice" in payload else "round"
        metadata = dict(assembly_sha256=hashlib.sha256(tool_loop._bytes(body)).hexdigest(),
                        input_size=size, input_unit="bytes", input_limit=input_limit,
                        output_reserve=max_output)
        ident = None
        if persist:
            with receipt_db:
                ident = chat_trace.start(receipt_db, None, "local", model, time.time_ns() // 1000000)
        status = "failed_before_dispatch"
        try:
            with providers.chat_observer(metadata.update):
                response = providers._request("local", port, "", "/v1/chat/completions", payload)
            status = "response_rejected"
            check()
            if len(_bytes(response)) > 65536 or ("model" in response and response["model"] != model):
                raise ValueError("Unexpected local model response.")
            usage = _usage(response)
            metadata.update(input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                            cached_input_tokens=usage["cached_tokens"])
            if usage["output_tokens"] is not None and usage["output_tokens"] > max_output:
                raise ValueError("Local model exceeded the requested output allowance.")
            # This describes transport only. Tool validation and approval are separate.
            status = "response_received"
            transport_records.append(dict(receipt_id=ident, wire_sha256=metadata.get("request_sha256")))
            return response
        finally:
            if persist:
                if status == "failed_before_dispatch" and metadata.get("dispatched"):
                    status = "dispatch_uncertain"
                with receipt_db:
                    chat_trace.finish(receipt_db, ident, "planner_" + phase + "_" + status, metadata)

    # Probe only a synthetic declaration, with no project contents or effects.
    probe = tool_protocol.ToolDefinition("probe.check", "Return the value ok.",
        '{"type":"object","properties":{"value":{"type":"string"}},"required":["value"],"additionalProperties":false}')
    native_tools, _ = provider_tools.encode("openai", (probe,), supports_tools=True)
    with (providers.use_transport_policy(owner.transport),
          providers.use_dispatch(owner.for_call("/api/local-plan", None, revision)),
          providers.source_guard(check)):
        check()
        if model not in providers.local_models(port):
            raise ValueError("The selected local model was not observed at this endpoint.")
        check()
        response = send(dict(messages=[dict(role="user", content="Call the probe tool with value ok.")],
                             tools=native_tools, tool_choice=dict(type="function", function=dict(
                                 name=native_tools[0]["function"]["name"]))))
        _, calls = provider_tools.parse("openai", response, (probe,), supports_tools=True)
        if (len(calls) != 1 or calls[0].name != "probe.check"
                or json.loads(calls[0].arguments_json) != {"value": "ok"}):
            raise ValueError("The local model did not demonstrate native tool support.")
        probe_usage = _usage(response)
        rounds = []

        def respond(body):
            response = send(body)
            rounds.append(_usage(response))
            return response

        # Leave room for model, output and stream fields in the actual request.
        overhead = len(_bytes(dict(model=model, max_tokens=max_output, stream=False))) + 1
        result = tool_loop.plan(snapshot, goal, respond, input_limit=input_limit - overhead,
                                check_live=check, timeout_seconds=600)
        check()
    records = tuple(dict(row, usage=rounds[i], **transport_records[i+1]) for i, row in enumerate(result.rounds))
    if records:
        records[0]["probe_usage"] = probe_usage
        records[0]["probe_transport"] = transport_records[0]
        records[0]["discovery_requests"] = 1
    return replace(result, rounds=records)
