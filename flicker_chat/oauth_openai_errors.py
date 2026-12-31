"""Categorize ChatGPT plan failures without retaining provider text or headers."""

import http.client
import json
import logging


# Only the opt-in diagnostic installs a handler. Never forward to the root log.
diagnostics = logging.getLogger(__name__)
diagnostics.propagate = False
EVENTS = frozenset({"response.failed", "response.incomplete", "error"})
_CODES = {
    "subscription_sharing_usage_limit_exceeded", "subscription_sharing_usage_unavailable",
    "subscription_sharing_user_not_eligible", "subscription_sharing_unsupported_capability",
    "subscription_sharing_route_not_supported", "subscription_sharing_invalid_user",
    "subscription_sharing_user_unavailable", "chatpass_v2_scope_not_authorized",
    "chatpass_v2_invalid_authorization_context", "server_error", "rate_limit_exceeded",
    "invalid_request_error", "model_not_found", "max_output_tokens", "content_filter",
    "context_length_exceeded", "invalid_api_key", "unsupported_parameter", "unsupported_value",
}
_PARAMS = {
    "model", "input", "instructions", "stream", "store", "tools", "tool_choice", "reasoning",
    "reasoning.effort", "service_tier", "background", "conversation", "max_output_tokens",
    "max_tool_calls", "metadata", "moderation", "multi_agent", "prompt", "prompt_cache_retention",
    "safety_identifier", "temperature", "top_logprobs", "top_p", "truncation", "user",
    "previous_response_id", "input[0].role",
}
_REASONS = {"max_output_tokens", "content_filter"}
_UNKNOWN = "other_or_missing"
_HTTP_LIMIT = 65_536


def _object(value):
    return value if isinstance(value, dict) else {}


def _allowed(value, choices):
    return value if isinstance(value, str) and value in choices else _UNKNOWN


def _hint(status, code):
    if code in ("subscription_sharing_usage_limit_exceeded", "rate_limit_exceeded") or status == 429:
        return "Pause requests and check ChatGPT usage limits."
    if code in ("subscription_sharing_usage_unavailable", "subscription_sharing_user_unavailable",
                "server_error") or status == 503:
        return "Keep the current sign-in and try again later."
    if code == "subscription_sharing_user_not_eligible":
        return "ChatGPT plan use is unavailable for this account or workspace."
    if code == "subscription_sharing_route_not_supported":
        return "Check the OpenAI request method and endpoint."
    if code in ("subscription_sharing_unsupported_capability", "unsupported_parameter", "unsupported_value"):
        return "Remove the unsupported request option before retrying."
    if code == "model_not_found":
        return "Check the selected model against the account model list."
    if status in (401, 403) or code in ("chatpass_v2_scope_not_authorized",
                                       "chatpass_v2_invalid_authorization_context",
                                       "subscription_sharing_invalid_user"):
        return "Check the selected ChatGPT account and granted permissions."
    return "Check the model and request settings."


class PlanError(RuntimeError):
    """Only fixed categories and an HTTP status can reach the UI or diagnostic."""


def _failure(status, kind, payload):
    response = _object(payload.get("response"))
    error = _object(response.get("error")) or _object(payload.get("error"))
    code = _allowed(error.get("code") or payload.get("code"), _CODES)
    record = dict(status=status, event=kind, code=code)
    param = error.get("param") or payload.get("param")
    if param is not None:
        record["param"] = _allowed(param, _PARAMS)
    if kind == "response.incomplete":
        details = _object(response.get("incomplete_details")) or _object(payload.get("incomplete_details"))
        record["reason"] = _allowed(details.get("reason"), _REASONS)
    diagnostics.info(json.dumps(record))
    fields = " ".join(f"{key}={value}" for key, value in record.items() if key != "status")
    return PlanError(f"OpenAI HTTP {status} ({fields}). {_hint(status, code)}")


def stream_error(event):
    kind = _allowed(event.get("type"), EVENTS)
    return _failure(200, kind, event)


def http_error(response):
    """Read only bounded error JSON after the caller has rejected redirects."""
    payload = {}
    try:
        raw = response.read(_HTTP_LIMIT + 1)
        if len(raw) <= _HTTP_LIMIT:
            payload = _object(json.loads(raw))
    except (OSError, http.client.HTTPException, TypeError, ValueError, RecursionError):
        pass
    return _failure(response.status, "http_error", payload)
