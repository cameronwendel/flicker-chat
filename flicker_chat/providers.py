"""Stateless, non-streaming text generation over fixed provider endpoints."""

import hashlib
import http.client
import json
import math
import re
from contextlib import closing, contextmanager
from contextvars import ContextVar

from . import egress, quota_metadata
from .model_profile import ResolvedControls

_HOSTS = {
    "openai": "api.openai.com",
    "anthropic": "api.anthropic.com",
    "google": "generativelanguage.googleapis.com",
    "openrouter": "openrouter.ai",
    "xai": "api.grok.com",
    "groq": "api.groq.com",
    "together": "api.together.ai",
    "mistral": "api.mistral.ai",
    "deepseek": "api.deepseek.com",
}
_VERTEX_HOST = "aiplatform.googleapis.com"
_MAX_RESPONSE = 1_048_576
_ACTIVE_TRANSPORT = ContextVar("model_transport_policy", default=None)
_GUARD = ContextVar("source_guard", default=None)
_DISPATCH = ContextVar("model_dispatch", default=None)
_VECTOR = ContextVar("vector_thread", default=None)
_CHAT_OBSERVER = ContextVar("chat_observer", default=None)
_EMBEDDING_OBSERVER = ContextVar("embedding_observer", default=None)


@contextmanager
def chat_observer(callback):
    token = _CHAT_OBSERVER.set(callback)
    try:
        yield
    finally:
        _CHAT_OBSERVER.reset(token)


def chat_metadata(**fields):
    observer = _CHAT_OBSERVER.get()
    if observer is not None:
        observer(fields)


@contextmanager
def embedding_observer(callback):
    """Observe exact embedding wire-body hashes at the dispatch boundary."""
    token = _EMBEDDING_OBSERVER.set(callback)
    try:
        yield
    finally:
        _EMBEDDING_OBSERVER.reset(token)


@contextmanager
def source_guard(callback):
    """Bind a last-moment source check to this call, including any approval wait."""
    prior = _GUARD.get()
    def check():
        if prior:
            prior()
        callback()
    token = _GUARD.set(check)
    try:
        yield
    finally:
        _GUARD.reset(token)


@contextmanager
def vector_scope(thread_id):
    token = _VECTOR.set(thread_id)
    try:
        yield
    finally:
        _VECTOR.reset(token)


@contextmanager
def use_dispatch(dispatch):
    if _DISPATCH.get() is not None:
        raise RuntimeError("Cannot replace an active dispatch policy.")
    token = _DISPATCH.set(dispatch)
    try:
        yield
    finally:
        _DISPATCH.reset(token)


def send_request(conn, target, purpose, method, path, body, headers, *, api_key=""):
    """One boundary for actual model HTTP writes, including embedding batches."""
    def send():
        guard = _GUARD.get()
        if guard:
            guard()
        if purpose == "chat" and body is not None:
            chat_metadata(dispatched=True, request_sha256=hashlib.sha256(body).hexdigest())
        if purpose == "embeddings" and body is not None:
            observer = _EMBEDDING_OBSERVER.get()
            if observer is not None:
                observer({"dispatched": True, "request_sha256": hashlib.sha256(body).hexdigest()})
        conn.request(method, path, body, headers)
    dispatch = _DISPATCH.get()
    if dispatch is None:
        return send()
    return dispatch(target, purpose, method, path, body or b"", api_key, _VECTOR.get(), send)


def transport_policy(*, offline_only=False):
    """Create the trusted endpoint policy for the server's existing model routes."""
    return egress.EgressPolicy(offline_only=offline_only, allowed_https=(*_HOSTS.values(), _VERTEX_HOST))


_DEFAULT_TRANSPORT = transport_policy()


@contextmanager
def use_transport_policy(policy):
    """Enter the server policy for one request or its dedicated worker thread."""
    if type(policy) is not egress.EgressPolicy:
        raise TypeError("The model transport requires a trusted endpoint policy.")
    active = _ACTIVE_TRANSPORT.get()
    if active is not None and active is not policy:
        raise egress.EgressDenied("transport_context_conflict", "The active model transport policy cannot be replaced.")
    token = _ACTIVE_TRANSPORT.set(policy)
    try:
        yield
    finally:
        _ACTIVE_TRANSPORT.reset(token)


def _check_endpoint(target, purpose):
    return (_ACTIVE_TRANSPORT.get() or _DEFAULT_TRANSPORT).check_endpoint(target, purpose)


def _model_target(provider, port, auth_method="api_key"):
    if provider == "google" and auth_method == "oauth":
        return _VERTEX_HOST
    return f"loopback:{port}" if provider == "local" else _HOSTS[provider]


def check_chat_transport(provider, port, auth_method="api_key"):
    """Refuse a blocked chat destination before assembling a turn."""
    validate_port(port)
    _check_endpoint(_model_target(provider, port, auth_method), "chat")


def check_openai_catalog_transport(target, method, path):
    """Check the fixed OAuth route before even refreshing a credential."""
    policy = _ACTIVE_TRANSPORT.get() or _DEFAULT_TRANSPORT
    destination = policy.check_openai_catalog(target, method, path)
    if _DISPATCH.get() is not None:
        raise egress.EgressDenied("scope_denied", "ChatGPT model lookup is unavailable in agent mode.")
    return destination


def model_connection(target, purpose, *, timeout):
    """Create one direct connection for the existing fixed model routes."""
    destination = _check_endpoint(target, purpose)
    if destination.loopback:
        connection = http.client.HTTPConnection(destination.host, destination.port, timeout=timeout)
    else:
        connection = http.client.HTTPSConnection(destination.host, timeout=timeout)
    connection.set_debuglevel(0)
    return connection


def validate_port(port: int) -> None:
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Use a local model port between 1 and 65535.")


def validate_model(provider: str, model: str) -> None:
    if not isinstance(provider, str) or (provider != "local" and provider not in _HOSTS):
        raise ValueError("Unknown model provider.")
    if (not isinstance(model, str) or not 1 <= len(model) <= 256
            or not re.fullmatch(r"[\w@.+:-]+(?:/[\w@.+:-]+)*", model)
            or any(part in {".", ".."} for part in model.split("/"))):
        raise ValueError("Enter a model ID of up to 256 characters without spaces or a URL.")
    # Only Gemini places the model ID in the request path.
    if provider == "google" and not re.fullmatch(r"(?:models/)?[A-Za-z0-9][A-Za-z0-9_.-]*", model):
        raise ValueError("Enter a Gemini model ID, optionally prefixed with models/.")


def validate_key(provider: str, api_key: str, model: str = "") -> None:
    if not isinstance(api_key, str) or not re.fullmatch(r"[!-~]{0,4096}", api_key):
        raise ValueError("Check the API key for spaces or invalid characters.")
    if provider != "local" and not api_key:
        raise ValueError("Set an API key for the selected provider.")
    if api_key and api_key in model:
        raise ValueError("The model ID must be separate from the API key.")


def _validate_auth_method(provider, auth_method):
    if auth_method != "api_key" and not (provider in ("anthropic", "google") and auth_method == "oauth"):
        raise ValueError("Unsupported authentication method for this provider.")


def _headers(provider, api_key, *, auth_method="api_key"):
    _validate_auth_method(provider, auth_method)
    headers = {"Content-Type": "application/json"}
    if provider == "google":
        if auth_method == "oauth":
            headers["Authorization"] = "Bearer " + api_key
        else:
            headers["x-goog-api-key"] = api_key
    elif provider == "anthropic":
        if auth_method == "oauth":
            headers["Authorization"] = "Bearer " + api_key
            headers["anthropic-version"] = "2026-10-21"
        else:
            headers["x-api-key"] = api_key
            headers["anthropic-version"] = "2023-06-01"
    elif api_key:
        headers["Authorization"] = "Bearer " + api_key
    return headers


def _request(provider, port, api_key, path, payload=None, *, auth_method="api_key"):
    """One direct connection. Never follow redirects or expose remote error bodies."""
    validate_port(port)
    headers = _headers(provider, api_key, auth_method=auth_method)
    target = _model_target(provider, port, auth_method)
    try:
        body = None if payload is None else json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")).encode()
        purpose = "discovery" if body is None else "chat"
        with closing(model_connection(target, purpose, timeout=5 if body is None else 90)) as conn:
            send_request(conn, target, purpose,
                         "GET" if body is None else "POST", path, body, headers, api_key=api_key)
            response = conn.getresponse()
            status = response.status
            egress.reject_redirect(status)
            if purpose == "chat" and auth_method == "api_key" and provider != "local":
                chat_metadata(**quota_metadata.response_metadata(provider, response))
            if status != 200:
                hint = {
                    400: "Check the model ID, prompt size and output limit.",
                    401: "Sign in again." if auth_method == "oauth" else "Check the API key.",
                    403: ("Check the connected account’s model access." if auth_method == "oauth"
                          else "Check the API key and access to this model."),
                    404: "Check the model ID and endpoint support.",
                    429: "Check your quota or try again later.",
                }.get(status, "Check the provider and model settings.")
                raise RuntimeError(f"Model server returned HTTP {status}. {hint}")
            raw = response.read(_MAX_RESPONSE + 1)
            if len(raw) > _MAX_RESPONSE:
                raise RuntimeError("The model server response exceeded 1 MiB.")
            data = json.loads(raw)
    except TimeoutError:
        raise RuntimeError("The model server timed out. Check availability and try again.") from None
    except (OSError, http.client.HTTPException):
        hint = "Check the local server and port." if provider == "local" else "Check connectivity."
        raise RuntimeError("Cannot reach the model server. " + hint) from None
    except (ValueError, RecursionError):
        raise RuntimeError("Invalid JSON in the model exchange.") from None
    if not isinstance(data, dict) or data.get("error"):
        raise RuntimeError("Invalid model response. Check the provider and model ID.")
    return data


def local_models(port: int, api_key: str = "") -> list[str]:
    """List usable loopback model IDs in server order, without duplicates."""
    validate_key("local", api_key)
    data = _request("local", port, api_key, "/v1/models").get("data")
    if not isinstance(data, list):
        raise RuntimeError("Expected a model list from the local /v1/models endpoint.")
    models = {}
    for item in data:
        model = item.get("id") if isinstance(item, dict) else None
        try:
            validate_model("local", model)
        except ValueError:
            continue
        if not api_key or api_key not in model:
            models[model] = None
    return list(models)


def _validated_fragment(profile, resolved_controls):
    """Re-validate resolved controls against the current profile at send time.

    Returns the provider payload fragment, or None for the legacy
    no-controls request. Validation runs on every send against the exact
    profile object passed in -- nothing is cached across sends, so a profile
    changed since resolve() fails here instead of reusing a stale check.
    ``validate_against`` raises TypeError for a non-ModelProfile (including
    None) and ValueError naming the field for invalid controls; those
    propagate unwrapped so control errors stay distinct from egress denials.
    """
    if profile is None and resolved_controls is None:
        return None
    if resolved_controls is None:
        raise TypeError(
            "generate requires resolved_controls together with profile; "
            "pass both or neither.")
    if not isinstance(resolved_controls, ResolvedControls):
        raise TypeError(
            "generate requires ResolvedControls from model_profile.resolve().")
    resolved_controls.validate_against(profile)
    return resolved_controls.payload_fragment()


# Google spells top_p/top_k camelCase inside generationConfig; the other
# chat surfaces take the control names verbatim. reasoning_effort has no
# mapping on the anthropic/google surfaces, so it fails closed at request
# construction rather than being silently dropped or sent unsuited.
_GOOGLE_CONTROL_KEYS = {"temperature": "temperature", "top_p": "topP", "top_k": "topK"}


def _merge_controls(body, fragment, provider):
    if not fragment:
        return
    for name, value in fragment.items():
        if provider == "anthropic" and name == "reasoning_effort":
            raise ValueError(
                "reasoning_effort: the anthropic adapter has no reasoning_effort "
                "mapping; omit the control for this provider.")
        if provider in ("xai", "groq", "deepseek") and name == "top_k":
            raise ValueError(f"top_k: the {provider} adapter has no mapping; omit the control for this provider.")
        if provider in ("xai", "openrouter") and name == "reasoning_effort":
            body["reasoning"] = {"effort": value}
            continue
        body[name] = value


def _merge_google_controls(config, fragment):
    if not fragment:
        return
    for name, value in fragment.items():
        key = _GOOGLE_CONTROL_KEYS.get(name)
        if key is None:
            raise ValueError(
                f"{name}: the google adapter has no generationConfig mapping "
                f"for this control; omit it for this provider.")
        config[key] = value


def _payload(provider, model, messages, max_output, fragment=None):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a list of text messages.")
    for index, message in enumerate(messages):
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or not isinstance(message["content"], str)
                or message["role"] not in ("user", "assistant", "system")
                or (index and message["role"] == "system")):
            raise ValueError("Expected text messages with an optional initial system instruction.")
    if messages[-1]["role"] != "user":
        raise ValueError("The last message must be from the user.")
    if type(max_output) is not int or max_output < 1:
        raise ValueError("Use a positive output token limit.")

    system = messages[0]["content"] if messages[0]["role"] == "system" else None
    dialogue = messages[1:] if system is not None else messages
    if provider == "anthropic":
        body = dict(model=model, messages=dialogue, max_tokens=max_output)
        if system:
            body["system"] = system
        _merge_controls(body, fragment, provider)
        return "/v1/messages", body
    if provider == "google":
        contents = [
            dict(role="model" if m["role"] == "assistant" else "user", parts=[dict(text=m["content"])])
            for m in dialogue
        ]
        config = dict(maxOutputTokens=max_output)
        _merge_google_controls(config, fragment)
        body = dict(contents=contents, generationConfig=config)
        if system:
            body["systemInstruction"] = dict(parts=[dict(text=system)])
        return f"/v1beta/models/{model.removeprefix('models/')}:generateContent", body

    if provider == "xai":
        body = dict(model=model, input=messages, stream=False, store=False, max_output_tokens=max_output)
        _merge_controls(body, fragment, provider)
        return "/v1/responses", body

    body = dict(model=model, messages=messages, stream=False)
    if provider == "openai":
        body.update(max_completion_tokens=max_output, store=False)
    elif provider == "groq":
        body["max_completion_tokens"] = max_output
    else:
        body["max_tokens"] = max_output
    _merge_controls(body, fragment, provider)
    prefix = "/api" if provider == "openrouter" else "/openai" if provider == "groq" else ""
    return prefix + "/v1/chat/completions", body


def _input_tokens(provider, data):
    usage = data.get("usageMetadata" if provider == "google" else "usage")
    if not isinstance(usage, dict):
        return None
    if provider == "anthropic":
        counts = [usage.get("input_tokens")]
        for field in ("cache_read_input_tokens", "cache_creation_input_tokens"):
            if usage.get(field) is not None:
                counts.append(usage[field])
    elif provider == "xai":
        counts = [usage.get("input_tokens", usage.get("prompt_tokens"))]
    else:
        counts = [usage.get("promptTokenCount" if provider == "google" else "prompt_tokens")]
    return sum(counts) if all(type(c) is int and c >= 0 for c in counts) else None


def generate(provider: str, model: str, messages: list, *, api_key: str = "",
             port: int = 1234, max_output: int = 512,
             profile=None, resolved_controls=None, auth_method="api_key",
             billing_project=None) -> tuple[str, int | None]:
    """Return visible assistant text and provider-reported input tokens, if available.

    ``profile``/``resolved_controls`` are an optional pair (pass both or
    neither): when given, ``resolved_controls.validate_against(profile)``
    runs here at the final request-construction boundary -- before
    ``payload_fragment()``, payload construction, serialization and any
    connection -- on every send, against the exact profile object passed
    in, and the validated fragment is merged into the payload exactly once.
    Neither given keeps the legacy request with no sampling controls.
    Callers must pass the profile current at send time; the settings
    revision gate stays with the handler. Discovery (``local_models``) and
    modeless mode never pass this pair and invent no profile.
    """
    validate_model(provider, model)
    _validate_auth_method(provider, auth_method)
    check_chat_transport(provider, port, auth_method)
    validate_key(provider, api_key, model)
    fragment = _validated_fragment(profile, resolved_controls)
    path, body = _payload(provider, model, messages, max_output, fragment)
    if provider == "google" and auth_method == "oauth":
        if not isinstance(billing_project, str) or not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", billing_project):
            raise ValueError("Set a valid Google Cloud billing project.")
        model_name = model.removeprefix("models/")
        path = f"/v1/projects/{billing_project}/locations/global/publishers/google/models/{model_name}:generateContent"
    elif billing_project is not None:
        raise ValueError("A Google Cloud billing project requires Google sign-in.")
    if auth_method == "api_key":
        data = _request(provider, port, api_key, path, body)
    else:
        data = _request(provider, port, api_key, path, body, auth_method=auth_method)
    if auth_method == "api_key" and provider != "local":
        chat_metadata(total_tokens=quota_metadata.total_tokens(provider, data))
    try:
        if provider == "anthropic":
            text = "".join(b["text"] for b in data["content"] if b["type"] == "text")
        elif provider == "google":
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
        elif provider == "xai":
            if data.get("status") != "completed":
                raise ValueError
            text = "".join(part["text"] for item in data["output"]
                           if item["type"] == "message" and item["role"] == "assistant"
                           for part in item["content"] if part["type"] == "output_text")
        else:
            text = data["choices"][0]["message"]["content"]
            if provider == "mistral" and isinstance(text, list):
                text = "".join(part["text"] for part in text if part["type"] == "text")
        if not isinstance(text, str) or not text.strip() or (api_key and api_key in text):
            raise ValueError
        text.encode("utf-8")
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError("No usable text reply. Check the model ID and output token limit.") from None
    usage = data.get("usageMetadata" if provider == "google" else "usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    def count(value):
        return value if type(value) is int and 0 <= value <= 2**63 - 1 else None
    details = usage.get("input_tokens_details" if provider == "xai" else "prompt_tokens_details")
    details = details if isinstance(details, dict) else {}
    if provider == "google":
        output, cached = usage.get("candidatesTokenCount"), usage.get("cachedContentTokenCount")
        finish = data.get("candidates", [{}])[0].get("finishReason")
    elif provider == "anthropic":
        output, cached = usage.get("output_tokens"), usage.get("cache_read_input_tokens")
        finish = data.get("stop_reason")
    elif provider == "xai":
        output, cached = usage.get("output_tokens"), details.get("cached_tokens")
        finish = data.get("status")
    else:
        output, cached = usage.get("completion_tokens"), details.get("cached_tokens")
        if provider == "deepseek" and cached is None:
            cached = usage.get("prompt_cache_hit_tokens")
        finish = data.get("choices", [{}])[0].get("finish_reason")
    # Provider values are untrusted; retain only known, content-free labels.
    allowed = {"stop", "length", "content_filter", "tool_calls", "end_turn", "max_tokens",
               "stop_sequence", "STOP", "MAX_TOKENS", "SAFETY", "RECITATION", "completed"}
    cost = usage.get("cost") if provider == "openrouter" else None
    if type(cost) not in (int, float) or not 0 <= cost <= 1e12 or not math.isfinite(cost):
        cost = None
    writes = usage.get("cache_creation_input_tokens") if provider == "anthropic" else details.get("cache_write_tokens")
    chat_metadata(input_tokens=count(_input_tokens(provider, data)), output_tokens=count(output),
                  cache_write_tokens=count(writes), reported_cost_usd=cost,
                  cached_input_tokens=count(cached), finish_reason=finish if isinstance(finish, str) and finish in allowed else None)
    return text, _input_tokens(provider, data)
