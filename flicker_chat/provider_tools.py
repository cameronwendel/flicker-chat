"""Pure native tool message adapters. Transport and authority live elsewhere."""

import hashlib
import json

from . import tool_protocol as protocol


def _name(name):
    # Native function names cannot reliably contain the namespace separator.
    return "t_" + hashlib.sha256(name.encode()).hexdigest()[:32]


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _definitions(definitions, supports_tools):
    protocol.validate_calls(definitions, (), supports_tools=supports_tools)
    ordered = sorted(definitions, key=lambda item: item.name)
    names = {_name(item.name): item.name for item in ordered}
    if len(names) != len(ordered):
        raise protocol.ToolProtocolError("Native tool names collide.")
    return ordered, names


def encode(provider, definitions, exchanges=(), *, supports_tools=False):
    """Return native tools and complete assistant/result message suffixes.

    Each exchange is (assistant text, validated calls, matching results).
    The caller appends messages to the provider's text conversation.
    """
    ordered, _ = _definitions(definitions, supports_tools)
    if provider not in ("openai", "anthropic"):
        raise ValueError("Unsupported native tool format.")
    if provider == "openai":
        tools = [dict(type="function", function=dict(name=_name(d.name), description=d.description,
                 parameters=json.loads(_json(json.loads(d.input_schema_json))))) for d in ordered]
    else:
        tools = [dict(name=_name(d.name), description=d.description,
                      input_schema=json.loads(_json(json.loads(d.input_schema_json)))) for d in ordered]
    messages = []
    for text, calls, results in exchanges:
        calls = protocol.validate_calls(ordered, calls, supports_tools=supports_tools)
        results = protocol.bind_results(calls, results)
        if not calls:
            raise protocol.ToolProtocolError("A tool exchange must contain calls.")
        if provider == "openai":
            messages.append(dict(role="assistant", content=text or None, tool_calls=[
                dict(id=c.call_id, type="function", function=dict(name=_name(c.name),
                     arguments=c.arguments_json)) for c in calls]))
            messages.extend(dict(role="tool", tool_call_id=r.call_id,
                                 content=_json(dict(status=r.status, content=r.content))) for r in results)
        else:
            blocks = ([dict(type="text", text=text)] if text else []) + [
                dict(type="tool_use", id=c.call_id, name=_name(c.name),
                     input=json.loads(c.arguments_json)) for c in calls]
            messages.append(dict(role="assistant", content=blocks))
            messages.append(dict(role="user", content=[
                dict(type="tool_result", tool_use_id=r.call_id, is_error=r.status != "ok",
                     content=_json(dict(status=r.status, content=r.content))) for r in results]))
    return tools, messages


def parse(provider, response, definitions, *, supports_tools=False):
    """Parse a bounded HTTP-decoded response into text and validated proposals."""
    _, names = _definitions(definitions, supports_tools)
    calls = []
    try:
        if provider == "openai":
            message = response["choices"][0]["message"]
            text = message.get("content") or ""
            items = message.get("tool_calls") or []
            if not isinstance(items, list) or len(items) > protocol.MAX_CALLS:
                raise ValueError
            for item in items:
                if item["type"] != "function":
                    raise ValueError
                fn = item["function"]
                calls.append(protocol.ToolCall(item["id"], names[fn["name"]], fn["arguments"]))
        elif provider == "anthropic":
            parts = response["content"]
            if not isinstance(parts, list) or len(parts) > protocol.MAX_CALLS + 16:
                raise ValueError
            texts = []
            for part in parts:
                if part["type"] == "text":
                    texts.append(part["text"])
                elif part["type"] == "tool_use":
                    calls.append(protocol.ToolCall(part["id"], names[part["name"]], _json(part["input"])))
                else:
                    raise ValueError
            text = "".join(texts)
        else:
            raise ValueError
        if not isinstance(text, str):
            raise ValueError
        text.encode()
        validated = protocol.validate_calls(definitions, calls, supports_tools=supports_tools)
    except (KeyError, IndexError, TypeError, ValueError, UnicodeError, RecursionError):
        raise protocol.ToolProtocolError("Invalid native tool response.") from None
    return text, validated
