"""Provider-neutral validation for tool proposals and result batches.

Byte limits cover the named fields before provider escaping or framing. Future
adapters must budget complete serialized requests and apply their endpoint's
numeric limits. The runtime must bind approvals to exact argument JSON and the
current turn and round. Call IDs are checked within each batch.
"""

import json
import math
import re
from dataclasses import dataclass, field
from typing import Literal


MAX_TOOLS = 16
MAX_CALLS = 8
MAX_SCHEMA_BYTES = 8_192
MAX_ARGUMENT_BYTES = 8_192
MAX_RESULT_BYTES = 16_384
MAX_TOOLSET_BYTES = 32_768
MAX_BATCH_ARGUMENT_BYTES = 32_768
MAX_BATCH_RESULT_BYTES = 65_536
MAX_JSON_DEPTH = 16

_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
_CALL_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_SCALAR_TYPES = {
    "boolean": (bool,), "integer": (int,), "number": (int, float),
    "null": (type(None),), "string": (str,),
}


class ToolProtocolError(ValueError):
    """An invalid or out-of-budget tool message."""


class UnsupportedToolSchema(ToolProtocolError):
    """A schema uses a feature outside the supported subset."""


class ToolSupportError(ToolProtocolError):
    """The selected model has no verified tool support."""


def _utf8_size(value, limit, label):
    if type(value) is not str:
        raise ToolProtocolError(f"{label} must be text.")
    if len(value) > limit:
        raise ToolProtocolError(f"{label} exceeds its byte limit.")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise ToolProtocolError(f"{label} must be valid UTF-8.") from None
    if size > limit:
        raise ToolProtocolError(f"{label} exceeds its byte limit.")
    return size


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ToolProtocolError("Tool JSON contains a duplicate object key.")
        result[key] = value
    return result


def _check_json(value, depth=0):
    if depth > MAX_JSON_DEPTH:
        raise ToolProtocolError("Tool JSON exceeds its nesting limit.")
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ToolProtocolError("Tool JSON contains a non-finite number.")
    elif isinstance(value, list):
        for item in value:
            _check_json(item, depth + 1)
    elif isinstance(value, dict):
        for key, item in value.items():
            key.encode("utf-8")
            _check_json(item, depth + 1)


def _read_object(value, limit, label):
    _utf8_size(value, limit, label)
    try:
        data = json.loads(value, object_pairs_hook=_unique_object)
        _check_json(data)
    except ToolProtocolError:
        raise
    except (ValueError, RecursionError):
        raise ToolProtocolError(f"{label} must be valid JSON with UTF-8 text.") from None
    if not isinstance(data, dict):
        raise ToolProtocolError(f"{label} must be a JSON object.")
    return data


def _check_schema(schema):
    if not isinstance(schema, dict) or type(schema.get("type")) is not str:
        raise ToolProtocolError("Each tool schema must specify one type.")
    kind = schema["type"]
    fields = {"type", "description"}
    if kind == "object":
        fields.update({"properties", "required", "additionalProperties"})
    elif kind == "array":
        fields.add("items")
    elif kind not in _SCALAR_TYPES:
        raise UnsupportedToolSchema("Tool schema uses an unsupported type.")
    if schema.keys() - fields:
        raise UnsupportedToolSchema("Tool schema uses unsupported keywords.")
    if "description" in schema and type(schema["description"]) is not str:
        raise ToolProtocolError("Tool schema descriptions must be text.")

    if kind == "array":
        _check_schema(schema.get("items"))
    elif kind == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if schema.get("additionalProperties") is not False:
            raise UnsupportedToolSchema("Tool schema objects must set additionalProperties to false.")
        if (not isinstance(properties, dict) or not isinstance(required, list)
                or any(type(name) is not str or name not in properties for name in required)
                or len(set(required)) != len(required)):
            raise ToolProtocolError("Tool schema has invalid properties or required fields.")
        for property_schema in properties.values():
            _check_schema(property_schema)


def _check_arguments(value, schema):
    kind = schema["type"]
    if kind == "object" and isinstance(value, dict):
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        if value.keys() - properties.keys() or required - value.keys():
            raise ToolProtocolError("Tool arguments contain unknown fields or omit required fields.")
        for key, item in value.items():
            _check_arguments(item, properties[key])
    elif kind == "array" and isinstance(value, list):
        for item in value:
            _check_arguments(item, schema["items"])
    elif type(value) not in _SCALAR_TYPES.get(kind, ()):
        raise ToolProtocolError("Tool argument type does not match the reviewed schema.")


def _check_tool_name(name):
    if type(name) is not str or len(name) > 128 or not _TOOL_NAME.fullmatch(name):
        raise ToolProtocolError("Use a namespaced tool name in server.tool form.")


def _check_call_id(call_id):
    if type(call_id) is not str or not _CALL_ID.fullmatch(call_id):
        raise ToolProtocolError("Tool call ID is missing or invalid.")


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A tool declaration using closed objects and explicitly typed JSON values.

    Only the schema keywords validated above are supported. An integer must
    use JSON integer syntax. The declaration carries no approval or authority.
    """

    name: str
    description: str = field(repr=False)
    input_schema_json: str = field(repr=False)

    def __post_init__(self):
        _check_tool_name(self.name)
        _utf8_size(self.description, 1_024, "Tool description")
        schema = _read_object(self.input_schema_json, MAX_SCHEMA_BYTES, "Tool schema")
        _check_schema(schema)
        if schema["type"] != "object":
            raise ToolProtocolError("Tool input schemas must describe objects.")


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A model proposal. Schema validation and policy checks are separate steps."""

    call_id: str
    name: str
    arguments_json: str = field(repr=False)

    def __post_init__(self):
        _check_call_id(self.call_id)
        _check_tool_name(self.name)
        _read_object(self.arguments_json, MAX_ARGUMENT_BYTES, "Tool arguments")


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Untrusted content for one call ID, with an outcome assigned by the harness."""

    call_id: str
    status: Literal["ok", "denied", "failed"]
    content: str = field(repr=False)

    def __post_init__(self):
        _check_call_id(self.call_id)
        if type(self.status) is not str or self.status not in ("ok", "denied", "failed"):
            raise ToolProtocolError("Tool result status is invalid.")
        _utf8_size(self.content, MAX_RESULT_BYTES, "Tool result")


def _bounded_batch(batch, item_type, limit):
    if type(batch) not in (tuple, list) or len(batch) > limit:
        raise ToolProtocolError("Invalid tool batch or too many tool messages.")
    items = tuple(batch)
    if len(items) > limit or any(type(item) is not item_type for item in items):
        raise ToolProtocolError("Tool batch contains an invalid message type.")
    return items


def validate_calls(definitions: list[ToolDefinition] | tuple[ToolDefinition, ...],
                   calls: list[ToolCall] | tuple[ToolCall, ...], *,
                   supports_tools: bool = False) -> tuple[ToolCall, ...]:
    """Validate one response batch against the declared tool set before policy review."""
    definitions = _bounded_batch(definitions, ToolDefinition, MAX_TOOLS)
    calls = _bounded_batch(calls, ToolCall, MAX_CALLS)
    if (definitions or calls) and supports_tools is not True:
        raise ToolSupportError("The selected model has no verified tool support.")

    by_name = {tool.name: tool for tool in definitions}
    if len(by_name) != len(definitions):
        raise ToolProtocolError("Tool set contains duplicate names.")
    if sum(len(tool.input_schema_json.encode()) + len(tool.description.encode())
           + len(tool.name) for tool in definitions) > MAX_TOOLSET_BYTES:
        raise ToolProtocolError("Tool set exceeds its byte limit.")
    if len({call.call_id for call in calls}) != len(calls):
        raise ToolProtocolError("Tool batch contains duplicate call IDs.")
    if sum(len(call.arguments_json.encode()) for call in calls) > MAX_BATCH_ARGUMENT_BYTES:
        raise ToolProtocolError("Tool arguments exceed the batch byte limit.")
    for call in calls:
        if call.name not in by_name:
            raise ToolProtocolError("Model requested a tool outside the declared tool set.")
        _check_arguments(json.loads(call.arguments_json), json.loads(by_name[call.name].input_schema_json))
    return calls


def bind_results(calls: tuple[ToolCall, ...],
                 results: list[ToolResult] | tuple[ToolResult, ...]) -> tuple[ToolResult, ...]:
    """Require one result per call in a validated batch and return them in call order."""
    calls = _bounded_batch(calls, ToolCall, MAX_CALLS)
    results = _bounded_batch(results, ToolResult, MAX_CALLS)
    by_id = {result.call_id: result for result in results}
    call_ids = {call.call_id for call in calls}
    if len(by_id) != len(results) or len(call_ids) != len(calls) or by_id.keys() != call_ids:
        raise ToolProtocolError("Tool results must match each call exactly once.")
    if sum(len(result.content.encode()) for result in results) > MAX_BATCH_RESULT_BYTES:
        raise ToolProtocolError("Tool results exceed the batch byte limit.")
    return tuple(by_id[call.call_id] for call in calls)
