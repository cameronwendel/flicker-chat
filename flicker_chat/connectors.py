"""Pure, bounded MCP and LSP message adapters for synthetic snapshots.

No server is started or contacted. The caller owns transport authentication,
approval and isolation. Server descriptions and returned text are untrusted.
"""
import hashlib
import json
import re
from dataclasses import dataclass
from urllib.parse import quote

from .projects import ProjectSnapshot
from .tool_protocol import (ToolCall, ToolDefinition, ToolResult, ToolProtocolError,
                            validate_calls, _check_json, _unique_object, _read_object)

MAX_WIRE = 65_536
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ConnectorError(ValueError):
    """A message, identity or effect is unsupported or inconsistent."""


def _load(raw):
    if type(raw) not in (str, bytes) or len(raw) > MAX_WIRE:
        raise ConnectorError("Invalid protocol message size.")
    try:
        if type(raw) is bytes:
            raw = raw.decode("utf-8")
        if len(raw.encode("utf-8")) > MAX_WIRE:
            raise ConnectorError("Invalid protocol message size.")
        value = json.loads(raw, object_pairs_hook=_unique_object)
        _check_json(value)
        return value
    except (ValueError, UnicodeError, RecursionError):
        raise ConnectorError("Invalid protocol JSON.") from None


def _encode(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _id(value):
    if type(value) is not int or not 1 <= value <= 2**31 - 1:
        raise ConnectorError("Invalid RPC ID.")
    return value


@dataclass(frozen=True, slots=True)
class MCPTool:
    server_id: str
    remote_name: str
    definition: ToolDefinition
    effect: str

    def __post_init__(self):
        if (type(self.server_id) is not str or not _NAME.fullmatch(self.server_id)
                or type(self.remote_name) is not str or not _NAME.fullmatch(self.remote_name)
                or type(self.definition) is not ToolDefinition
                or self.definition.name != self.server_id + "." + self.remote_name
                or self.effect != "read"):
            raise ConnectorError("Unsupported tool identity or effect.")

    @classmethod
    def pin(cls, server_id, remote_name, description, schema, *, effect):
        try:
            definition = ToolDefinition(server_id + "." + remote_name, description, _encode(schema))
        except (TypeError, ValueError, RecursionError):
            raise ConnectorError("Unsupported tool schema.") from None
        return cls(server_id, remote_name, definition, effect)

    @property
    def digest(self):
        data = [self.server_id, self.remote_name, self.definition.description,
                self.definition.input_schema_json, self.effect]
        return hashlib.sha256(_encode(data).encode("ascii")).hexdigest()


class MCPAdapter:
    """Correlate tool calls to a reviewed identity and latch repeated failures."""
    def __init__(self, pin, *, failure_limit=3):
        if type(pin) is not MCPTool or type(failure_limit) is not int or not 1 <= failure_limit <= 10:
            raise ConnectorError("Invalid connector configuration.")
        self.pin = pin
        self.failure_limit = failure_limit
        self.failures = 0
        self.pending = {}
        self.used = set()

    @property
    def blocked(self):
        return self.failures >= self.failure_limit

    def _failure(self):
        self.failures += 1
        if self.blocked:
            self.pending.clear()

    def disconnected(self):
        """Report a transport failure. Opening a new adapter requires review."""
        self.pending.clear()
        self._failure()

    def request(self, call, *, current, rpc_id):
        if self.blocked:
            raise ConnectorError("Connector is blocked.")
        if type(current) is not MCPTool or current != self.pin:
            self.failures = self.failure_limit
            self.pending.clear()
            raise ConnectorError("Tool identity or schema changed.")
        _id(rpc_id)
        if rpc_id in self.used or len(self.used) >= 1024 or len(self.pending) >= 8:
            raise ConnectorError("RPC ID is reused or the request limit is reached.")
        try:
            validate_calls((self.pin.definition,), (call,), supports_tools=True)
        except ToolProtocolError:
            raise ConnectorError("Tool arguments failed validation.") from None
        if type(call) is not ToolCall:
            raise ConnectorError("Invalid tool call.")
        payload = _encode({"jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
                           "params": {"name": self.pin.remote_name,
                                      "arguments": json.loads(call.arguments_json)}})
        if len(payload) > MAX_WIRE:
            raise ConnectorError("RPC request exceeds its byte limit.")
        self.used.add(rpc_id)
        self.pending[rpc_id] = call.call_id
        return payload

    def response(self, raw, *, expected_id):
        _id(expected_id)
        if self.blocked or expected_id not in self.pending:
            raise ConnectorError("No matching pending request.")
        call_id = self.pending.pop(expected_id)
        try:
            data = _load(raw)
            if (type(data) is not dict or data.get("jsonrpc") != "2.0"
                    or type(data.get("id")) is not int or data["id"] != expected_id
                    or set(data) not in ({"jsonrpc", "id", "result"}, {"jsonrpc", "id", "error"})):
                raise ConnectorError("RPC response does not match the request.")
            if "error" in data:
                error = data["error"]
                if (type(error) is not dict or set(error) - {"code", "message", "data"}
                        or type(error.get("code")) is not int or type(error.get("message")) is not str):
                    raise ConnectorError("Invalid RPC error.")
                self._failure()
                return ToolResult(call_id, "failed", "Connector returned an RPC error.")
            result = data["result"]
            if (type(result) is not dict or set(result) - {"content", "isError"}
                    or type(result.get("isError", False)) is not bool
                    or type(result.get("content")) is not list or len(result["content"]) > 32):
                raise ConnectorError("Unsupported tool result.")
            parts = []
            for item in result["content"]:
                if (type(item) is not dict or set(item) != {"type", "text"}
                        or item["type"] != "text" or type(item["text"]) is not str):
                    raise ConnectorError("Unsupported tool content.")
                parts.append(item["text"])
            try:
                output = ToolResult(call_id, "failed" if result.get("isError", False) else "ok",
                                    "\n".join(parts))
            except ToolProtocolError:
                raise ConnectorError("Tool output exceeds its limit.") from None
            if output.status == "failed":
                self._failure()
            else:
                self.failures = 0
            return output
        except ConnectorError:
            self._failure()
            raise


def virtual_uri(snapshot, path):
    """Return the sole canonical URI for a file in this immutable snapshot."""
    if type(snapshot) is not ProjectSnapshot:
        raise ConnectorError("A project snapshot is required.")
    try:
        snapshot.content(path)
    except (ValueError, KeyError):
        raise ConnectorError("Unknown virtual file.") from None
    return "flicker-vfs:///" + snapshot.digest + "/" + quote(path, safe="/")


def _uri_paths(snapshot):
    if type(snapshot) is not ProjectSnapshot:
        raise ConnectorError("A project snapshot is required.")
    prefix = "flicker-vfs:///" + snapshot.digest + "/"
    return {prefix + quote(path, safe="/"): path for path, _ in snapshot.files}


def _position(value, text):
    if (type(value) is not dict or set(value) != {"line", "character"}
            or type(value["line"]) is not int or type(value["character"]) is not int):
        raise ConnectorError("Invalid LSP position.")
    lines = text.split("\n")
    line, character = value["line"], value["character"]
    if not 0 <= line < len(lines) or not 0 <= character <= len(lines[line].removesuffix("\r").encode("utf-16-le")) // 2:
        raise ConnectorError("LSP position is outside the snapshot.")
    # UTF-16 offsets cannot point between a surrogate pair.
    try:
        lines[line].encode("utf-16-le")[:character * 2].decode("utf-16-le")
    except UnicodeError:
        raise ConnectorError("Invalid UTF-16 position.") from None
    return line, character


def _range(value, text):
    if type(value) is not dict or set(value) != {"start", "end"}:
        raise ConnectorError("Invalid LSP range.")
    start, end = _position(value["start"], text), _position(value["end"], text)
    if start > end:
        raise ConnectorError("Reversed LSP range.")
    return start, end


def validate_diagnostics(snapshot, uri, raw):
    """Validate a diagnostics array against the exact virtual document."""
    paths = _uri_paths(snapshot)
    if type(uri) is not str or uri not in paths:
        raise ConnectorError("Diagnostic URI is outside the snapshot.")
    path = paths[uri]
    data = _load(raw)
    if type(data) is not list or len(data) > 200:
        raise ConnectorError("Invalid diagnostics.")
    result = []
    for item in data:
        if (type(item) is not dict or set(item) - {"range", "message", "severity", "source", "code"}
                or "range" not in item or type(item.get("message")) is not str
                or len(item["message"].encode("utf-8")) > 2048
                or ("severity" in item and (type(item["severity"]) is not int or not 1 <= item["severity"] <= 4))):
            raise ConnectorError("Invalid diagnostic.")
        result.append((path, _range(item["range"], snapshot.content(path)),
                       item.get("severity"), item["message"]))
    return tuple(result)


def validate_definitions(snapshot, raw):
    """Accept only Location objects pointing into this snapshot."""
    paths = _uri_paths(snapshot)
    data = _load(raw)
    if data is None:
        return ()
    if type(data) is dict:
        data = [data]
    if type(data) is not list or len(data) > 50:
        raise ConnectorError("Invalid definition locations.")
    result = []
    for item in data:
        if (type(item) is not dict or set(item) != {"uri", "range"}
                or type(item["uri"]) is not str or item["uri"] not in paths):
            raise ConnectorError("Definition URI is outside the snapshot.")
        path = paths[item["uri"]]
        result.append((path, _range(item["range"], snapshot.content(path))))
    return tuple(result)
