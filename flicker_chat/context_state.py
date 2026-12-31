"""Pure, bounded working context for a future run loop.

Callers own durable storage, authority, source verification and provider framing.
No content here can authorize a tool. Sizes are bytes of serialized input unless
an adapter supplies a stricter measurement function.
"""

from dataclasses import asdict, dataclass, replace
import hashlib
import json

from . import tool_protocol as protocol


def _wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class Source:
    source_id: str
    role: str
    digest: str
    revision: str

    def __post_init__(self):
        if self.role not in ("user", "assistant", "tool", "file"):
            raise ValueError("Invalid source role.")
        if not self.source_id or not self.revision or len(self.digest) != 64:
            raise ValueError("A source needs an identity, revision and SHA-256 digest.")
        if any(c not in "0123456789abcdef" for c in self.digest):
            raise ValueError("Invalid source digest.")


@dataclass(frozen=True)
class Entry:
    entry_id: str
    text: str
    sources: tuple[Source, ...] = ()
    essential: bool = False
    # A complete native call/result exchange is compacted as one unit.
    calls: tuple[protocol.ToolCall, ...] = ()
    results: tuple[protocol.ToolResult, ...] = ()

    def __post_init__(self):
        if not self.entry_id or len(self.entry_id) > 128:
            raise ValueError("Invalid context entry identity.")
        if len(self.text.encode()) > 65536 or len(self.sources) > 32:
            raise ValueError("Context entry exceeds its limit.")
        if self.calls or self.results:
            protocol.bind_results(self.calls, self.results)


@dataclass(frozen=True)
class Scratch:
    key: str
    text: str
    source: Source | None = None

    def __post_init__(self):
        if not self.key or len(self.key.encode()) > 128 or len(self.text.encode()) > 2048:
            raise ValueError("Scratch entry exceeds its limit.")


@dataclass(frozen=True)
class WorkingContext:
    prefix: str
    tools: tuple
    entries: tuple[Entry, ...]
    scratch: tuple[Scratch, ...]
    current: str
    compacted: tuple[str, ...]


def _receipt(entry, reason):
    digest = hashlib.sha256(_wire(asdict(entry))).hexdigest()
    return Entry(entry.entry_id, f"{reason}; receipt sha256:{digest}", entry.sources)


def _default_measure(ctx):
    return len(_wire(dict(prefix=ctx.prefix, tools=[asdict(t) for t in ctx.tools],
                          entries=[asdict(e) for e in ctx.entries],
                          scratch=[asdict(s) for s in ctx.scratch], current=ctx.current)))


def pack(prefix, tools, entries, scratch, current, input_limit, *, validate=None, measure=None):
    """Pack against the actual input allowance after output reserve.

    validate(Source) must return True for a current source. Missing validation
    drops sourced content. measure may serialize the provider's full request
    including schema and framing. It must not perform I/O.
    """
    if type(input_limit) is not int or input_limit <= 0:
        raise ValueError("A positive input allowance is required.")
    if len(entries) > 128 or len(scratch) > 16:
        raise ValueError("Working context exceeds its entry limit.")
    if len({e.entry_id for e in entries}) != len(entries):
        raise ValueError("Duplicate context entry identity.")
    if len({s.key for s in scratch}) != len(scratch):
        raise ValueError("Duplicate scratch key.")
    protocol.validate_calls(tools, (), supports_tools=True)
    tools = tuple(sorted(tools, key=lambda t: t.name))
    valid = lambda source: validate is not None and validate(source) is True
    clean = []
    compacted = []
    for entry in entries:
        if any(not valid(s) for s in entry.sources):
            if entry.essential:
                raise ValueError("An essential context source is stale.")
            clean.append(_receipt(entry, "Source unavailable"))
            compacted.append(entry.entry_id)
        else:
            clean.append(entry)
    scratch = tuple(s for s in scratch if s.source is None or valid(s.source))
    measure = measure or _default_measure

    def context():
        return WorkingContext(prefix, tools, tuple(clean), scratch, current, tuple(compacted))

    size = measure(context())
    if size > input_limit * 0.8:
        for i, entry in enumerate(clean):
            if size <= input_limit * 0.6:
                break
            if entry.essential or entry.entry_id in compacted:
                continue
            candidate = _receipt(entry, "Compacted")
            clean[i] = candidate
            next_size = measure(context())
            if next_size >= size:
                clean[i] = entry
                continue
            compacted.append(entry.entry_id)
            size = next_size
    if size > input_limit:
        raise ValueError("Essential context exceeds the input allowance.")
    return context()


def child(parent, selected_ids, *, tools, prefix, current, input_limit, validate=None, measure=None):
    """Create an independent context with explicitly selected evidence only.

    Child scratch is empty. No unselected history or parent scratch is inherited.
    Permissions, budget reservations and child results are managed by the caller.
    """
    wanted = set(selected_ids)
    available = {e.entry_id for e in parent.entries}
    if not wanted <= available:
        raise ValueError("Child selected an unknown parent entry.")
    entries = tuple(e for e in parent.entries if e.entry_id in wanted)
    if not set(tools) <= set(parent.tools):
        raise ValueError("Child tools exceed the parent tool set.")
    return pack(prefix, tools, entries, (), current, input_limit,
                validate=validate, measure=measure)
