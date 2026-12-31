"""Deterministic, owner-configured checks. No executable or transport hooks.

Construct these objects from trusted application configuration only. Project
guidance, model output and tool content are never configuration sources.
"""
import re
from dataclasses import dataclass

from .tool_protocol import ToolCall, ToolResult

_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_EVENTS = frozenset({"pre_tool", "post_tool", "failure", "pre_finish"})


@dataclass(frozen=True, slots=True)
class HookRule:
    rule_id: str
    event: str
    priority: int = 0
    tool: str | None = None
    max_bytes: int | None = None
    required_status: str | None = None
    required_tool: str | None = None
    deny: bool = False

    def __post_init__(self):
        if (type(self.rule_id) is not str or not _ID.fullmatch(self.rule_id)
                or self.event not in _EVENTS or type(self.priority) is not int
                or not -1000 <= self.priority <= 1000 or type(self.deny) is not bool):
            raise ValueError("Invalid hook rule.")
        for name in (self.tool, self.required_tool):
            if name is not None and (type(name) is not str or len(name) > 128
                                     or not re.fullmatch(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+", name)):
                raise ValueError("Invalid hook tool name.")
        if self.max_bytes is not None and (type(self.max_bytes) is not int
                                            or not 0 <= self.max_bytes <= 65536):
            raise ValueError("Invalid hook byte limit.")
        if self.required_status is not None and self.required_status not in {"ok", "denied", "failed"}:
            raise ValueError("Invalid hook status.")
        if ((self.event == "pre_tool" and self.required_status is not None)
                or (self.event != "pre_finish" and self.required_tool is not None)
                or (self.event == "pre_finish" and any(x is not None for x in
                                                      (self.tool, self.max_bytes, self.required_status)))
                or not (self.deny or self.max_bytes is not None or self.required_status is not None
                        or self.required_tool is not None)):
            raise ValueError("Hook rule does not apply to this event.")


@dataclass(frozen=True, slots=True)
class HookDecision:
    allowed: bool
    rule_id: str | None = None
    reason: str = "allowed"

    @property
    def feedback(self):
        # No rule content or tool text is reflected into the next prompt.
        return "Hook blocked progression. Review the requested action or ask the owner."


@dataclass(frozen=True, slots=True)
class HookConfig:
    revision: str
    rules: tuple[HookRule, ...]

    def __post_init__(self):
        if (type(self.revision) is not str or not _ID.fullmatch(self.revision)
                or type(self.rules) is not tuple or len(self.rules) > 32
                or any(type(rule) is not HookRule for rule in self.rules)
                or len({rule.rule_id for rule in self.rules}) != len(self.rules)):
            raise ValueError("Invalid trusted hook configuration.")
        object.__setattr__(self, "rules", tuple(sorted(self.rules, key=lambda r: (r.priority, r.rule_id))))

    def evaluate(self, event, *, call=None, result=None, completed=()):
        """Evaluate once without recursion, I/O, callbacks or mutation."""
        if (event not in _EVENTS or (call is not None and type(call) is not ToolCall)
                or (result is not None and type(result) is not ToolResult)
                or type(completed) not in (tuple, list) or len(completed) > 256
                or any(type(name) is not str or len(name) > 128 for name in completed)):
            return HookDecision(False, reason="invalid_context")
        if event in {"pre_tool", "post_tool", "failure"} and call is None:
            return HookDecision(False, reason="invalid_context")
        if event == "post_tool" and (result is None or result.call_id != call.call_id):
            return HookDecision(False, reason="invalid_context")
        for rule in self.rules:
            if rule.event != event or (rule.tool is not None and (call is None or call.name != rule.tool)):
                continue
            size = (len(result.content.encode()) if result is not None else
                    len(call.arguments_json.encode()) if call is not None else 0)
            if (rule.deny or (rule.max_bytes is not None and size > rule.max_bytes)
                    or (rule.required_status is not None and
                        (result is None or result.status != rule.required_status))
                    or (rule.required_tool is not None and rule.required_tool not in completed)):
                return HookDecision(False, rule.rule_id, "rule_blocked")
        return HookDecision(True)
