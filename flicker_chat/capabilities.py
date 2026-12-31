"""Metadata for effect paths that require policy admission."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal


ScopeKind = Literal["session", "conversation", "worker", "project"]
EffectClass = Literal["read", "write", "irreversible", "spend"]


@dataclass(frozen=True, slots=True)
class Capability:
    entry_point: str
    effect_class: EffectClass
    scopes: frozenset[ScopeKind]
    requires_isolation: bool = False

    def __post_init__(self):
        if type(self.entry_point) is not str or not 0 < len(self.entry_point) <= 128:
            raise ValueError("Invalid capability entry point.")
        if type(self.effect_class) is not str or self.effect_class not in _EFFECTS:
            raise ValueError("Invalid capability effect class.")
        if type(self.requires_isolation) is not bool:
            raise ValueError("Invalid capability isolation requirement.")
        if type(self.scopes) in (str, bytes):
            raise ValueError("Invalid capability scopes.")
        try:
            scopes = frozenset(self.scopes)
        except TypeError:
            raise ValueError("Invalid capability scopes.") from None
        if (not scopes or len(scopes) > len(_SCOPE_KINDS)
                or any(type(scope) is not str for scope in scopes)
                or not scopes <= _SCOPE_KINDS):
            raise ValueError("Invalid capability scopes.")
        object.__setattr__(self, "scopes", scopes)


_SCOPE_KINDS = frozenset({"session", "conversation", "worker", "project"})
_EFFECTS = frozenset({"read", "write", "irreversible", "spend"})


_PROJECT = frozenset({"project"})
_ALL_SCOPES = frozenset({"session", "conversation", "worker", "project"})

# Entry points identify the owning component. This registry stores no handlers.
REGISTRY = MappingProxyType({
    "fs.read": Capability("workspace", "read", _PROJECT),
    "fs.write": Capability("workspace_edits", "write", _PROJECT),
    "trusted.exec": Capability("development", "irreversible", _PROJECT),
    "exec": Capability("sandbox", "irreversible", _PROJECT, requires_isolation=True),
    "net_egress": Capability("egress", "irreversible", _ALL_SCOPES),
    "data.disclose": Capability("egress", "irreversible", _ALL_SCOPES),
    "secret.use": Capability("secrets", "irreversible", _ALL_SCOPES - {"worker"}),
    "spend": Capability("spend", "spend", _ALL_SCOPES - {"worker"}),
    "memory.promote": Capability("project_memory", "write", _PROJECT),
    "mcp.call": Capability("mcp_client", "irreversible", _PROJECT),
})
