"""Model-profile contract: metadata types and pure sampling resolution.

Phase 0 only. This module is dependency-light by design: standard library
only, no imports from ``providers``/``egress``/``settings``, and no network
or file I/O at import or call time. Provider adapters, egress wiring, budget
policy and UI all consume these types later; nothing here talks to a model.

Offline / modeless mode maps to *no* ``ModelProfile`` (``None`` at the M1
settings layer): no synthetic default profile is invented here, and sampling
controls simply stay omitted. This contract invents no profile of its own.

Contract vocabulary (stable for the parallel owners in EXECPLAN Phase 0):

- Controls: ``CONTROL_NAMES`` -- temperature, top_p, top_k, reasoning_effort.
- Limits: ``LIMIT_NAMES`` -- context, max_output, input. ``input`` is a hard
  ceiling, deliberately distinct from a harness ``Budget.target`` (a user /
  harness packing target, not a model limit).
- Support: ``Support`` tri-state SUPPORTED / UNSUPPORTED / UNKNOWN.
- Limit scope: ``LimitScope`` -- architecture / deployment / account are
  provenance scopes for a limit entry, *not* a precedence order. The
  effective ceiling for context/max_output/input is fail-closed: the most
  restrictive KNOWN applicable entry across all scopes (minimum value), or
  unknown (``None``) only when no known entry exists. Equal values tie-break
  to the most specific provenance (account > deployment > architecture).
  ``ModelProfile.limit(name, scope=...)`` with an explicit scope preserves
  the scope-specific lookup, returning that scope's entry (including a
  ``None``-valued entry) for provenance; without a scope it returns the
  binding effective entry (see ``effective_limit_entry``).
- Input ceiling: only explicit ``LimitEntry(name="input")`` entries are a
  hard profile input ceiling. ``ModelProfile.input_ceiling()`` /
  ``effective_limit_entry("input")`` / ``limit_value("input")`` return the
  most restrictive KNOWN explicit ``input`` entry across scopes (minimum
  value, specificity tie-break), or ``None`` only when no known explicit
  entry exists. There is no context-minus-max_output derivation: a model's
  ``max_output`` capability is not the per-request output allowance, and
  context semantics are not universal, so inconsistent context/max_output
  metadata never raises from input/public paths here. M1 runtime may
  compute a request allowance only from verified provider-specific
  context semantics plus the actual requested output reserve (e.g.
  ``context - requested_output`` when context is known to be a total),
  then apply the explicit input ceiling and ``Budget.target`` separately.
- ``OMIT``: explicit singleton sentinel meaning "omit this control from the
  payload; the provider/server default applies server-side". Always test
  with ``is OMIT`` / ``is not OMIT`` -- never truthiness. Falsy-but-valid
  values such as ``temperature=0.0`` and ``top_p=0`` are real values and
  survive resolution, refresh and merging.

Unknown stays unknown: a missing limit is ``None`` (see ``LimitEntry.value``
and ``ModelProfile.limit_value``), never coerced to a default number.
Provider/server defaults are stored separately (``ModelProfile.
provider_defaults``) from publisher recommendations
(``ModelProfile.recommendation``) and are never emitted by ``resolve`` --
resolution falls through to ``OMIT`` instead.

Range provenance: ``ControlSpec.minimum``/``maximum``/``allowed_values`` are
ENFORCED bounds only (what ``resolve`` checks). Documented/advisory ranges
live in ``documented_minimum``/``documented_maximum``/
``documented_allowed_values`` and are never enforced, and ``range_source``
(``none``/``documentation``/``provider``/``profile``/``model_card``) labels
where the range claim came from. The UNKNOWN fallback
(``default_control_spec``) carries documentation ranges only, so an explicit
value exceeding a documentation default (e.g. UNKNOWN ``temperature=2.5``)
resolves; only provider/profile/model-card declared enforced ranges (and
unsupported support / incompatibilities) reject. Enforced bounds require
an explicit ``range_source`` in {provider, profile, model_card} -- a
missing source with enforced bounds raises ``ValueError`` rather than
inferring provenance. Conversely those enforced sources require at least
one enforced bound or allowed value; ``documentation`` requires
documented bounds and no enforced bounds; ``none`` requires no enforced
or documented bounds.

Stale handling: ``resolve`` populates ``ResolvedControls.stale_fields`` for
fields that actually resolved to a value when (a) the field's ``ControlSpec``
is stale, or (b) the value was supplied by a stale selected
``Recommendation``. An explicit user override (including preserved manual
overrides) replacing a recommendation field clears *recommendation*
staleness for that field, but never *spec* staleness. Phase 0 only carries
the visible ``stale_fields`` qualification: ``public()`` surfaces it while
``payload_fragment()`` remains provider payload only. M1 settings/UI must
surface ``stale_fields`` and decide warn/block before applying -- there is no
bare unqualified application of stale-resolved values.

``resolve(profile, overrides, selected_recommendation)`` precedence, per
control: valid user override (explicit ``overrides`` over the profile's
preserved manual overrides) -> compatible user-selected recommendation ->
``OMIT``. Values for UNSUPPORTED controls, out-of-*enforced*-range values,
and incompatible combinations raise ``ValueError`` naming the fields. An
incompatible or out-of-range *selected recommendation* also fails visibly
rather than being silently applied or silently skipped -- validation is
all-or-nothing, even for a field a user override would replace.

``ResolvedControls`` is factory-gated (pre-M1): only ``resolve()`` constructs
it, via a private keyword-only factory token checked by identity in
``__post_init__`` (an ``InitVar``, never stored on the instance, so
``dataclasses.replace()`` cannot bypass the gate). Direct construction raises
``TypeError``; well-typed constraint violations (bad value types, incoherent
``stale_fields``) raise ``ValueError``. ``stale_fields`` must name known
controls, contain no duplicates, and be a subset of the fields that resolved
to a non-``OMIT`` value. M1 egress must call
``ResolvedControls.validate_against(profile)`` before ``payload_fragment()``:
it re-checks enforced ranges/support, declared incompatibilities and stale
coherence against the current profile, while documentation ranges never
reject and ``UNKNOWN`` support accepts.
"""

import math
from dataclasses import InitVar, dataclass, field, replace
from enum import Enum

__all__ = [
    "CONTROL_NAMES", "LIMIT_NAMES", "CONTROL_RANGES", "REASONING_EFFORT_VALUES",
    "RANGE_SOURCES", "ALLOWLISTED_CARD_FIELDS", "OMIT", "Support", "LimitScope",
    "LimitEntry", "ControlSpec", "ControlValues", "Recommendation",
    "Incompatibility", "ResolvedControls", "ModelProfile", "default_control_spec",
    "resolve", "refresh_profile", "find_conflicts", "parse_model_card",
]

CONTROL_NAMES = ("temperature", "top_p", "top_k", "reasoning_effort")
LIMIT_NAMES = ("context", "max_output", "input")

# Documented default ranges (minimum, maximum); None means unbounded on that
# side. These are documentation/advisory defaults only: they populate the
# documented_* fields of specs built from cards/profiles and are never
# enforced by resolve(). Enforced ranges are a spec's minimum/maximum/
# allowed_values with a provider/profile/model_card range_source. top_k has
# no documented maximum.
CONTROL_RANGES = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "top_k": (0, None),
    "reasoning_effort": (None, None),
}

# Documented vocabulary for reasoning_effort (advisory). Enforced only when a
# profile's ControlSpec lists an allowlist in allowed_values (range_source
# provider/profile/model_card); providers differ, so resolve() otherwise
# requires only a non-empty string.
REASONING_EFFORT_VALUES = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh"})

# Where a ControlSpec's range claim came from. "documentation" specs carry
# documented_* advisory bounds and no enforced bounds; "provider"/"profile"/
# "model_card" specs require at least one enforced bound; "none" carries
# no bounds at all. Enforced bounds require an explicit enforced source;
# enforced-range provenance is never inferred (see ControlSpec).
RANGE_SOURCES = ("none", "documentation", "provider", "profile", "model_card")

# The only structured model-card fields parse_model_card() will read. Every
# other key -- instructions, prompts, quantization labels, prose -- is
# dropped unread and never stored.
ALLOWLISTED_CARD_FIELDS = frozenset({
    "context_window", "max_output", "temperature", "top_p", "top_k",
    "reasoning_effort", "supported_controls", "retrieved_at",
    "temperature_range", "top_p_range", "top_k_range",
    "reasoning_effort_values",
})

_CARD_LIMIT_FIELDS = {"context_window": "context", "max_output": "max_output"}


class _Omit:
    """Singleton sentinel type for OMIT. Identity is the only test."""

    __slots__ = ()

    def __repr__(self):
        return "OMIT"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return "OMIT"


OMIT = _Omit()


class Support(Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class LimitScope(Enum):
    ARCHITECTURE = "architecture"
    DEPLOYMENT = "deployment"
    ACCOUNT = "account"


# Provenance specificity, most specific first. Used ONLY as the deterministic
# tie-break for equal-valued binding limit entries, never as an override
# precedence: the effective value is always the most restrictive known value.
_SCOPE_SPECIFICITY = (LimitScope.ACCOUNT, LimitScope.DEPLOYMENT, LimitScope.ARCHITECTURE)


def _scope_rank(scope):
    return _SCOPE_SPECIFICITY.index(scope)


def _most_restrictive(entries):
    """Binding entry among known entries: minimum value, specificity tie-break."""
    return min(entries, key=lambda e: (e.value, _scope_rank(e.scope)))


def _require_name(value, allowed, what):
    if value not in allowed:
        raise ValueError(f"{what} must be one of {', '.join(allowed)}; got {value!r}.")
    return value


def _coerce_enum(value, enum_type, what):
    if isinstance(value, enum_type):
        return value
    if isinstance(value, str):
        try:
            return enum_type(value)
        except ValueError:
            pass
    raise ValueError(f"{what} must be one of {', '.join(e.value for e in enum_type)}; got {value!r}.")


def _optional_id(value, what):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string or None.")
    return value


def _validate_control_value(name, value):
    """Validate (not range-check) one set control value; return it normalized."""
    if name in ("temperature", "top_p"):
        if type(value) is bool or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number; got {value!r}.")
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite; got {value!r}.")
        return result
    if name == "top_k":
        if type(value) is not int:
            raise ValueError(f"top_k must be an integer; got {value!r}.")
        if value < 0:
            raise ValueError(f"top_k must be at least 0; got {value!r}.")
        return value
    # reasoning_effort
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"reasoning_effort must be a non-empty string; got {value!r}.")
    return value.strip()


def _check_range(spec, value, origin):
    """Enforced range/allowlist/support check for one value against its spec.

    Only the enforced bounds (minimum/maximum/allowed_values) are checked;
    documented_* advisory bounds never reject a value.
    """
    if spec.support is Support.UNSUPPORTED:
        raise ValueError(
            f"{spec.name}: {origin} sets an unsupported control for this "
            f"provider/model (support=unsupported).")
    if spec.allowed_values is not None and value not in spec.allowed_values:
        raise ValueError(
            f"{spec.name}: {origin} value {value!r} is not one of "
            f"{', '.join(spec.allowed_values)}.")
    if spec.minimum is not None and value < spec.minimum:
        raise ValueError(f"{spec.name}: {origin} value {value!r} is below minimum {spec.minimum!r} "
                         f"(range_source={spec.range_source}).")
    if spec.maximum is not None and value > spec.maximum:
        raise ValueError(f"{spec.name}: {origin} value {value!r} exceeds maximum {spec.maximum!r} "
                         f"(range_source={spec.range_source}).")


def _validate_bound(name, label, bound):
    if bound is not None and (type(bound) is bool or not isinstance(bound, (int, float))
                              or not math.isfinite(float(bound))):
        raise ValueError(f"{name}: {label} must be a finite number or None.")


def _normalize_allowed(name, values, label):
    if values is None:
        return None
    allowed = tuple(values)
    if not allowed or any(not isinstance(v, str) or not v for v in allowed) \
            or len(set(allowed)) != len(allowed):
        raise ValueError(f"{name}: {label} must be unique non-empty strings.")
    return allowed


@dataclass(frozen=True)
class LimitEntry:
    """One named limit with provenance. value=None means unknown."""

    name: str
    value: int | None = None
    source: str = "unknown"
    scope: LimitScope = LimitScope.ARCHITECTURE
    model_revision: str | None = None
    retrieved_at: str | None = None
    stale: bool = False

    def __post_init__(self):
        _require_name(self.name, LIMIT_NAMES, "limit name")
        if self.value is not None:
            if type(self.value) is not int or self.value <= 0:
                raise ValueError(f"{self.name}: limit value must be a positive integer or None; got {self.value!r}.")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError(f"{self.name}: limit source must be a non-empty string.")
        object.__setattr__(self, "scope", _coerce_enum(self.scope, LimitScope, f"{self.name} limit scope"))
        object.__setattr__(self, "model_revision", _optional_id(self.model_revision, f"{self.name} model_revision"))
        object.__setattr__(self, "retrieved_at", _optional_id(self.retrieved_at, f"{self.name} retrieved_at"))
        if type(self.stale) is not bool:
            raise ValueError(f"{self.name}: stale must be a boolean.")

    @property
    def known(self):
        """True when a value is present; unknown stays None, never a default."""
        return self.value is not None

    @property
    def present(self):
        return self.known

    def public(self):
        return dict(name=self.name, value=self.value, known=self.known,
                    source=self.source, scope=self.scope.value,
                    model_revision=self.model_revision,
                    retrieved_at=self.retrieved_at, stale=self.stale)


@dataclass(frozen=True)
class ControlSpec:
    """Support and ranges for one sampling control.

    ``minimum``/``maximum``/``allowed_values`` are enforced bounds (checked
    by ``resolve``); ``documented_minimum``/``documented_maximum``/
    ``documented_allowed_values`` are advisory documentation bounds (never
    enforced). ``range_source`` labels the provenance and is validated
    against the bounds present: enforced bounds require an explicit
    ``range_source`` in {provider, profile, model_card} (missing source
    with enforced bounds raises; provenance is not inferred); the enforced
    sources require at least one enforced bound or allowed value;
    ``documentation`` requires documented bounds and no enforced bounds;
    ``none`` requires no enforced or documented bounds. With no bounds
    and no source, ``range_source`` defaults to ``"none"``; documented-only
    bounds with no source default to ``"documentation"``.
    """

    name: str
    support: Support = Support.UNKNOWN
    minimum: float | int | None = None
    maximum: float | int | None = None
    allowed_values: tuple | None = None
    stale: bool = False
    range_source: str | None = None
    documented_minimum: float | int | None = None
    documented_maximum: float | int | None = None
    documented_allowed_values: tuple | None = None

    def __post_init__(self):
        _require_name(self.name, CONTROL_NAMES, "control name")
        object.__setattr__(self, "support", _coerce_enum(self.support, Support, f"{self.name} support"))
        for label, bound in (("minimum", self.minimum), ("maximum", self.maximum),
                             ("documented_minimum", self.documented_minimum),
                             ("documented_maximum", self.documented_maximum)):
            _validate_bound(self.name, label, bound)
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"{self.name}: minimum exceeds maximum.")
        if self.documented_minimum is not None and self.documented_maximum is not None \
                and self.documented_minimum > self.documented_maximum:
            raise ValueError(f"{self.name}: documented_minimum exceeds documented_maximum.")
        object.__setattr__(self, "allowed_values",
                           _normalize_allowed(self.name, self.allowed_values, "allowed_values"))
        object.__setattr__(self, "documented_allowed_values",
                           _normalize_allowed(self.name, self.documented_allowed_values,
                                              "documented_allowed_values"))
        if type(self.stale) is not bool:
            raise ValueError(f"{self.name}: stale must be a boolean.")
        enforced_present = (self.minimum is not None or self.maximum is not None
                            or self.allowed_values is not None)
        documented_present = (self.documented_minimum is not None
                              or self.documented_maximum is not None
                              or self.documented_allowed_values is not None)
        if self.range_source is None:
            if enforced_present:
                raise ValueError(
                    f"{self.name}: enforced bounds (minimum/maximum/allowed_values) "
                    f"require an explicit range_source in provider, profile, "
                    f"model_card; got range_source=None (refusing to infer "
                    f"enforced-range provenance).")
            source = "documentation" if documented_present else "none"
        else:
            if self.range_source not in RANGE_SOURCES:
                raise ValueError(
                    f"{self.name}: range_source must be one of {', '.join(RANGE_SOURCES)}; "
                    f"got {self.range_source!r}.")
            source = self.range_source
            if source in ("provider", "profile", "model_card") and not enforced_present:
                raise ValueError(
                    f"{self.name}: range_source={source} requires at least one "
                    f"enforced bound (minimum/maximum) or allowed_values value.")
        object.__setattr__(self, "range_source", source)
        if source == "documentation" and enforced_present:
            raise ValueError(
                f"{self.name}: enforced bounds cannot claim documentation range_source; "
                f"use provider/profile/model_card for declared enforced ranges "
                f"(documentation bounds belong in documented_* fields).")
        if source == "documentation" and not documented_present:
            raise ValueError(
                f"{self.name}: range_source=documentation requires documented "
                f"bounds (documented_minimum/documented_maximum/"
                f"documented_allowed_values) and no enforced bounds.")
        if source == "none" and (enforced_present or documented_present):
            raise ValueError(
                f"{self.name}: range_source=none cannot carry enforced or documented bounds.")

    def public(self):
        return dict(name=self.name, support=self.support.value,
                    minimum=self.minimum, maximum=self.maximum,
                    allowed_values=(list(self.allowed_values) if self.allowed_values is not None else None),
                    documented_minimum=self.documented_minimum,
                    documented_maximum=self.documented_maximum,
                    documented_allowed_values=(
                        list(self.documented_allowed_values)
                        if self.documented_allowed_values is not None else None),
                    range_source=self.range_source,
                    stale=self.stale)


def default_control_spec(name):
    """UNKNOWN-support spec carrying only documented (advisory) ranges."""
    _require_name(name, CONTROL_NAMES, "control name")
    minimum, maximum = CONTROL_RANGES[name]
    documented_allowed = (
        tuple(sorted(REASONING_EFFORT_VALUES)) if name == "reasoning_effort" else None)
    return ControlSpec(name=name, support=Support.UNKNOWN, range_source="documentation",
                       documented_minimum=minimum, documented_maximum=maximum,
                       documented_allowed_values=documented_allowed)


@dataclass(frozen=True)
class ControlValues:
    """Sampling values; None per field means unset (never a falsy check)."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    reasoning_effort: str | None = None

    def __post_init__(self):
        for name in CONTROL_NAMES:
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _validate_control_value(name, value))

    def present_values(self):
        """Dict of set fields only; 0.0 / 0 survive because the test is `is not None`."""
        return {name: getattr(self, name) for name in CONTROL_NAMES
                if getattr(self, name) is not None}

    def value(self, name):
        _require_name(name, CONTROL_NAMES, "control name")
        return getattr(self, name)

    def with_overlay(self, other):
        """Per-field overlay: other's set values win; unset keeps self (incl. zero)."""
        merged = {}
        for name in CONTROL_NAMES:
            other_value = other.value(name)
            merged[name] = other_value if other_value is not None else self.value(name)
        return ControlValues(**merged)

    def public(self):
        return self.present_values()


@dataclass(frozen=True)
class Recommendation:
    """A publisher recommendation (not selected until passed to resolve)."""

    values: ControlValues = field(default_factory=ControlValues)
    publisher_id: str | None = None
    repo_id: str | None = None
    revision: str | None = None
    stale: bool = False

    def __post_init__(self):
        if not isinstance(self.values, ControlValues):
            raise TypeError("recommendation values must be ControlValues.")
        for label in ("publisher_id", "repo_id", "revision"):
            object.__setattr__(self, label,
                               _optional_id(getattr(self, label), f"recommendation {label}"))
        if type(self.stale) is not bool:
            raise ValueError("recommendation stale must be a boolean.")

    def public(self):
        return dict(publisher_id=self.publisher_id, repo_id=self.repo_id,
                    revision=self.revision, stale=self.stale,
                    values=self.values.public())


@dataclass(frozen=True)
class Incompatibility:
    """Descriptor: the named controls must not all be present together."""

    controls: tuple
    reason: str = ""

    def __post_init__(self):
        controls = tuple(self.controls)
        if len(controls) < 2 or len(set(controls)) != len(controls):
            raise ValueError("incompatibility controls must name at least two distinct controls.")
        for name in controls:
            _require_name(name, CONTROL_NAMES, "incompatibility control")
        if not isinstance(self.reason, str):
            raise ValueError("incompatibility reason must be a string.")
        object.__setattr__(self, "controls", controls)

    def fields_label(self):
        return "/".join(self.controls)

    def public(self):
        return dict(controls=list(self.controls), reason=self.reason)


# Private factory token: only resolve() in this module constructs
# ResolvedControls. Checked by identity in __post_init__ and passed as a
# keyword-only InitVar, so it is never stored on instances (copies/pickles
# of legitimately resolved values still work) and dataclasses.replace()
# -- which forwards only real fields -- cannot smuggle it through.
_RESOLVED_CONTROLS_TOKEN = object()


def _validate_stale_fields(stale_fields, values):
    """Validate stale_fields against resolved `values`; return normalized tuple.

    Entries must be known control names, must not repeat (duplicates are
    rejected, never silently deduped -- checked before any set conversion),
    and every named field must have resolved to a non-OMIT value (identity
    test, so 0.0/0 count as resolved). Shared by ResolvedControls
    construction and validate_against().
    """
    if isinstance(stale_fields, (str, bytes)):
        raise ValueError("stale_fields must be a tuple of control names.")
    try:
        entries = tuple(stale_fields)
    except TypeError:
        raise ValueError("stale_fields must be a tuple of control names.") from None
    for name in entries:
        _require_name(name, CONTROL_NAMES, "stale_fields entry")
    duplicates = [name for name in CONTROL_NAMES if entries.count(name) > 1]
    if duplicates:
        raise ValueError(
            f"stale_fields must not contain duplicates; duplicate stale "
            f"field(s): {', '.join(duplicates)}.")
    incoherent = [name for name in CONTROL_NAMES
                  if name in entries and values[name] is OMIT]
    if incoherent:
        raise ValueError(
            "stale_fields must be a subset of fields that resolved to a "
            f"non-OMIT value; stale field(s) {', '.join(incoherent)} "
            "resolved to OMIT.")
    return tuple(name for name in CONTROL_NAMES if name in entries)


@dataclass(frozen=True)
class ResolvedControls:
    """Resolved sampling values; unset controls are the OMIT sentinel.

    ``stale_fields`` qualifies fields that resolved from a stale spec or a
    stale selected recommendation (see module docstring). It is provenance
    metadata: ``public()`` surfaces it, ``payload_fragment()`` never does.

    Construction is restricted to ``resolve()`` (pre-M1 gate): the
    keyword-only ``_factory_token`` InitVar must be this module's private
    token (identity-checked in ``__post_init__``). Direct construction --
    including via ``dataclasses.replace()`` -- raises ``TypeError``; bad
    value types and incoherent ``stale_fields`` raise ``ValueError``.
    Callers about to emit a payload must first run
    ``validate_against(profile)``.
    """

    temperature: object = OMIT
    top_p: object = OMIT
    top_k: object = OMIT
    reasoning_effort: object = OMIT
    stale_fields: tuple = ()
    _factory_token: InitVar[object] = field(default=None, kw_only=True)

    def __post_init__(self, _factory_token=None):
        values = {}
        for name in CONTROL_NAMES:
            value = getattr(self, name)
            if value is not OMIT:
                value = _validate_control_value(name, value)
                object.__setattr__(self, name, value)
            values[name] = value
        object.__setattr__(self, "stale_fields",
                           _validate_stale_fields(self.stale_fields, values))
        if _factory_token is not _RESOLVED_CONTROLS_TOKEN:
            raise TypeError(
                "ResolvedControls cannot be constructed directly; use resolve()")

    @property
    def stale(self):
        """True when any resolved field carries a stale qualification."""
        return bool(self.stale_fields)

    def value(self, name):
        _require_name(name, CONTROL_NAMES, "control name")
        return getattr(self, name)

    def is_omitted(self, name):
        return self.value(name) is OMIT

    def validate_against(self, profile):
        """Re-validate these resolved values against `profile` (egress gate).

        Rejects (``ValueError`` naming the field) values outside the
        profile's DECLARED ENFORCED ranges/allowlist, present controls the
        profile marks UNSUPPORTED, and declared incompatible combinations;
        documentation ranges never reject and UNKNOWN support accepts.
        ``stale_fields`` coherence is re-checked too, since unpickling or
        ``object.__setattr__`` tampering can bypass ``__post_init__``.
        Range/support enforcement at resolution time remains ``resolve()``'s
        job; this is the shared check M1 egress runs before emitting
        ``payload_fragment()`` against the current profile. Returns None.
        """
        if not isinstance(profile, ModelProfile):
            raise TypeError("validate_against requires a ModelProfile.")
        values = {name: getattr(self, name) for name in CONTROL_NAMES}
        _validate_stale_fields(self.stale_fields, values)
        for name in CONTROL_NAMES:
            value = values[name]
            if value is OMIT:
                continue
            _validate_control_value(name, value)
            _check_range(profile.control(name), value, "resolved controls")
        for item in profile.incompatibilities:
            if all(values[name] is not OMIT for name in item.controls):
                detail = f": {item.reason}" if item.reason else ""
                raise ValueError(
                    f"{item.fields_label()}: incompatible combination of controls{detail}.")
        return None

    def payload_fragment(self):
        """Provider payload fragment; OMIT controls are absent keys (no metadata)."""
        return {name: getattr(self, name) for name in CONTROL_NAMES
                if getattr(self, name) is not OMIT}

    def public(self):
        """Provenance-inclusive serialization: payload values plus stale_fields."""
        out = self.payload_fragment()
        out["stale_fields"] = list(self.stale_fields)
        return out


def _coerce_values(obj, what):
    """Normalize None/ControlValues/Mapping/Recommendation to ControlValues."""
    if obj is None:
        return ControlValues()
    if isinstance(obj, ControlValues):
        return obj
    if isinstance(obj, Recommendation):
        return obj.values
    if isinstance(obj, dict):
        unknown = sorted(set(obj) - set(CONTROL_NAMES))
        if unknown:
            raise ValueError(f"{what}: unknown control(s) {', '.join(unknown)}; "
                             f"expected subset of {', '.join(CONTROL_NAMES)}.")
        return ControlValues(**{k: v for k, v in obj.items() if v is not None})
    raise TypeError(f"{what} must be None, ControlValues, Recommendation, or a dict of control values.")


@dataclass(frozen=True)
class ModelProfile:
    """Identity, limits, control support, defaults and recommendations.

    ``provider_defaults`` (server-side defaults, informational only) and
    ``recommendation`` (publisher recommendation, applied only when the user
    selects it via ``resolve``) are deliberately separate fields.
    ``manual_overrides`` holds user settings preserved across ``refresh_profile``.
    """

    provider: str
    model: str
    deployment_route: str | None = None
    api_surface: str | None = None
    revision: str | None = None
    limits: tuple = ()
    controls: tuple = ()
    provider_defaults: ControlValues = field(default_factory=ControlValues)
    recommendation: Recommendation | None = None
    incompatibilities: tuple = ()
    manual_overrides: ControlValues = field(default_factory=ControlValues)
    source: str | None = None

    def __post_init__(self):
        for label in ("provider", "model"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"profile {label} must be a non-empty string.")
        for label in ("deployment_route", "api_surface", "revision", "source"):
            object.__setattr__(self, label, _optional_id(getattr(self, label), f"profile {label}"))
        limits = tuple(self.limits)
        seen = set()
        for entry in limits:
            if not isinstance(entry, LimitEntry):
                raise TypeError("profile limits must be LimitEntry values.")
            key = (entry.name, entry.scope)
            if key in seen:
                raise ValueError(
                    f"{entry.name} ({entry.scope.value}): conflicting duplicate limit entries "
                    f"for the same name and scope.")
            seen.add(key)
        object.__setattr__(self, "limits", limits)
        controls = tuple(self.controls)
        seen_names = set()
        for spec in controls:
            if not isinstance(spec, ControlSpec):
                raise TypeError("profile controls must be ControlSpec values.")
            if spec.name in seen_names:
                raise ValueError(f"{spec.name}: conflicting duplicate control specs.")
            seen_names.add(spec.name)
        object.__setattr__(self, "controls", controls)
        if not isinstance(self.provider_defaults, ControlValues):
            raise TypeError("provider_defaults must be ControlValues.")
        if not isinstance(self.manual_overrides, ControlValues):
            raise TypeError("manual_overrides must be ControlValues.")
        if self.recommendation is not None and not isinstance(self.recommendation, Recommendation):
            raise TypeError("recommendation must be a Recommendation or None.")
        incompatibilities = tuple(self.incompatibilities)
        for item in incompatibilities:
            if not isinstance(item, Incompatibility):
                raise TypeError("incompatibilities must be Incompatibility values.")
        object.__setattr__(self, "incompatibilities", incompatibilities)

    @property
    def stale(self):
        return (any(entry.stale for entry in self.limits)
                or any(s.stale for s in self.controls)
                or (self.recommendation.stale if self.recommendation is not None else False))

    def limit(self, name, *, scope=None):
        """Limit entry for name.

        With an explicit ``scope``: that scope's entry (including a
        ``None``-valued entry) or ``None`` when the scope has no entry.
        Without a scope: the binding effective entry (most restrictive known
        across scopes), or ``None`` when no known entry exists. For
        ``"input"`` only explicit ``input`` entries count (see
        ``effective_limit_entry``); no entry is derived from
        context/max_output.
        """
        _require_name(name, LIMIT_NAMES, "limit name")
        entries = [e for e in self.limits if e.name == name]
        if scope is not None:
            wanted = _coerce_enum(scope, LimitScope, f"{name} limit scope")
            return next((e for e in entries if e.scope is wanted), None)
        return self.effective_limit_entry(name)

    def effective_limit_entry(self, name):
        """Binding limit entry: most restrictive KNOWN entry, or None.

        Unknown (``None``) only when no known entry exists. This applies
        uniformly to context, max_output and input: for ``"input"`` the
        binding entry is the most restrictive known *explicit* ``input``
        entry across architecture/deployment/account scopes, or ``None``
        when no known explicit entry exists. No input ceiling is derived
        from context/max_output, and inconsistent context/max_output
        metadata does not raise here.
        """
        _require_name(name, LIMIT_NAMES, "limit name")
        entries = [e for e in self.limits if e.name == name and e.known]
        return _most_restrictive(entries) if entries else None

    def input_ceiling_entry(self):
        """Binding explicit input-ceiling entry, or None if unknown.

        Only explicit ``LimitEntry(name="input")`` entries count; this
        never returns a context/max_output-derived entry.
        """
        return self.effective_limit_entry("input")

    def input_ceiling(self):
        """Effective hard input ceiling, or None when unknown.

        Distinct from any harness ``Budget.target``: this is the model-side
        ceiling from explicit ``input`` entries only. It never derives
        ``context - max_output`` (``max_output`` capability is not the
        per-request output allowance) and never raises merely because
        context/max_output are inconsistent.
        """
        entry = self.effective_limit_entry("input")
        return entry.value if entry is not None else None

    def limit_value(self, name):
        """Effective limit value, or None when unknown (never a default).

        For ``"input"`` this is ``input_ceiling()`` (explicit entries only).
        """
        entry = self.effective_limit_entry(name)
        return entry.value if entry is not None else None

    def control(self, name):
        """Explicit spec for name, else the UNKNOWN documented-range default."""
        _require_name(name, CONTROL_NAMES, "control name")
        return next((s for s in self.controls if s.name == name), None) or default_control_spec(name)

    def with_manual_overrides(self, overrides):
        return replace(self, manual_overrides=_coerce_values(overrides, "manual_overrides"))

    def public(self):
        """Serialization without credentials or raw card text (none are stored).

        Includes ``effective_limits``: the binding entry per limit name (or
        ``None``), whose ``input`` entry is the binding *explicit* entry
        (or ``None`` when no known explicit entry exists). Computing it
        never derives an input ceiling from context/max_output and never
        raises merely because those values are inconsistent.
        """
        return dict(
            provider=self.provider, model=self.model,
            deployment_route=self.deployment_route, api_surface=self.api_surface,
            revision=self.revision, source=self.source, stale=self.stale,
            limits=[e.public() for e in self.limits],
            effective_limits={
                name: (entry.public() if entry is not None else None)
                for name in LIMIT_NAMES
                for entry in (self.effective_limit_entry(name),)
            },
            controls=[s.public() for s in self.controls],
            provider_defaults=self.provider_defaults.public(),
            recommendation=(self.recommendation.public() if self.recommendation is not None else None),
            manual_overrides=self.manual_overrides.public(),
            incompatibilities=[i.public() for i in self.incompatibilities],
        )


def find_conflicts(profile_a, profile_b):
    """Field labels where two profiles disagree (identity, scope limits, support).

    Limit conflicts are compared scope-by-scope at the entry level
    (``limit:<name>:<scope>`` when both profiles carry an entry for that
    name+scope and the values differ, including known-vs-unknown), not only
    via effective values -- so entries that disagree behind the same
    effective ceiling still surface.
    """
    conflicts = []
    for label in ("provider", "model", "deployment_route", "api_surface", "revision"):
        if getattr(profile_a, label) != getattr(profile_b, label):
            conflicts.append(label)
    for name in LIMIT_NAMES:
        for scope in LimitScope:
            entry_a = profile_a.limit(name, scope=scope)
            entry_b = profile_b.limit(name, scope=scope)
            if entry_a is not None and entry_b is not None and entry_a.value != entry_b.value:
                conflicts.append(f"limit:{name}:{scope.value}")
    for name in CONTROL_NAMES:
        if profile_a.control(name).support is not profile_b.control(name).support:
            conflicts.append(f"control:{name}:support")
    return tuple(conflicts)


def resolve(profile, overrides=None, selected_recommendation=None):
    """Pure resolution: override -> selected recommendation -> OMIT.

    Overrides may be None, ControlValues, a Recommendation's values, or a
    dict (None values mean unset). Explicit overrides overlay the profile's
    preserved ``manual_overrides`` per field. ``selected_recommendation``
    accepts the same shapes plus Recommendation. Both sources are validated
    all-or-nothing against enforced ranges/support -- an invalid selected
    recommendation fails visibly even when a user override replaces that
    field. Incompatible final combinations raise ValueError naming fields.
    The result carries ``stale_fields`` (see module docstring); callers must
    surface it before applying values.
    """
    if not isinstance(profile, ModelProfile):
        raise TypeError("resolve requires a ModelProfile.")
    effective_overrides = profile.manual_overrides.with_overlay(
        _coerce_values(overrides, "overrides"))
    recommendation_values = _coerce_values(selected_recommendation, "selected_recommendation")
    recommendation_stale = (selected_recommendation.stale
                            if isinstance(selected_recommendation, Recommendation) else False)

    for origin, values in (("user override", effective_overrides),
                           ("selected recommendation", recommendation_values)):
        for name in CONTROL_NAMES:
            value = values.value(name)
            if value is not None:
                _check_range(profile.control(name), value, origin)

    resolved = {}
    stale_fields = []
    for name in CONTROL_NAMES:
        override_value = effective_overrides.value(name)
        if override_value is not None:
            value = override_value
            from_recommendation = False
        else:
            value = recommendation_values.value(name)
            from_recommendation = value is not None
        resolved[name] = OMIT if value is None else value
        if value is not None and (
                profile.control(name).stale
                or (from_recommendation and recommendation_stale)):
            stale_fields.append(name)

    # Final combinations are re-checked by the shared egress validator;
    # the per-source checks above already passed, so this only surfaces
    # declared incompatibilities (and guards the factory invariant).
    resolved_controls = ResolvedControls(
        _factory_token=_RESOLVED_CONTROLS_TOKEN,
        **resolved, stale_fields=tuple(stale_fields))
    resolved_controls.validate_against(profile)
    return resolved_controls


def refresh_profile(current, refreshed, manual_overrides=None):
    """New profile from ``refreshed`` metadata, preserving manual settings.

    Refuses identity-mismatched refreshes (via ``find_conflicts``):
    provider/model must agree, and deployment_route/api_surface must agree
    when both sides know them. A revision change alone may refresh, as may
    limit/control metadata changes (that is the point of refreshing).
    Preserved settings are ``current.manual_overrides`` overlaid by the
    explicit ``manual_overrides`` argument (per field, set values win;
    zero values are set). The refreshed profile's own manual overrides are
    replaced by the preserved ones.
    """
    if not isinstance(current, ModelProfile) or not isinstance(refreshed, ModelProfile):
        raise TypeError("refresh_profile requires two ModelProfile values.")
    all_conflicts = find_conflicts(current, refreshed)
    identity_conflicts = [label for label in ("provider", "model") if label in all_conflicts]
    for label in ("deployment_route", "api_surface"):
        value_a, value_b = getattr(current, label), getattr(refreshed, label)
        if value_a is not None and value_b is not None and value_a != value_b:
            identity_conflicts.append(label)
    if identity_conflicts:
        raise ValueError(
            f"refresh_profile: identity mismatch, conflicting field(s): "
            f"{', '.join(identity_conflicts)} (refusing to refresh across identities).")
    preserved = current.manual_overrides.with_overlay(
        _coerce_values(manual_overrides, "manual_overrides"))
    return replace(refreshed, manual_overrides=preserved)


def _card_numeric_range(control_name, value):
    field_name = f"{control_name}_range"
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field_name} must be a [minimum, maximum] pair; got {value!r}.")
    minimum, maximum = value
    for bound in (minimum, maximum):
        if bound is None:
            continue
        if control_name == "top_k":
            if type(bound) is not int or bound < 0:
                raise ValueError(f"{field_name} bounds must be non-negative integers or None; got {value!r}.")
        elif type(bound) is bool or not isinstance(bound, (int, float)) \
                or not math.isfinite(float(bound)):
            raise ValueError(f"{field_name} bounds must be finite numbers or None; got {value!r}.")
    if minimum is None and maximum is None:
        raise ValueError(
            f"{field_name} must supply at least one non-None bound; got {value!r}.")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(f"{field_name} minimum exceeds maximum.")
    if control_name != "top_k":
        minimum = float(minimum) if minimum is not None else None
        maximum = float(maximum) if maximum is not None else None
    return minimum, maximum


def _card_reasoning_values(value):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(
            f"reasoning_effort_values must be a non-empty list of values; got {value!r}.")
    cleaned = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"reasoning_effort_values entries must be non-empty strings; got {value!r}.")
        cleaned.append(item.strip())
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"reasoning_effort_values entries must be unique; got {value!r}.")
    return tuple(cleaned)


def parse_model_card(fields, *, provider, model, publisher_id, repo_id, revision,
                     retrieved_at=None, api_surface=None, deployment_route=None):
    """Build a profile from an allowlisted structured-fields dict only.

    Allowlist by construction: only keys in ``ALLOWLISTED_CARD_FIELDS`` that
    are present are ever read (collected into ``present`` up front); every
    other key -- instructions, prompts, quantization labels, any prose -- is
    dropped unread and never stored, executed or followed. Explicit
    publisher_id/repo_id/revision are required; a local quantization is
    never guessed to equal an upstream card. Sampling fields become the
    publisher ``recommendation`` (not selected, not a provider default);
    ``supported_controls`` becomes SUPPORTED specs carrying documented
    advisory ranges with NO enforced bounds, unless the card explicitly
    declares ``<control>_range`` / ``reasoning_effort_values`` fields, which
    become enforced bounds with ``range_source="model_card"`` (declaring a
    range field also marks that control supported; a numeric range field
    must supply at least one non-None bound -- ``[None, None]`` is
    rejected -- and reasoning values must be non-empty). Supported-only
    cards therefore bake in no ENFORCED control ranges or reasoning
    vocabulary (advisory ``documented_*`` fields may still carry the
    generic documentation ranges).
    """
    if not isinstance(fields, dict):
        raise ValueError("model card fields must be a structured dict of allowlisted fields.")
    # Allowlist by construction: iterate only allowlisted keys present.
    present = {key: fields[key] for key in ALLOWLISTED_CARD_FIELDS if key in fields}
    for label, value in (("provider", provider), ("model", model),
                         ("publisher_id", publisher_id), ("repo_id", repo_id),
                         ("revision", revision)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"model card parsing requires an explicit {label}.")
    retrieved_at = _optional_id(retrieved_at, "retrieved_at")
    if retrieved_at is None and "retrieved_at" in present:
        retrieved_at = _optional_id(present["retrieved_at"], "retrieved_at")

    limits = []
    for card_field, limit_name in _CARD_LIMIT_FIELDS.items():
        if card_field in present:
            limits.append(LimitEntry(
                name=limit_name, value=present[card_field], source="model_card",
                scope=LimitScope.ARCHITECTURE, model_revision=revision,
                retrieved_at=retrieved_at))

    supported_names = set()
    if "supported_controls" in present:
        supported = present["supported_controls"]
        if not isinstance(supported, (list, tuple)):
            raise ValueError("supported_controls must be a list of control names.")
        for name in supported:
            _require_name(name, CONTROL_NAMES, "supported_controls entry")
            supported_names.add(name)

    explicit_ranges = {}
    for name in ("temperature", "top_p", "top_k"):
        range_field = f"{name}_range"
        if range_field in present:
            explicit_ranges[name] = _card_numeric_range(name, present[range_field])
            supported_names.add(name)
    explicit_reasoning = None
    if "reasoning_effort_values" in present:
        explicit_reasoning = _card_reasoning_values(present["reasoning_effort_values"])
        supported_names.add("reasoning_effort")

    specs = {}
    for name in CONTROL_NAMES:
        if name not in supported_names:
            continue
        documented_minimum, documented_maximum = CONTROL_RANGES[name]
        documented_allowed = (
            tuple(sorted(REASONING_EFFORT_VALUES)) if name == "reasoning_effort" else None)
        if name == "reasoning_effort" and explicit_reasoning is not None:
            specs[name] = ControlSpec(
                name=name, support=Support.SUPPORTED, allowed_values=explicit_reasoning,
                range_source="model_card", documented_allowed_values=documented_allowed)
        elif name in explicit_ranges:
            range_minimum, range_maximum = explicit_ranges[name]
            specs[name] = ControlSpec(
                name=name, support=Support.SUPPORTED,
                minimum=range_minimum, maximum=range_maximum,
                range_source="model_card",
                documented_minimum=documented_minimum,
                documented_maximum=documented_maximum,
                documented_allowed_values=documented_allowed)
        else:
            specs[name] = ControlSpec(
                name=name, support=Support.SUPPORTED, range_source="documentation",
                documented_minimum=documented_minimum,
                documented_maximum=documented_maximum,
                documented_allowed_values=documented_allowed)

    card_values = {}
    for name in CONTROL_NAMES:
        if name in present and present[name] is not None:
            card_values[name] = present[name]
    recommendation = None
    if card_values:
        recommendation = Recommendation(
            values=ControlValues(**card_values), publisher_id=publisher_id,
            repo_id=repo_id, revision=revision)

    return ModelProfile(
        provider=provider, model=model, deployment_route=deployment_route,
        api_surface=api_surface, revision=revision, limits=tuple(limits),
        controls=tuple(specs[name] for name in CONTROL_NAMES if name in specs),
        recommendation=recommendation, source="model_card")
