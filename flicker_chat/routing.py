"""Per-browser hosted API-key pools. No persistent credentials or automatic retries."""

import math
import re
import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction

from . import providers
from .budget import Budget
from .settings import Connection, EFFORT_LEVELS, KEY_NAMES, effort_choices

_HOSTED = frozenset(KEY_NAMES) - {"local"}
_FIELDS = {"provider", "model", "api_key", "context", "max_output", "target", "token_limit"}

SHAPES = ("long", "code", "math", "correction")
PREFERENCE_FLOOR = Fraction(98, 100)


def shape(db, thread, text):
    """Coarse local signals, never an assertion of model capability."""
    if not isinstance(text, str):
        raise ValueError("Expected a text message.")
    text = text.strip()[:100000]
    flags = []
    if len(text) >= 1200:
        flags.append("long")
    if re.search(r"```|\b(?:code|function|debug|python|javascript|sql)\b", text, re.I):
        flags.append("code")
    if re.search(r"\b(?:math|equation|calculate|proof|algebra)\b|[0-9]\s*[+*/=]\s*[0-9]", text, re.I):
        flags.append("math")
    recent = bool(thread and db.execute(
        "SELECT 1 FROM supersessions s JOIN turns t ON t.thread=s.thread AND t.id=s.newer_id "
        "WHERE s.thread=? AND t.seq >= coalesce((SELECT max(seq)-2 FROM turns WHERE thread=?), 0) LIMIT 1",
        (thread, thread)).fetchone())
    if recent or re.search(r"\b(?:correct(?:ion)?|actually|instead|mistake|wrong)\b", text, re.I):
        flags.append("correction")
    return flags or ["general"]


def preference_scores(pool, data, flags):
    """Validate bounded browser-local preferences; only enabled by explicit opt-in."""
    if data is None:
        return None
    if not isinstance(data, list) or len(data) != len(pool.routes):
        raise ValueError("Invalid adaptive preferences.")
    scores = []
    for entry in data:
        if not isinstance(entry, dict) or set(entry) != {"strengths", "outcomes"}:
            raise ValueError("Invalid adaptive preferences.")
        strengths, outcomes = entry["strengths"], entry["outcomes"]
        if (not isinstance(strengths, dict) or not isinstance(outcomes, dict) or
            set(strengths) != set(SHAPES) | {"general"} or set(outcomes) != set(SHAPES) | {"general"} or
            any(type(v) is not int or not 0 <= v <= 2 for v in strengths.values()) or
            any(type(v) is not int or not -10 <= v <= 10 for v in outcomes.values())):
            raise ValueError("Invalid adaptive preferences.")
        scores.append((sum(strengths[f] for f in flags), sum(outcomes[f] for f in flags)))
    return scores


def _with_effort(config, effort, revision):
    controls = replace(config.controls, reasoning_effort=effort or None)
    return replace(config, controls=controls, revision=revision)


def select(config, data):
    """Return a fresh revision. The caller holds the settings writer."""
    if config.pool is not None:
        return config.pool.select(data)
    effort = data.get("effort")
    if (data.get("mode") != "single" or data.get("index") is not None or
            not effort_choices(config) or effort not in ("", *effort_choices(config))):
        raise ValueError("Select an available reasoning effort for the current model.")
    return _with_effort(config, effort, secrets.token_hex(16))


@dataclass
class Window:
    remaining: int
    limit: int | None
    until: float


@dataclass
class KeyUsage:
    """Models using the same provider credential share a single allowance."""

    key_index: int
    token_limit: int
    used: int = 0
    held: int = 0
    blocked: bool = False
    retry_at: float = 0
    windows: dict = field(default_factory=dict)

    def snapshot(self, route, now):
        windows = {k: v for k, v in self.windows.items() if v.until > now}
        left = self.token_limit - self.used - self.held
        until = self.retry_at
        headroom = Fraction(left, self.token_limit)
        factors = {"session": headroom}
        for resource, window in windows.items():
            if window.remaining < (route.reserve if resource == "tokens" else 1):
                until = max(until, window.until)
            if window.limit:
                factors[resource] = Fraction(window.remaining, window.limit)
                headroom = min(headroom, factors[resource])
        status = ("blocked" if self.blocked else "budget" if left < route.reserve
                  else "cooldown" if until > now else "ready")
        info = dict(provider=route.config.provider, model=route.config.model, **route.config.budget.public(),
                    enabled=route.enabled, key_index=self.key_index, effort_choices=effort_choices(route.config),
                    token_limit=self.token_limit, used_tokens=self.used, held_tokens=self.held,
                    reserve_tokens=route.reserve, status=status, wait_seconds=max(0, math.ceil(until-now)))
        info["score"] = {"numerator": headroom.numerator, "denominator": headroom.denominator}
        info["limiting"] = [name for name, value in factors.items() if value == headroom]
        for resource in ("tokens", "requests"):
            window = windows.get(resource)
            info["remaining_" + resource] = window.remaining if window else None
            info["rate_limit_" + resource] = window.limit if window else None
            info["expires_" + resource + "_seconds"] = max(0, math.ceil(window.until - now)) if window else None
        return info, headroom

    def account(self, route, meta, now):
        status = meta.get("http_status")
        total = meta.get("total_tokens")
        if type(total) is int and total > 0:
            self.used += total
        elif status not in (401, 402, 403, 429):
            # Unknown consumption is never reported as zero. Keep a separate
            # reservation even for transport failures or rejected local commits.
            self.held += max(route.reserve, (meta.get("input_tokens") or 0) +
                             max(route.config.budget.max_output, meta.get("output_tokens") or 0))
        if status in (401, 402, 403):
            self.blocked = True
        retry = meta.get("retry_after_seconds")
        if retry is None and status == 429:
            resets = [meta["reset_" + resource + "_seconds"] for resource in ("tokens", "requests")
                      if meta.get("remaining_" + resource) == 0 and "reset_" + resource + "_seconds" in meta]
            retry = max(resets, default=60)
        if retry is not None:
            self.retry_at = now + max(1, retry)
        for resource in ("tokens", "requests"):
            remaining = meta.get("remaining_" + resource)
            if remaining is not None:
                seconds = meta.get("reset_" + resource + "_seconds", retry if retry is not None else 60)
                self.windows[resource] = Window(remaining, meta.get(resource[:-1] + "_limit"),
                                                now + max(1, seconds))
            elif resource in self.windows:
                previous = self.windows[resource]
                delta = 1 if resource == "requests" else total or route.reserve
                previous.remaining = max(0, previous.remaining - delta)


@dataclass(frozen=True)
class Route:
    config: Connection = field(repr=False)
    usage: KeyUsage
    enabled: bool

    @property
    def reserve(self):
        # Unknown-context budgets are in bytes. Reserve one token per byte
        # for admission only. Provider tokenization and billing can differ.
        return self.config.budget.limit + self.config.budget.max_output


def configure(data):
    mode = data.get("mode")
    choices = data.get("routes")
    if data.get("authorized") is not True:
        raise ValueError("Confirm sharing with every selected destination before enabling routing.")
    if mode not in ("adaptive", "round_robin") or not isinstance(choices, list) or not 2 <= len(choices) <= 6:
        raise ValueError("Choose a routing mode and two to six models.")
    routes = []
    keys = {}
    for choice in choices:
        if not isinstance(choice, dict) or set(choice) - {"enabled"} != _FIELDS:
            raise ValueError("Each route needs its own provider, model, API key and limits.")
        name = choice["provider"]
        if not isinstance(name, str) or name not in _HOSTED:
            raise ValueError("Only hosted API-key providers can join a routing pool.")
        if any(type(choice[key]) is not int or not 0 <= choice[key] <= 10_000_000
               for key in ("context", "target", "max_output")):
            raise ValueError("Use whole numbers up to 10,000,000 for model limits.")
        budget = Budget(choice["context"], choice["max_output"], choice["target"])
        config = Connection(name, choice["model"], budget=budget, key=choice["api_key"])
        providers.check_chat_transport(name, config.port)
        if len(config.key) < 8:
            raise ValueError("Use API keys of at least eight characters.")
        usage = keys.setdefault(config.key, KeyUsage(len(routes), choice["token_limit"]))
        route = Route(config, usage, choice.get("enabled", True))
        if type(route.enabled) is not bool:
            raise ValueError("Choose whether each model participates in automatic routing.")
        limit = choice["token_limit"]
        if type(limit) is not int or not route.reserve <= limit <= 10**12:
            raise ValueError(f"Set the session token budget between {route.reserve:,} and 1,000,000,000,000.")
        if any(r.usage is usage and (r.config.provider != name or r.config.model == config.model
                                    or limit != usage.token_limit) for r in routes):
            raise ValueError("Reuse a key only for different models at one provider with the same session budget.")
        routes.append(route)
    if not any(r.enabled for r in routes):
        raise ValueError("Select at least one model for automatic routing.")
    latency_tiebreak = data.get("latency_tiebreak", False)
    if type(latency_tiebreak) is not bool:
        raise ValueError("Choose whether to use observed latency for ties.")
    pool = Pool(mode, routes, latency_tiebreak=latency_tiebreak)
    for route in routes:
        pool.check_text(route.config.model)
    return Connection(pool=pool)


class Pool:
    """A single in-flight send pins the displayed destination through settlement."""

    def __init__(self, mode, routes, *, manual_index=None, effort="", cursor=0, lock=None,
                 latency_tiebreak=False, timings=None):
        self.mode = mode
        self.routes = routes
        self.manual_index = manual_index
        self.effort = effort
        self.cursor = cursor
        self.active = None
        self.latency_tiebreak = latency_tiebreak
        # Separate observations per model, including models sharing one key.
        self.timings = timings if timings is not None else [[0, 0] for _ in routes]
        # Old state reads can finish after a revision change. They still
        # reference the same per-key counters and rate windows.
        self.lock = lock if lock is not None else threading.Lock()

    def check_text(self, text):
        if any(route.config.key in text for route in self.routes):
            raise ValueError("A routing credential appeared in text or a model ID. Remove it before continuing.")

    def _included(self, index):
        return index == self.manual_index if self.mode == "manual" else self.routes[index].enabled

    def _choices(self):
        members = [effort_choices(r.config) for i, r in enumerate(self.routes) if self._included(i)]
        return [level for level in EFFORT_LEVELS if all(level in values for values in members)]

    def select(self, data):
        mode, index, effort = data.get("mode"), data.get("index"), data.get("effort")
        if mode == "manual":
            if type(index) is not int or not 0 <= index < len(self.routes):
                raise ValueError("Choose a configured model.")
        elif mode not in ("adaptive", "round_robin") or index is not None:
            raise ValueError("Choose Adaptive, Round robin or a specific model.")
        with self.lock:
            if self.active is not None:
                raise ValueError("Wait for the current send to finish before changing models.")
            updated = Pool(mode, self.routes, manual_index=index, effort=effort, cursor=self.cursor, lock=self.lock,
                           latency_tiebreak=self.latency_tiebreak, timings=self.timings)
            if effort not in ("", *updated._choices()):
                raise ValueError("Choose a reasoning effort shared by the selected models.")
            return Connection(pool=updated)

    def members(self, enabled):
        if (not isinstance(enabled, list) or len(enabled) != len(self.routes)
                or not all(type(flag) is bool for flag in enabled) or not any(enabled)):
            raise ValueError("Select at least one model for automatic routing.")
        with self.lock:
            if self.active is not None:
                raise ValueError("Wait for the current send to finish before editing the pool.")
            routes = [replace(r, enabled=flag) for r, flag in zip(self.routes, enabled)]
            return Connection(pool=Pool(self.mode, routes, manual_index=self.manual_index,
                                        cursor=self.cursor, lock=self.lock, latency_tiebreak=self.latency_tiebreak,
                                        timings=self.timings))

    def _view(self, preferences=None):
        now = time.monotonic()
        states = [route.usage.snapshot(route, now) for route in self.routes]
        eligible = []
        for offset in range(len(states)):
            index = (self.cursor + offset) % len(states)
            info, score = states[index]
            if self.active is not None and info["status"] == "ready":
                info["status"] = "busy"
            if info["status"] == "ready" and self._included(index):
                eligible.append(index)
        for i, (info, _) in enumerate(states):
            count, total_ns = self.timings[i]
            info["latency_samples"] = count
            info["latency_mean_ms"] = total_ns / count / 1_000_000 if count else None
        if not eligible:
            index, reason = None, "No included route is ready."
        elif self.mode == "manual":
            index, reason = eligible[0], "Manually selected route."
        elif self.mode == "round_robin":
            index, reason = eligible[0], "First ready route in round-robin order."
        else:
            best = max(states[i][1] for i in eligible)
            contenders = eligible
            if preferences is not None:
                comparable = [i for i in eligible if states[i][1] >= best * PREFERENCE_FLOOR]
                highest = max(preferences[i] for i in comparable)
                contenders = [i for i in comparable if preferences[i] == highest]
            # Even when opted in, equal preferences preserve exact headroom order.
            remaining = max(states[i][1] for i in contenders)
            tied = [i for i in contenders if states[i][1] == remaining]
            index = tied[0]
            if len(tied) == 1:
                reason = "Highest exact remaining headroom."
            elif self.latency_tiebreak and all(self.timings[i][0] >= 3 for i in tied):
                index = min(tied, key=lambda i: Fraction(self.timings[i][1], self.timings[i][0]))
                fastest = Fraction(self.timings[index][1], self.timings[index][0])
                same = sum(Fraction(self.timings[i][1], self.timings[i][0]) == fastest for i in tied)
                reason = ("The lowest observed mean latency broke a headroom tie (at least 3 successful samples each)."
                          if same == 1 else "The cursor order broke a tie on headroom and observed mean latency.")
            else:
                reason = ("Equal headroom. The cursor order breaks the tie."
                          if not self.latency_tiebreak else
                          "Equal headroom. The cursor order breaks the tie until every tied route has 3 successful samples.")
            if preferences is not None and tied != [i for i in eligible if states[i][1] == best]:
                reason = "Content preferences selected among routes with at least 98% of the best headroom." + (
                    " " + reason if len(tied) > 1 else "")
        return dict(mode=self.mode, manual_index=self.manual_index, effort=self.effort,
                    effort_choices=self._choices(), routes=[s[0] for s in states], next_index=index,
                    next_reason=reason, latency_tiebreak=self.latency_tiebreak)

    def view(self, preferences=None):
        with self.lock:
            return self._view(preferences)

    def claim(self, index, revision, preferences=None):
        with self.lock:
            if self.active is not None:
                raise ValueError("A routed send is already in progress. Wait for it to finish.")
            expected = self._view(preferences)["next_index"]
            if expected is None:
                raise ValueError("No route is available. Review usage and cooldowns in API key routing.")
            if type(index) is not int or index != expected:
                raise ValueError("The next destination changed. Review it before sending again.")
            config = _with_effort(self.routes[expected].config, self.effort, revision)
            self.active = expected
            return config

    def settle(self, meta):
        with self.lock:
            index, self.active = self.active, None
            if meta.get("dispatched") or meta.get("response_received"):
                route = self.routes[index]
                route.usage.account(route, meta, time.monotonic())
                latency = meta.get("route_latency_ns")
                if meta.get("response_received") and type(latency) is int and latency >= 0:
                    self.timings[index][0] += 1
                    self.timings[index][1] += latency
                self.cursor = (index + 1) % len(self.routes)
