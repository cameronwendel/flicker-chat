"""Offline delegation and review contracts.

These primitives do not authorize effects. A future runtime must authenticate
owner approval, bind profiles to issued policy grants and reserve real spend.

This module is an in-memory contract only. OPEN (not implemented here):
durable grants, distributed enforcement, path-level conflict detection, and
fresh-context enforcement. Scope containment alone does not enforce an
isolated or fresh context; a future runtime must provide those separately.
The locking in :class:`Delegations` is in-process only (``threading.RLock``)
and is NOT cross-process locking.
"""

from dataclasses import dataclass
import math
import re
import secrets
import threading
import time


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a SHA-256 digest.")
    return value


def _expiry(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Scope:
    thread: str
    capabilities: frozenset[str]
    tools: frozenset[str]  # Reviewed schema digests
    destinations: frozenset[str]

    def __post_init__(self):
        if not self.thread or any(type(v) is not frozenset for v in
                                  (self.capabilities, self.tools, self.destinations)):
            raise ValueError("Invalid delegation scope.")
        for tool in self.tools:
            _digest(tool)

    def contains(self, other):
        return (self.thread == other.thread and other.capabilities <= self.capabilities
                and other.tools <= self.tools and other.destinations <= self.destinations)


@dataclass(frozen=True)
class Grant:
    grant_id: str
    run_id: str
    parent_id: str | None
    profile_revision: str
    scope: Scope
    depth: int
    max_depth: int
    expires: float
    budget: int  # Integer units in the caller's single currency


class Delegations:
    """Single-owner in-memory prototype, guarded by an in-process lock.

    ``threading.RLock`` makes each check-and-debit sequence atomic within
    this process only; it is NOT cross-process locking and confers no
    durability. Revoke remains non-refunding.

    Sibling-conflict guard (conservative only): ``delegate`` rejects a new
    grant that overlaps an ACTIVE sibling grant (same ``parent_id``, same
    thread) via a shared effectful capability (any shared capability other
    than ``fs.read``), an identical tool digest, or an identical
    destination. fs.read-only siblings with no tools or destinations are
    allowed, and ancestor-descendant overlap is not a sibling conflict.
    Different tool/destination values can still affect the same files, and
    cross-parent conflicts are not covered (cross-parent conflicts
    uncovered): this guard compares only grants sharing a parent.

    ``max_active`` is an explicitly configured aggregate cap on ACTIVE
    grants (expired and revoked grants, including those deactivated via
    their parent chain, do not count). ``None`` (the default) means
    unlimited legacy behavior; this module imposes no new numeric
    production default.
    """

    def __init__(self, clock=time.time, max_active=None):
        if max_active is not None and (type(max_active) is not int or max_active < 1):
            raise ValueError("Invalid max_active cap.")
        self.clock = clock
        self.max_active = max_active
        self._lock = threading.RLock()
        self._grants = {}
        self._remaining = {}
        self._revoked = set()
        self._runs = set()

    def _is_active_locked(self, grant, now=None):
        """Whether grant and every ancestor are unrevoked and unexpired."""
        if grant is None:
            return False
        if now is None:
            now = self.clock()
        current = grant
        while current:
            if current.grant_id in self._revoked or current.expires <= now:
                return False
            current = self._grants.get(current.parent_id) if current.parent_id else None
        return True

    def _active_count_locked(self):
        now = self.clock()
        return sum(1 for grant in self._grants.values()
                   if self._is_active_locked(grant, now))

    def _check_active_cap_locked(self):
        if self.max_active is not None and self._active_count_locked() >= self.max_active:
            raise ValueError("Active delegation cap exceeded.")

    def _check_sibling_conflict_locked(self, parent_id, requested):
        now = self.clock()
        for sibling in self._grants.values():
            if sibling.parent_id != parent_id or sibling.scope.thread != requested.thread:
                continue
            if not self._is_active_locked(sibling, now):
                continue
            effectful_overlap = ((requested.capabilities & sibling.scope.capabilities)
                                 - frozenset({"fs.read"}))
            if (effectful_overlap or requested.tools & sibling.scope.tools
                    or requested.destinations & sibling.scope.destinations):
                raise ValueError("Delegation conflicts with an active sibling grant.")

    def root(self, run_id, profile_revision, scope, max_depth, expires, budget):
        """Called only after trusted owner admission by the future runtime."""
        with self._lock:
            if (not run_id or not profile_revision or run_id in self._runs
                    or type(max_depth) is not int or max_depth < 0
                    or type(budget) is not int or budget < 0 or not _expiry(expires)
                    or expires <= self.clock() or type(scope) is not Scope):
                raise ValueError("Invalid root delegation.")
            self._check_active_cap_locked()
            return self._add(run_id, None, profile_revision, scope, 0, max_depth, expires, budget)

    def _add(self, run_id, parent, profile, scope, depth, max_depth, expires, budget):
        # Callers hold self._lock (an RLock, so this re-entry is safe).
        with self._lock:
            grant = Grant(secrets.token_hex(16), run_id, parent, profile, scope, depth, max_depth, expires, budget)
            self._grants[grant.grant_id] = grant
            self._remaining[grant.grant_id] = budget
            self._runs.add(run_id)
            return grant

    def active(self, grant_id):
        with self._lock:
            grant = self._grants.get(grant_id)
            if grant is None:
                raise ValueError("Unknown delegation.")
            if not self._is_active_locked(grant):
                raise ValueError("Delegation expired or revoked.")
            return grant

    def delegate(self, parent_id, *, run_id, profile_revision, profile_scope,
                 requested, max_depth, expires, budget, owner_approved=False):
        """Delegate under an active parent, atomically checking and debiting.

        Rejections (including sibling conflicts and the aggregate active
        cap) happen before any budget movement, leave the parent's
        remaining budget and the grant table unchanged, and do not consume
        ``run_id``. See the class docstring for the conservative scope of
        the sibling-conflict guard.
        """
        with self._lock:
            parent = self.active(parent_id)
            if owner_approved is not True:
                raise ValueError("Owner approval is required.")
            if (type(requested) is not Scope or type(profile_scope) is not Scope
                    or requested.capabilities & frozenset({"secret.use", "spend", "memory.promote"})
                    or not run_id or run_id in self._runs or not profile_revision
                    or not parent.scope.contains(requested) or not profile_scope.contains(requested)
                    or type(max_depth) is not int or max_depth < parent.depth + 1
                    or max_depth > parent.max_depth or not _expiry(expires)
                    or expires > parent.expires or expires <= self.clock()
                    or type(budget) is not int or budget < 0 or budget > self._remaining[parent_id]):
                raise ValueError("Delegation would exceed parent or profile constraints.")
            self._check_sibling_conflict_locked(parent_id, requested)
            self._check_active_cap_locked()
            self._remaining[parent_id] -= budget
            return self._add(run_id, parent_id, profile_revision, requested, parent.depth + 1,
                             max_depth, expires, budget)

    def charge(self, grant_id, units):
        with self._lock:
            self.active(grant_id)
            if type(units) is not int or units < 0 or units > self._remaining[grant_id]:
                raise ValueError("Delegation budget exceeded.")
            self._remaining[grant_id] -= units

    def revoke(self, grant_id):
        with self._lock:
            if grant_id not in self._grants:
                raise ValueError("Unknown delegation.")
            self._revoked.add(grant_id)
            # Descendants fail active() through their parent chain. Allocations
            # remain charged until a separate ledger reconciles confirmed outcomes.


@dataclass(frozen=True)
class Review:
    producer_run: str
    producer_profile: str
    reviewer_run: str
    reviewer_profile: str
    spec_digest: str
    artifact_digest: str
    checks: tuple[tuple[str, str, str], ...]  # name, outcome, evidence digest
    verdict: str

    def __post_init__(self):
        _digest(self.spec_digest)
        _digest(self.artifact_digest)
        if (not self.producer_run or not self.reviewer_run or not self.producer_profile
                or not self.reviewer_profile or self.producer_run == self.reviewer_run
                or self.producer_profile == self.reviewer_profile):
            raise ValueError("An independent reviewer is required.")
        if (self.verdict not in ("pass", "fail", "needs_human") or not self.checks
                or type(self.checks) is not tuple or any(type(c) is not tuple or len(c) != 3
                                                         for c in self.checks)):
            raise ValueError("A review needs a verdict and checks.")
        names = set()
        for name, outcome, evidence in self.checks:
            if not name or name in names or outcome not in ("pass", "fail", "unknown"):
                raise ValueError("Invalid review check.")
            names.add(name)
            _digest(evidence)
        if self.verdict == "pass" and any(c[1] != "pass" for c in self.checks):
            raise ValueError("A passing review requires passing checks.")


def review_passes(review, *, producer_run, producer_profile, reviewer_run, reviewer_profile,
                  spec_digest, artifact_digest, required_checks, reviewer_scope, thread):
    """Check a review against the exact final artifact and read-only authority."""
    if (reviewer_scope.thread != thread or reviewer_scope.capabilities - frozenset({"fs.read"})
            or reviewer_scope.tools or reviewer_scope.destinations):
        return False
    passed = {name: evidence for name, outcome, evidence in review.checks if outcome == "pass"}
    # A mapping pins each required check to its expected evidence digest.
    if not isinstance(required_checks, dict) or not required_checks:
        return False
    return (review.producer_run == producer_run and review.producer_profile == producer_profile
            and review.reviewer_run == reviewer_run and review.reviewer_profile == reviewer_profile
            and review.spec_digest == spec_digest
            and review.artifact_digest == artifact_digest and review.verdict == "pass"
            and all(passed.get(name) == digest for name, digest in required_checks.items()))


class Reviews:
    """Append-only prototype; later verdicts supersede earlier verdicts."""
    def __init__(self):
        self._records = []

    def record(self, review):
        if type(review) is not Review:
            raise ValueError("Expected a validated review.")
        self._records.append(review)

    def passes(self, **binding):
        for review in reversed(self._records):
            if (review.producer_run == binding["producer_run"]
                    and review.artifact_digest == binding["artifact_digest"]):
                return review_passes(review, **binding)
        return False
