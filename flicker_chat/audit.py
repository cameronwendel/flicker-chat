"""Durable audit admissions and outcomes with a separately stored chain anchor.

Verification relies on the integrity of the surviving anchor and any intent.
Recovery trusts the intent and committed marker for already-pruned rows. A
same-user writer with access to the database and sidecars can forge agreement.
Trusted callers must retain the application archive lease and directory
ownership and admit effects only after record() returns successfully.

Archive association contract
----------------------------
An audit store may be bound to one logical archive. The binding is the
``(archive_id, epoch, archive_schema_version, digest)`` tuple carried by every
Anchor, so the database marker, the ``.audit.head`` sidecar and any intent all
witness the same association through the append/prune intent protocol; the
database marker is authoritative after reconciliation, the sidecar is its
external witness, and an intent is authoritative only for the exact
transition it describes (see ``AuditLog._reconcile``). ``archive_id`` is a
stable 32-hex logical identity supplied by trusted storage (never a path,
inode or live file hash, which change on copy/restore/write); ``epoch``
starts at 1 and strictly increases on every rebind, so a rolled-back or
older-generation store is detectable rather than silently accepted;
``digest`` is the 64-hex digest of the archive generation descriptor
supplied by storage at bind/rebind time and is opaque to this module.
Transitions: UNBOUND --bind--> BOUND (identical rebind is a no-op);
BOUND --rebind--> BOUND only with the same archive_id, a greater epoch and
a non-decreasing schema version; append/prune preserve the tuple exactly.
Any other pairing (different id, stale or superseded epoch, digest/schema
mismatch within an epoch, or a claim against an unbound store) fails
visible: ``assert_association``/gated ``record`` raise ``AuditError`` before
any intent is written, and tampered intents block recovery with both
sidecars preserved. A bound store is a required path: its ``record`` and
``prune`` mutations require the matching ``expected_association`` claim, so
omitting it (the ``None`` default) also fails visible before any intent,
with no fallback; only a wholly unbound (legacy) store may use the ungated
path, and only while unbound. ``assert_startup_association(source)`` is the
startup gate for required paths: it asks an ``ArchiveAssociationSource``
for its claim exactly once and returns the bound association only on an
exact match; a missing, unverifiable, mismatched or unbound claim raises
``AuditError`` and never binds implicitly. This module does not read the archive
or backup manifests; storage supplies claims via ``ArchiveAssociationSource``.
"""

import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
import uuid
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

from .capabilities import REGISTRY


_ZERO = "0" * 64
_HASH = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[0-9a-f]{32}")
_SIDECAR_LIMIT = 8_192
_SQLITE_MAX = 2**63 - 1
_REASONS = frozenset({
    "confirmed", "confirmation_required", "invalid_request", "unknown_capability",
    "authority_unissued", "scope_denied", "isolation_unverified", "grant_unavailable",
    "grant_scope_changed", "grant_changed", "succeeded", "failed", "uncertain", "reconciled",
    "bootstrap_untrusted", "bootstrap_required", "session_unissued", "preview_unavailable",
    "preview_changed", "invalid_scope", "secret_scope_denied", "invalid_broker",
    "invalid_destination", "invalid_purpose", "purpose_denied",
    "invalid_payload", "invalid_payload_size", "invalid_payload_digest", "invalid_transport",
    "invalid_context", "offline_only", "host_denied", "redirect_refused", "invalid_response_status",
    "dispatch_changed",
})
_ARCHIVE_KEYS = ("archive_id", "archive_epoch", "archive_schema_version", "archive_digest")


class AuditError(RuntimeError):
    """An audit operation could not verify or durably record its state."""


def _matches(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest(value):
    return hashlib.sha256(_json(value).encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """Machine codes, opaque identifiers and digests for one audit event."""

    ts_ms: int
    action_id: str
    capability: str
    stage: str
    disposition: str
    reason: str
    thread_id: str | None = None
    project_id: str | None = None
    target_hash: str | None = None
    arg_hash: str | None = None
    result_hash: str | None = None

    def __post_init__(self):
        if (type(self.ts_ms) is not int or not 0 <= self.ts_ms <= _SQLITE_MAX
                or not _matches(_ID, self.action_id)
                or type(self.capability) is not str
                or (self.capability not in REGISTRY and self.capability != "unknown")
                or type(self.reason) is not str or self.reason not in _REASONS
                or any(value is not None and not _matches(_ID, value)
                       for value in (self.thread_id, self.project_id))
                or any(value is not None and not _matches(_HASH, value)
                       for value in (self.target_hash, self.arg_hash, self.result_hash))):
            raise AuditError("Audit event metadata is invalid.")
        if ((self.stage == "admission" and self.disposition in ("allow", "ask", "deny")
             and self.result_hash is None)
                or (self.stage == "outcome" and self.disposition in ("succeeded", "failed", "uncertain"))):
            return
        raise AuditError("Audit event stage or disposition is invalid.")


@dataclass(frozen=True, slots=True)
class ArchiveAssociation:
    """Trusted storage's claim about the logical archive generation.

    ``archive_id`` is stable across copies/restores of the same logical
    archive; ``epoch`` strictly increases per generation; ``digest`` is an
    opaque 64-hex digest of the generation descriptor (for example the
    backup manifest digest at generation creation), never a live file hash.
    """

    archive_id: str
    epoch: int
    archive_schema_version: int
    digest: str

    def __post_init__(self):
        if (not _matches(_ID, self.archive_id)
                or type(self.epoch) is not int or not 1 <= self.epoch <= _SQLITE_MAX
                or type(self.archive_schema_version) is not int
                or not 0 <= self.archive_schema_version <= _SQLITE_MAX
                or not _matches(_HASH, self.digest)):
            raise AuditError("Archive association is invalid.")

    def anchored(self, anchor):
        return (anchor.archive_id == self.archive_id and anchor.archive_epoch == self.epoch
                and anchor.archive_schema_version == self.archive_schema_version
                and anchor.archive_digest == self.digest)

    def association_tuple(self):
        return (self.archive_id, self.epoch, self.archive_schema_version, self.digest)


class AssociationStatus(str, Enum):
    """Result of comparing a claimed association with the bound anchor."""

    MATCHING = "matching"
    UNBOUND = "unbound"
    STALE = "stale"
    SUPERSEDED = "superseded"
    MISMATCHED = "mismatched"


class ArchiveAssociationSource(Protocol):
    """Storage-side interface proposal: trusted archive owners implement this.

    Implementations must read the stable identity from inside the archive
    itself (for example a link record written at archive creation and
    carried, with a bumped epoch and fresh generation digest, into each
    restore generation), never from a path or a live file hash, and must
    include the audit database, its ``.audit.head`` anchor and any pending
    ``.audit.intent`` in the same quiesced bundle as the archive snapshot.
    This module's gates use strict ``type(x) is ArchiveAssociation``
    checks, so subclass instances are rejected rather than duck-typed.
    """

    def association(self) -> ArchiveAssociation:
        """Return the current archive generation claim."""
        ...


def _classify(anchor, claim):
    if type(claim) is not ArchiveAssociation:
        raise AuditError("Expected a validated archive association.")
    if anchor.archive_id is None:
        return AssociationStatus.UNBOUND
    if anchor.archive_id != claim.archive_id:
        return AssociationStatus.MISMATCHED
    if anchor.archive_epoch < claim.epoch:
        return AssociationStatus.STALE
    if anchor.archive_epoch > claim.epoch:
        return AssociationStatus.SUPERSEDED
    if (anchor.archive_schema_version != claim.archive_schema_version
            or anchor.archive_digest != claim.digest):
        return AssociationStatus.MISMATCHED
    return AssociationStatus.MATCHING


def _valid_transition(old, new):
    old_bound = old.archive_id is not None
    if old_bound != (new.archive_id is not None):
        return False
    if not old_bound:
        return new.archive_epoch is None
    return (new.archive_id == old.archive_id and new.archive_epoch > old.archive_epoch
            and new.archive_schema_version >= old.archive_schema_version)


@dataclass(frozen=True, slots=True)
class Anchor:
    count: int
    head_hash: str
    first_id: int
    predecessor_hash: str
    operation_id: str
    change_digest: str
    # Archive association tuple; all None means unbound (legacy stores parse
    # with these defaults), all set means bound. Never partially set.
    archive_id: str | None = None
    archive_epoch: int | None = None
    archive_schema_version: int | None = None
    archive_digest: str | None = None

    def __post_init__(self):
        bound = (self.archive_id, self.archive_epoch,
                 self.archive_schema_version, self.archive_digest)
        if (type(self.count) is not int or type(self.first_id) is not int
                or self.count < 0 or not 1 <= self.first_id <= _SQLITE_MAX
                or self.first_id + self.count > _SQLITE_MAX
                or not _matches(_ID, self.operation_id)
                or any(not _matches(_HASH, value) for value in
                       (self.head_hash, self.predecessor_hash, self.change_digest))
                or (self.count == 0 and self.head_hash != self.predecessor_hash)
                or (any(value is not None for value in bound)
                    and not (_matches(_ID, self.archive_id)
                             and type(self.archive_epoch) is int
                             and 1 <= self.archive_epoch <= _SQLITE_MAX
                             and type(self.archive_schema_version) is int
                             and 0 <= self.archive_schema_version <= _SQLITE_MAX
                             and _matches(_HASH, self.archive_digest)))):
            raise AuditError("Audit chain anchor is invalid.")

    def association_tuple(self):
        return (self.archive_id, self.archive_epoch,
                self.archive_schema_version, self.archive_digest)

    def with_association(self, count, head_hash, first_id, predecessor_hash,
                         operation_id, change_digest):
        return Anchor(count, head_hash, first_id, predecessor_hash, operation_id,
                      change_digest, *self.association_tuple())


_EMPTY = Anchor(0, _ZERO, 1, _ZERO, "0" * 32, _ZERO)


@dataclass(frozen=True, slots=True)
class _Row:
    id: int
    previous: str
    body: str
    hash: str

    @classmethod
    def create(cls, row_id, previous, event):
        body = _json(asdict(event))
        return cls(row_id, previous, body, _digest((row_id, previous, body)))

    def event(self):
        event = _parse_event(self.body)
        if self.hash != _digest((self.id, self.previous, self.body)):
            raise AuditError("An audit row hash did not verify.")
        return event


def _parse_event(body):
    if type(body) is not str or len(body) > 2_048:
        raise AuditError("Stored audit metadata is invalid.")
    event = AuditEvent(**json.loads(body))
    if _json(asdict(event)) != body:
        raise AuditError("Stored audit metadata is not canonical.")
    return event


def _change_digest(rows):
    return _digest([(row.id, row.hash) for row in rows])


def _association_change_digest(old, new):
    return _digest(("association", new.operation_id,
                    old.association_tuple(), new.association_tuple()))


def _association_anchor(old, association):
    operation_id = uuid.uuid4().hex
    fields = association.association_tuple()
    change = _digest(("association", operation_id, old.association_tuple(), fields))
    return Anchor(old.count, old.head_hash, old.first_id, old.predecessor_hash,
                  operation_id, change, *fields)


@dataclass(frozen=True, slots=True)
class _Intent:
    kind: str
    old: Anchor
    new: Anchor
    event_body: str | None = None

    def check(self, state, rows):
        old, new = self.old, self.new
        if new.operation_id == old.operation_id or new.operation_id == _EMPTY.operation_id:
            raise AuditError("Audit intent operation identity is invalid.")
        if self.kind == "append":
            event = _parse_event(self.event_body)
            row = _Row.create(old.first_id + old.count, old.head_hash, event)
            proposed = old.with_association(old.count + 1, row.hash, old.first_id,
                                            old.predecessor_hash, new.operation_id,
                                            _change_digest((row,)))
            if proposed != new or (state == new and (not rows or rows[-1] != row)):
                raise AuditError("Audit append intent does not match its exact row.")
            if state == old:
                _apply_event(_action_state(rows), event)
        elif self.kind in ("bind", "rebind") and self.event_body is None:
            if self.kind == "bind":
                legal = (old.archive_id is None and new.archive_id is not None)
            else:
                legal = _valid_transition(old, new)
            proposed = Anchor(old.count, old.head_hash, old.first_id, old.predecessor_hash,
                              new.operation_id, _association_change_digest(old, new),
                              *new.association_tuple())
            if not legal or proposed != new:
                raise AuditError("Audit association intent is not a legal transition.")
        elif self.kind == "prune" and self.event_body is None:
            if new.association_tuple() != old.association_tuple():
                raise AuditError("Audit prune intent must preserve the archive association.")
            removed = old.count - new.count
            if (removed <= 0 or new.first_id != old.first_id + removed or new.head_hash != old.head_hash):
                raise AuditError("Audit prune intent has an invalid retained boundary.")
            if state == old:
                prefix = rows[:removed]
                if new.predecessor_hash != prefix[-1].hash or new.change_digest != _change_digest(prefix):
                    raise AuditError("Audit prune intent does not match its exact range.")
                _check_prune(rows, removed)
            # For the committed case the SQLite marker and digest are part of
            # `state`. The retained chain independently starts at the boundary.
        else:
            raise AuditError("Unknown audit intent operation.")


def _action_state(rows):
    actions = {}
    for row in rows:
        event = _parse_event(row.body)
        _apply_event(actions, event)
    return actions


def _apply_event(actions, event):
    existing = actions.get(event.action_id)
    if event.stage == "admission":
        if existing is not None:
            raise AuditError("The audit action already has an admission.")
    elif (existing is None or existing.disposition not in ("allow", "uncertain")
          or any(getattr(existing, key) != getattr(event, key) for key in
                 ("capability", "thread_id", "project_id", "target_hash", "arg_hash"))):
        raise AuditError("The audit outcome has no matching open admission.")
    actions[event.action_id] = event


def _check_prune(rows, removed):
    prefix, suffix = _action_state(rows[:removed]), rows[removed:]
    if (any(event.disposition in ("allow", "uncertain") for event in prefix.values())
            or any(_parse_event(row.body).action_id in prefix for row in suffix)):
        raise AuditError("Prune would split or remove an unresolved audit action.")


def _intent_anchor_data(data):
    """Return anchor JSON with the legacy wholly-absent association filled.

    Intents written before archive association carried no ``archive_*``
    keys in either anchor. Normalize only that case -- all four keys
    wholly absent in this anchor dict -- by treating them as ``None``
    (the unbound default), matching how legacy database/head anchors
    parse. A partial set (some keys present) is left untouched, so it
    still fails Anchor validation or the exact ``asdict`` comparison;
    unknown keys likewise pass through to fail closed there.
    """
    if type(data) is dict and all(key not in data for key in _ARCHIVE_KEYS):
        return {**data, **dict.fromkeys(_ARCHIVE_KEYS)}
    return data


class AuditLog:
    """Store one audit chain in a database selected by a trusted caller."""

    def __init__(self, path, *, checkpoint=None):
        path = Path(path)
        if not path.name or path.name == "..":
            raise AuditError("Choose a private audit database file.")
        self.path = path.parent.resolve() / path.name
        self.head = self.path.with_name(self.path.name + ".audit.head")
        self.intent = self.path.with_name(self.path.name + ".audit.intent")
        self.lock = self.path.with_name(self.path.name + ".audit.lock")
        self._checkpoint = checkpoint if checkpoint is not None else lambda _name: None

    @contextmanager
    def _locked(self):
        try:
            import fcntl
        except ImportError:
            raise AuditError("Audit locking is unavailable on this platform.") from None
        try:
            fd = os.open(self.lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            with os.fdopen(fd, "rb") as guard:
                self._check_private(os.fstat(guard.fileno()))
                fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
                yield
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, RecursionError):
            raise AuditError("Could not read or durably update the audit chain.") from None

    @staticmethod
    def _check_private(metadata):
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1
                or stat.S_IMODE(metadata.st_mode) & 0o077):
            raise AuditError("Audit files must be private regular files without aliases.")

    @contextmanager
    def _transaction(self):
        self._check_private(self.path.lstat())
        for suffix in ("-journal", "-wal", "-shm"):
            artifact = self.path.with_name(self.path.name + suffix)
            if os.path.lexists(artifact):
                self._check_private(artifact.lstat())
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as db:
            db.execute("PRAGMA synchronous=FULL")
            if db.execute("PRAGMA journal_mode").fetchone()[0] not in ("delete", "truncate", "persist", "wal"):
                raise AuditError("Audit requires a durable SQLite journal mode.")
            db.execute("BEGIN IMMEDIATE")
            yield db

    def _sync_parent(self):
        fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _write(self, path, value, label):
        fd, name = tempfile.mkstemp(prefix=".audit-", dir=path.parent)
        temp = Path(name)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write((_json(value) + "\n").encode("ascii"))
                out.flush()
                self._checkpoint(f"{label}.written")
                os.fsync(out.fileno())
                self._checkpoint(f"{label}.synced")
            os.replace(temp, path)
            self._checkpoint(f"{label}.replaced")
            self._sync_parent()
            self._checkpoint(f"{label}.directory_synced")
        finally:
            temp.unlink(missing_ok=True)

    def _read(self, path, *, optional=False):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            if optional:
                return None
            raise AuditError("The audit chain anchor is missing.") from None
        with os.fdopen(fd, "rb") as sidecar:
            self._check_private(os.fstat(sidecar.fileno()))
            content = sidecar.read(_SIDECAR_LIMIT + 1)
        if len(content) > _SIDECAR_LIMIT:
            raise AuditError("Audit sidecar exceeds its size limit.")
        data = json.loads(content)
        if type(data) is not dict or (_json(data) + "\n").encode("ascii") != content:
            raise AuditError("Audit sidecar is malformed or not canonical.")
        return data

    def bootstrap(self):
        """Install on an explicitly created empty, private SQLite file only."""
        with self._locked(), self._transaction() as db:
            if (db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
                    or db.execute("PRAGMA user_version").fetchone()[0]
                    or os.path.lexists(self.intent)):
                raise AuditError("Audit bootstrap requires an unused database and sidecar paths.")
            marker = self._read(self.head, optional=True)
            if marker is not None and Anchor(**marker) != _EMPTY:
                raise AuditError("Audit bootstrap will not replace an existing chain anchor.")
            db.execute("CREATE TABLE audit_state (anchor TEXT NOT NULL)")
            db.execute("CREATE TABLE audit_events (id INTEGER PRIMARY KEY, previous TEXT NOT NULL, "
                       "body TEXT NOT NULL, hash TEXT NOT NULL)")
            db.execute("INSERT INTO audit_state(anchor) VALUES (?)", (_json(asdict(_EMPTY)),))
            if marker is None:
                self._write(self.head, asdict(_EMPTY), "anchor")
            else:
                self._sync_parent()
            db.commit()

    def _db_state(self, db):
        encoded = db.execute("SELECT anchor FROM audit_state LIMIT 2").fetchall()
        if len(encoded) != 1:
            raise AuditError("Audit database is missing its unique state marker.")
        state = Anchor(**json.loads(encoded[0][0]))
        previous = state.predecessor_hash
        rows = []
        actions = {}
        for raw in db.execute("SELECT id, previous, body, hash FROM audit_events ORDER BY id"):
            row = _Row(*raw)
            if row.id != state.first_id + len(rows) or row.previous != previous or len(rows) >= state.count:
                raise AuditError("Audit sequence or retained boundary did not verify.")
            _apply_event(actions, row.event())
            rows.append(row)
            previous = row.hash
        if len(rows) != state.count or previous != state.head_hash:
            raise AuditError("Audit row count or head did not verify.")
        return state, rows

    def _clear_intent(self):
        self.intent.unlink()
        self._checkpoint("intent.unlinked")
        self._sync_parent()
        self._checkpoint("intent.unlink_synced")

    def _reconcile(self, db):
        state, rows = self._db_state(db)
        anchor = Anchor(**self._read(self.head))
        pending = self._read(self.intent, optional=True)
        if pending is None:
            if state != anchor:
                raise AuditError("Audit database and anchor disagree without an intent.")
            return state, rows
        old_data = _intent_anchor_data(pending["old"])
        new_data = _intent_anchor_data(pending["new"])
        intent = _Intent(pending["kind"], Anchor(**old_data), Anchor(**new_data),
                         pending["event_body"])
        normalized = {**pending, "old": old_data, "new": new_data}
        if asdict(intent) != normalized or (state, anchor) not in (
                (intent.old, intent.old), (intent.new, intent.old), (intent.new, intent.new)):
            raise AuditError("Audit database, anchor and intent disagree.")
        intent.check(state, rows)
        if state == intent.new:
            if anchor == intent.old:
                self._write(self.head, asdict(state), "anchor")
            else:
                # The previous process may have replaced the anchor without
                # syncing that rename. Persist it before removing its intent.
                self._sync_parent()
        self._clear_intent()
        return state, rows

    def recover(self):
        """Verify the chain and complete a recognized interrupted transition."""
        with self._locked(), self._transaction() as db:
            state, _ = self._reconcile(db)
            return state

    def _bound(self, anchor):
        if anchor.archive_id is None:
            return None
        return ArchiveAssociation(anchor.archive_id, anchor.archive_epoch,
                                  anchor.archive_schema_version, anchor.archive_digest)

    def association(self):
        """Return the bound archive association, or None while unbound.

        Like ``verify_association`` this runs ``_reconcile`` first, so it
        performs crash recovery and may complete (advance the head for)
        an already-committed interrupted transition before returning.
        """
        with self._locked(), self._transaction() as db:
            state, _ = self._reconcile(db)
            return self._bound(state)

    def bind_archive(self, association):
        """Bind an unbound store to an archive generation via a durable intent.

        Rebinding the identical association is an idempotent no-op; binding
        a different archive to an already-bound store fails visible.
        """
        if type(association) is not ArchiveAssociation:
            raise AuditError("Expected a validated archive association.")
        with self._locked(), self._transaction() as db:
            old, _ = self._reconcile(db)
            if old.archive_id is not None:
                if association.anchored(old):
                    return old
                raise AuditError("Audit store is already bound to an archive.")
            intent = _Intent("bind", old, _association_anchor(old, association))
            self._write(self.intent, asdict(intent), "intent")
            self._commit(db, intent)
            return intent.new

    def rebind_archive(self, association):
        """Advance a bound store to a newer generation of the same archive.

        Only the same ``archive_id`` with a strictly greater epoch and a
        non-decreasing schema version may rebind (for example after a
        verified restore creates the next generation); the identical claim
        is an idempotent no-op. Every other claim fails visible before any
        intent is written. Switching to a different archive requires a new
        audit store.
        """
        if type(association) is not ArchiveAssociation:
            raise AuditError("Expected a validated archive association.")
        with self._locked(), self._transaction() as db:
            old, _ = self._reconcile(db)
            if old.archive_id is None:
                raise AuditError("Audit store is unbound; use bind_archive first.")
            if association.anchored(old):
                return old
            if association.archive_id != old.archive_id:
                raise AuditError("The archive association is mismatched.")
            if association.epoch < old.archive_epoch:
                raise AuditError("The archive association is superseded.")
            if association.epoch == old.archive_epoch:
                raise AuditError("The archive association is mismatched.")
            if association.archive_schema_version < old.archive_schema_version:
                raise AuditError("The archive association is mismatched.")
            intent = _Intent("rebind", old, _association_anchor(old, association))
            self._write(self.intent, asdict(intent), "intent")
            self._commit(db, intent)
            return intent.new

    @staticmethod
    def _gate(anchor, expected):
        status = _classify(anchor, expected)
        if status is not AssociationStatus.MATCHING:
            raise AuditError(f"The archive association is {status.value}.")
        return status

    def _gate_mutation(self, anchor, expected):
        """Gate a mutation: a bound store requires an exact claim, never None."""
        if expected is None:
            if anchor.archive_id is not None:
                raise AuditError("A bound archive association is required.")
            return
        self._gate(anchor, expected)

    def verify_association(self, expected):
        """Classify a claimed association against the reconciled anchor.

        Performs the same crash recovery as recover() (an interrupted,
        exactly-described transition may be completed), but never binds,
        rebinds or otherwise advances the association.
        """
        if type(expected) is not ArchiveAssociation:
            raise AuditError("Expected a validated archive association.")
        with self._locked(), self._transaction() as db:
            state, _ = self._reconcile(db)
            return _classify(state, expected)

    def assert_association(self, expected):
        """Return the bound association or fail visible for startup/admission."""
        if type(expected) is not ArchiveAssociation:
            raise AuditError("Expected a validated archive association.")
        with self._locked(), self._transaction() as db:
            state, _ = self._reconcile(db)
            self._gate(state, expected)
            return self._bound(state)

    def assert_startup_association(self, source):
        """Verify a startup claim from a trusted source or fail visible.

        ``source`` is an ``ArchiveAssociationSource``: its ``association()``
        is called exactly once and must return a strict ``ArchiveAssociation``.
        Returns the bound association only when it matches the reconciled
        anchor exactly. A missing or non-callable source, a source that
        raises, a ``None``/wrong-type (including subclass) claim, or an
        unbound/stale/superseded/mismatched anchor raises ``AuditError``;
        unverifiable anchors (for example a missing ``.audit.head``) also
        fail here via ``assert_association``. This never binds or rebinds:
        a required path must run its trusted ``bind_archive`` /
        ``rebind_archive`` step first, then thread the returned claim
        through every gated ``record``/``prune``.
        """
        try:
            association_fn = getattr(source, "association", None)
        except Exception:
            raise AuditError("Expected a validated archive association source.") from None
        if not callable(association_fn):
            raise AuditError("Expected a validated archive association source.")
        try:
            claim = association_fn()
        except Exception:
            raise AuditError("The archive association could not be verified.") from None
        if type(claim) is not ArchiveAssociation:
            raise AuditError("Expected a validated archive association.")
        return self.assert_association(claim)

    def _commit(self, db, intent):
        db.execute("UPDATE audit_state SET anchor = ?", (_json(asdict(intent.new)),))
        state, rows = self._db_state(db)
        if state != intent.new:
            raise AuditError("The proposed audit database state did not verify.")
        intent.check(state, rows)
        self._checkpoint("sqlite.written")
        db.commit()
        self._checkpoint("sqlite.committed")
        self._write(self.head, asdict(intent.new), "anchor")
        self._clear_intent()

    def record(self, event: AuditEvent, *, expected_association=None):
        """Durably append admission or outcome metadata and return its row ID.

        When ``expected_association`` is supplied it must match the bound
        anchor exactly; a non-matching claim blocks before any intent is
        written, so no effect may be admitted on a stale or mismatched
        archive pairing. On a bound store omitting the claim is likewise
        rejected (a bound store is a required path with no ``None``
        fallback); only a wholly unbound store may record ungated.
        """
        if type(event) is not AuditEvent:
            raise AuditError("Expected a validated audit event.")
        if expected_association is not None and type(expected_association) is not ArchiveAssociation:
            raise AuditError("Expected a validated archive association.")
        with self._locked(), self._transaction() as db:
            old, rows = self._reconcile(db)
            self._gate_mutation(old, expected_association)
            _apply_event(_action_state(rows), event)
            row = _Row.create(old.first_id + old.count, old.head_hash, event)
            new = old.with_association(old.count + 1, row.hash, old.first_id,
                                       old.predecessor_hash, uuid.uuid4().hex,
                                       _change_digest((row,)))
            intent = _Intent("append", old, new, row.body)
            self._write(self.intent, asdict(intent), "intent")
            db.execute("INSERT INTO audit_events VALUES (?, ?, ?, ?)", (row.id, row.previous, row.body, row.hash))
            self._commit(db, intent)
            return row.id

    def prune(self, through_id: int, *, expected_association=None):
        """Remove a complete, resolved prefix of the retained audit history.

        Association gating mirrors ``record``: a supplied claim must match
        the bound anchor exactly, and a bound store rejects an omitted
        claim, in both cases before any intent is written.
        """
        if type(through_id) is not int or through_id < 1:
            raise AuditError("Audit prune requires a positive row ID.")
        if expected_association is not None and type(expected_association) is not ArchiveAssociation:
            raise AuditError("Expected a validated archive association.")
        with self._locked(), self._transaction() as db:
            old, rows = self._reconcile(db)
            self._gate_mutation(old, expected_association)
            removed = min(through_id - old.first_id + 1, old.count)
            if removed <= 0:
                return old
            _check_prune(rows, removed)
            prefix = rows[:removed]
            new = old.with_association(old.count - removed, old.head_hash,
                                       old.first_id + removed, prefix[-1].hash,
                                       uuid.uuid4().hex, _change_digest(prefix))
            intent = _Intent("prune", old, new)
            self._write(self.intent, asdict(intent), "intent")
            db.execute("DELETE FROM audit_events WHERE id <= ?", (prefix[-1].id,))
            self._commit(db, intent)
            return new

    def unresolved(self):
        """List allowed admissions lacking a terminal outcome for reconciliation."""
        with self._locked(), self._transaction() as db:
            _, rows = self._reconcile(db)
            return tuple(action for action, event in _action_state(rows).items()
                         if event.disposition in ("allow", "uncertain"))
