"""Atomic local reservations in integer currency subunits.

The caller must establish a verified upper bound for the exact request before
calling reserve. No provider or network dispatch is implemented here.
"""
import re

from . import runs

_LIMIT = 2**63 - 1
_ENVELOPE = re.compile(r"([A-Z]{3}):([a-zA-Z0-9_.-]{1,100})\Z")
_STATUSES = {"reserved", "uncertain_charged", "settled", "released", "overage"}


class SpendDenied(RuntimeError):
    """A reservation or settlement cannot be admitted."""


def _amount(value):
    if type(value) is not int or not 0 <= value <= _LIMIT:
        raise SpendDenied("A verified nonnegative integer amount is required.")
    return value


def _currency(envelope):
    match = _ENVELOPE.fullmatch(envelope) if type(envelope) is str else None
    if not match:
        raise SpendDenied("Use a currency-prefixed envelope identifier.")
    return match[1]


def _action(action):
    if type(action) is not str or not 0 < len(action) <= 128:
        raise SpendDenied("Invalid action identity.")


def _rows(db, run, action):
    _action(action)
    return [tuple(row) for row in db.execute(
        "SELECT envelope,amount,status FROM run_reservations WHERE run_id=? AND action=?",
        (run, action))]


def _used(db, envelope):
    total = 0
    for amount, status in db.execute(
            "SELECT amount,status FROM run_reservations WHERE envelope=?", (envelope,)):
        _amount(amount)
        if status not in _STATUSES:
            raise SpendDenied("Unknown reservation state.")
        if status != "released":
            total += amount
    return total


def create_envelope(db, envelope, ceiling):
    """Create once. Changing a ceiling requires a separate owner decision."""
    _currency(envelope)
    _amount(ceiling)
    with runs.transaction(db):
        if db.execute("SELECT 1 FROM run_budgets WHERE envelope=?", (envelope,)).fetchone():
            raise SpendDenied("Envelope already exists.")
        db.execute("INSERT INTO run_budgets VALUES (?,?)", (envelope, ceiling))


def reserve(db, run, action, envelopes, *, upper_bound):
    """Reserve the same bound against every applicable envelope atomically."""
    _action(action)
    amount = _amount(upper_bound)
    if not isinstance(envelopes, (list, tuple)) or not 1 <= len(envelopes) <= 32:
        raise SpendDenied("At least one bounded envelope is required.")
    currencies = {_currency(e) for e in envelopes}
    if len(currencies) != 1 or len(set(envelopes)) != len(envelopes):
        raise SpendDenied("Duplicate or mixed-currency envelopes.")
    with runs.transaction(db):
        if not db.execute("SELECT 1 FROM runs WHERE id=?", (run,)).fetchone():
            raise SpendDenied("Unknown run.")
        if _rows(db, run, action):
            raise SpendDenied("Action already has a reservation.")
        for envelope in envelopes:
            row = db.execute("SELECT ceiling FROM run_budgets WHERE envelope=?", (envelope,)).fetchone()
            if not row:
                raise SpendDenied("Unknown envelope.")
            ceiling = _amount(row[0])
            if db.execute("SELECT 1 FROM run_reservations WHERE envelope=? AND status='overage'",
                          (envelope,)).fetchone():
                raise SpendDenied("Envelope is blocked by an overage.")
            if _used(db, envelope) + amount > ceiling:
                raise SpendDenied("Envelope ceiling exceeded.")
        db.executemany("INSERT INTO run_reservations VALUES (?,?,?,?, 'reserved')",
                       [(run, envelope, action, amount) for envelope in envelopes])


def _change(db, run, action, *, target, actual=None, known_not_dispatched=False):
    with runs.transaction(db):
        rows = _rows(db, run, action)
        if not rows or len({(amount, status) for _, amount, status in rows}) != 1:
            raise SpendDenied("Reservation is missing or inconsistent.")
        _, amount, status = rows[0]
        _amount(amount)
        if status not in {"reserved", "uncertain_charged"}:
            raise SpendDenied("Reservation is already final.")
        if target == "released":
            if known_not_dispatched is not True:
                raise SpendDenied("Release requires confirmed non-dispatch.")
        elif target == "settled":
            actual = _amount(actual)
            if actual > amount:
                target = "overage"
            amount = actual
        elif target != "uncertain_charged":
            raise SpendDenied("Invalid reservation transition.")
        db.execute("UPDATE run_reservations SET amount=?,status=? WHERE run_id=? AND action=?",
                   (amount, target, run, action))
        return target


def mark_uncertain(db, run, action):
    """Retain the full reserved amount after an ambiguous dispatch."""
    return _change(db, run, action, target="uncertain_charged")


def settle(db, run, action, actual):
    """Record confirmed usage. An overage permanently blocks the envelopes."""
    return _change(db, run, action, target="settled", actual=actual)


def release(db, run, action, *, known_not_dispatched):
    return _change(db, run, action, target="released", known_not_dispatched=known_not_dispatched)
