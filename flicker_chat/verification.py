"""Receipts for externally executed checks against immutable project snapshots.

This module never runs commands. A trusted isolated runner must supply actual
counts and status. A receipt alone cannot authenticate the runner.
"""
from dataclasses import dataclass

from .projects import ProjectSnapshot, _text


def _argv(argv):
    if type(argv) not in (tuple, list) or not 1 <= len(argv) <= 32:
        raise ValueError("Invalid check command.")
    for arg in argv:
        if not _text(arg, 1024):
            raise ValueError("Invalid check command.")
    return tuple(argv)


@dataclass(frozen=True, slots=True)
class TestReceipt:
    snapshot_digest: str
    final_digest: str
    argv: tuple[str, ...]
    runner: str
    exit_code: int | None
    tests_run: int
    failures: int
    errors: int
    skipped: int
    timed_out: bool

    @classmethod
    def from_result(cls, snapshot, *, argv, runner, exit_code, tests_run,
                    failures=0, errors=0, skipped=0, timed_out=False, final_snapshot=None):
        if type(snapshot) is not ProjectSnapshot:
            raise ValueError("A project snapshot is required.")
        final_snapshot = snapshot if final_snapshot is None else final_snapshot
        if type(final_snapshot) is not ProjectSnapshot:
            raise ValueError("A final project snapshot is required.")
        if not _text(runner, 128):
            raise ValueError("A runner identity is required.")
        if exit_code is not None and type(exit_code) is not int:
            raise ValueError("Invalid exit status.")
        if type(timed_out) is not bool:
            raise ValueError("Invalid timeout status.")
        if any(type(n) is not int or not 0 <= n <= 1_000_000
               for n in (tests_run, failures, errors, skipped)):
            raise ValueError("Invalid test counts.")
        if failures + errors + skipped > tests_run:
            raise ValueError("Inconsistent test counts.")
        return cls(snapshot.digest, final_snapshot.digest, _argv(argv), runner, exit_code,
                   tests_run, failures, errors, skipped, timed_out)

    def satisfies(self, snapshot, argv):
        """True only for a successful, nonempty, unskipped run of this tree."""
        return (type(snapshot) is ProjectSnapshot
                and self.snapshot_digest == self.final_digest == snapshot.digest
                and self.argv == _argv(argv) and self.exit_code == 0
                and self.tests_run > 0 and self.failures == self.errors == self.skipped == 0
                and not self.timed_out)


def new_diagnostics(before, after, path):
    """Return syntax diagnostics introduced by a synthetic Python edit."""
    if type(before) is not ProjectSnapshot or type(after) is not ProjectSnapshot:
        raise ValueError("Project snapshots are required.")
    if before.project_id != after.project_id:
        raise ValueError("Project identities differ.")
    previous = set(before.diagnostics(path))
    return tuple(item for item in after.diagnostics(path) if item not in previous)
