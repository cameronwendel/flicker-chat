"""Inert edits to immutable synthetic snapshots. Never opens a host path."""
import difflib
from dataclasses import dataclass, field

from .projects import ProjectSnapshot, _text, MAX_FILE_BYTES


class EditConflict(ValueError):
    """The supplied snapshot no longer matches the reviewed edit."""


@dataclass(frozen=True, slots=True)
class EditPlan:
    project_id: str
    base_digest: str
    path: str
    original: str = field(repr=False)
    replacement: str = field(repr=False)

    @classmethod
    def replace_lines(cls, snapshot, path, start, end, replacement):
        """Replace an inclusive, one-based range with exact supplied text."""
        if type(snapshot) is not ProjectSnapshot:
            raise ValueError("A project snapshot is required.")
        original = snapshot.content(path)
        lines = original.splitlines(keepends=True)
        if (type(start) is not int or type(end) is not int
                or not 1 <= start <= end <= len(lines)):
            raise ValueError("Invalid edit range.")
        _text(replacement, MAX_FILE_BYTES)
        updated = "".join(lines[:start - 1]) + replacement + "".join(lines[end:])
        _text(updated, MAX_FILE_BYTES)
        if original == updated:
            raise ValueError("The edit makes no change.")
        plan = cls(snapshot.project_id, snapshot.digest, path, original, updated)
        # Validate total project limits before presenting a preview.
        plan.apply(snapshot)
        return plan

    @classmethod
    def replace_block(cls, snapshot, path, find, replacement):
        """Require one literal occurrence, including overlapping matches."""
        original = snapshot.content(path)
        if not _text(find, MAX_FILE_BYTES):
            raise ValueError("A nonempty edit anchor is required.")
        _text(replacement, MAX_FILE_BYTES)
        index = original.find(find)
        if index < 0 or original.find(find, index + 1) >= 0 or find == replacement:
            raise ValueError("Supply one unambiguous block and a distinct replacement.")
        updated = original[:index] + replacement + original[index + len(find):]
        plan = cls(snapshot.project_id, snapshot.digest, path, original, updated)
        plan.apply(snapshot)
        return plan

    def _check_base(self, snapshot):
        if (type(snapshot) is not ProjectSnapshot or snapshot.project_id != self.project_id
                or snapshot.digest != self.base_digest or snapshot.content(self.path) != self.original):
            raise EditConflict("The reviewed project snapshot changed.")

    def preview(self, snapshot):
        self._check_base(snapshot)
        lines = difflib.unified_diff(self.original.splitlines(keepends=True),
                                     self.replacement.splitlines(keepends=True),
                                     fromfile="a/" + self.path, tofile="b/" + self.path)
        return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                       for line in lines)

    def apply(self, snapshot):
        self._check_base(snapshot)
        files = dict(snapshot.files)
        files[self.path] = self.replacement
        return ProjectSnapshot.create(self.project_id, files)

    def undo(self, current):
        if type(current) is not ProjectSnapshot or current.project_id != self.project_id:
            raise EditConflict("The project identity changed.")
        try:
            observed = current.content(self.path)
        except KeyError:
            raise EditConflict("The edited file is missing.") from None
        if observed != self.replacement:
            raise EditConflict("The edited file changed after application.")
        files = dict(current.files)
        files[self.path] = self.original
        return ProjectSnapshot.create(self.project_id, files)
