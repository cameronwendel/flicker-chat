"""Short-lived, single-use edit approvals for a project's managed text files."""

import difflib
import hashlib
import json
import re
import secrets
import time
import unicodedata
from dataclasses import dataclass

from . import chat_projects

MAX_CHANGES = 4
MAX_PENDING = 16
MAX_DIFF_BYTES = 192 * 1024
_MAX_DIFF_LINES = 4000
_TTL_SECONDS = 600
_SESSION = re.compile(r"[0-9a-f]{32}")


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _visible_line(line):
    # Escape invisible characters and literal backslashes so the rendered
    # diff distinguishes them. Compare the exact bytes in the hashes.
    visible = []
    for char in line:
        if char == "\n":
            visible.append(char)
        elif char == "\\":
            visible.append("\\\\")
        elif unicodedata.category(char) in {"Cc", "Cf", "Zl", "Zp"}:
            visible.append(char.encode("unicode_escape").decode("ascii"))
        else:
            visible.append(char)
    return "".join(visible)


def _diff(path, original, text):
    before = [] if original is None else original.splitlines(keepends=True)
    after = text.splitlines(keepends=True)
    if len(before) + len(after) > _MAX_DIFF_LINES:
        raise ValueError("The edit has too many lines to preview.")
    if original is None and not after:
        return f"Create empty file {path}\n"
    lines = difflib.unified_diff(before, after, fromfile="/dev/null" if original is None else "a/" + path,
                                 tofile="b/" + path)
    return "".join(_visible_line(line) if line.endswith("\n") else
                   _visible_line(line) + "\n\\ No newline at end of file\n" for line in lines)


@dataclass(frozen=True)
class _File:
    path: str
    original: str | None
    text: str
    diff: str

    def hashes(self):
        return dict(path=self.path, base_sha256=None if self.original is None else _sha(self.original),
                    sha256=_sha(self.text))


@dataclass(frozen=True)
class _Preview:
    project: str
    revision: int
    kind: str
    binding: str | None
    thread: str | None
    model_revision: str | None
    checks: tuple
    files: tuple
    preview: str
    digest: str
    expires: float


class PreviewStore:
    """Review managed copies under the writer lock and a write transaction.

    The browser session only correlates a pending edit. It cannot authenticate
    an owner or issue a grant for an agent, plugin or host filesystem action.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._pending = {}
        self._undo = {}

    def _purge(self):
        now = self._clock()
        for key in tuple(self._pending):
            if self._pending[key].expires <= now:
                del self._pending[key]
        for key in tuple(self._undo):
            if self._undo[key][2] <= now:
                del self._undo[key]

    @staticmethod
    def _key(session, project):
        if not isinstance(session, str) or not _SESSION.fullmatch(session):
            raise ValueError("Reload Flicker Chat to start a browser session.")
        return session, chat_projects._id(project)

    def stage(self, db, *, session, project, revision, changes, kind, binding=None, checks=(),
              thread=None, model_revision=None):
        key = self._key(session, project)
        chat_projects.check_revision(db, project, revision)
        if kind not in {"skill", "managed", "template"}:
            raise ValueError("Unknown project edit type.")
        if kind in {"skill", "managed"}:
            if kind == "skill" and (not isinstance(binding, str) or not binding or len(binding) > 256):
                raise ValueError("Pin the selected skill before previewing.")
            if kind == "managed" and binding is not None:
                raise ValueError("Unexpected managed edit binding.")
            if not isinstance(model_revision, str) or not model_revision or chat_projects.membership(db, thread) != project:
                raise ValueError("Pin the project conversation and model settings before previewing.")
        elif binding is not None or thread is not None or model_revision is not None:
            raise ValueError("Unexpected template binding.")
        if not isinstance(changes, dict) or not 0 < len(changes) <= MAX_CHANGES:
            raise ValueError("Choose up to four working files to preview.")

        inventory = chat_projects.files(db, project)
        work_paths = {row["path"]: row["bytes"] for row in inventory if row["area"] == "working"}
        file_count = len(inventory)
        total_size = sum(row["bytes"] for row in inventory)
        edits = []
        for path, text in changes.items():
            chat_projects._file_identity(dict(area="working", path=path))
            text = chat_projects._text(text, chat_projects.MAX_FILE_BYTES, "Use UTF-8 text files up to 64 KB each.")
            original = None
            if path in work_paths:
                original = chat_projects.read_file(db, project, dict(area="working", path=path))["text"]
            elif kind in {"skill", "managed"}:
                raise ValueError("Choose an existing Working folder file for this edit.")
            else:
                file_count += 1
            if original == text:
                continue
            total_size -= work_paths.get(path, 0)
            work_paths[path] = len(text.encode())
            total_size += work_paths[path]
            edits.append(_File(path, original, text, _diff(path, original, text)))
        if not edits:
            raise ValueError("The proposed edit makes no changes.")
        if file_count > chat_projects.MAX_FILES or total_size > chat_projects.MAX_PROJECT_BYTES:
            raise ValueError("A project can hold up to 80 files and 512 KB of text.")
        chat_projects._check_file_paths(work_paths)
        if sum(len(edit.diff.encode()) for edit in edits) > MAX_DIFF_BYTES:
            raise ValueError("The diff is too large to review. Preview a smaller change.")

        edits = tuple(edits)
        checks = (*checks, "Working folder paths and file limits checked", "Base revision and target contents recorded")
        hashes = [edit.hashes() for edit in edits]
        digest = _sha(json.dumps([project, revision, kind, binding, thread, model_revision, hashes],
                                 ensure_ascii=False, sort_keys=True))
        preview = _Preview(project, revision, kind, binding, thread, model_revision, checks, edits, secrets.token_hex(16),
                           digest, self._clock() + _TTL_SECONDS)
        self._purge()
        if key not in self._pending and len(self._pending) >= MAX_PENDING:
            raise ValueError("Too many pending project edits. Cancel a preview or wait for it to expire.")
        self._pending[key] = preview
        return dict(status="pending", preview=preview.preview, digest=digest, project=project, project_revision=revision,
                    kind=kind, files=[dict(hashes[index], diff=edit.diff) for index, edit in enumerate(edits)],
                    checks=list(checks))

    def _match(self, session, data):
        key = self._key(session, data.get("project"))
        self._purge()
        preview = self._pending.get(key)
        if not preview or data.get("preview") != preview.preview or data.get("digest") != preview.digest:
            raise ValueError("This preview expired or changed. Create a new preview.")
        return key, preview

    def cancel(self, session, data):
        key, _ = self._match(session, data)
        del self._pending[key]
        return dict(status="cancelled")

    def apply(self, db, session, data, *, model_revision=None):
        if data.get("approved") is not True:
            raise ValueError("Approve the exact preview before applying it.")
        key, preview = self._match(session, data)
        # Consume only an exact, explicitly approved match. A stale input
        # or failed transaction requires a fresh review, even after rollback.
        del self._pending[key]
        if data.get("binding") != preview.binding:
            raise ValueError("The approved skill changed. Create a new preview.")
        if preview.kind in {"skill", "managed"} and (
                preview.model_revision != model_revision or preview.thread != data.get("thread")
                or chat_projects.membership(db, preview.thread) != preview.project):
            raise ValueError("The project conversation or model settings changed. Create a new preview.")
        chat_projects.check_revision(db, preview.project, preview.revision)
        for edit in preview.files:
            try:
                current = chat_projects.read_file(db, preview.project, dict(area="working", path=edit.path))["text"]
            except LookupError:
                current = None
            if current != edit.original:
                raise ValueError("A target file changed. Create a new preview.")
        writes = [dict(area="working", path=edit.path, text=edit.text) for edit in preview.files]
        chat_projects._save_files(db, preview.project, writes, overwrite=True)
        chat_projects._advance(db, preview.project)
        project = chat_projects.get(db, preview.project)
        if preview.kind == "managed":
            self._purge()
            if len(self._undo) >= MAX_PENDING and key not in self._undo:
                self._undo.pop(next(iter(self._undo)))
            self._undo[key] = (preview, project["revision"], self._clock() + _TTL_SECONDS)
        return dict(status="applied", project=project, files=chat_projects.files(db, preview.project),
                    receipt=dict(preview=preview.preview, digest=preview.digest, kind=preview.kind,
                                 project_revision=project["revision"], files=[edit.hashes() for edit in preview.files],
                                 checks=[*preview.checks, "Approved revision and target contents rechecked"]))

    def undo(self, db, session, data):
        """Undo the latest managed edit only while its applied state is unchanged."""
        if data.get("confirmed") is not True:
            raise ValueError("Confirm the undo before restoring the file.")
        key = self._key(session, data.get("project"))
        self._purge()
        saved = self._undo.get(key)
        if not saved or data.get("preview") != saved[0].preview or data.get("digest") != saved[0].digest:
            raise ValueError("Undo expired or changed.")
        del self._undo[key]
        preview, revision, _ = saved
        if data.get("thread") != preview.thread or chat_projects.membership(db, preview.thread) != preview.project:
            raise ValueError("The project conversation changed.")
        chat_projects.check_revision(db, preview.project, revision)
        for edit in preview.files:
            current = chat_projects.read_file(db, preview.project, dict(area="working", path=edit.path))["text"]
            if current != edit.text:
                raise ValueError("The target file changed; undo is no longer available.")
        chat_projects._save_files(db, preview.project,
            [dict(area="working", path=edit.path, text=edit.original) for edit in preview.files], overwrite=True)
        chat_projects._advance(db, preview.project)
        return dict(status="undone", project=chat_projects.get(db, preview.project),
                    files=chat_projects.files(db, preview.project))
