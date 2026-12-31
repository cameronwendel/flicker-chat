"""Explicitly bound POSIX checkout access for a cooperatively trusted owner.

Only selected files are accessed. Descriptor-relative no-follow operations,
identity checks, durable journals and a cooperative lock reduce races. POSIX
rename does not provide compare-and-swap against noncooperating writers, and
directory moves can race the final check. Do not use with hostile concurrent
writers. Checkpoints contain private file contents and must remain private.

Error distinction: pure syscall/resource failures (for example EMFILE/EIO
from os.dup, os.fstat, journal reads, or flock, and other non-enumerated
OSError errnos) propagate as raw OSError with errno preserved.
WorkspaceConflict signals corrupt, unsafe or conflicting bound state:
enumerated missing/symlink/not-directory path failures, unsafe metadata
(non-regular, wrong owner, broad mode, extra links), journal parse or
binding mismatch, and identity/hash mismatches. Both abort without
unauthorized mutation; callers such as the checkout CLI report either as
failure, not success.

Staged replacement temps (.flicker-*) are explicitly 0o600 through the
ready/undo_ready journal writes. The final target mode is applied to the
verified open temp descriptor as late as safely possible before
os.replace (after the ready journal and the pre-replacement recheck, and
with the required metadata fsync between final fchmod and replace). A
process death in that unavoidable final-fchmod-to-replace window can
leave a target-mode orphan temp; 0o600 is not confidentiality against
the file owner. No temp is deleted by .flicker- name alone.
"""
import errno
import hashlib
import json
import os
import re
import secrets
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .projects import MAX_FILE_BYTES, ProjectSnapshot
from .workspace import relative_path_parts, require_single_link_regular_file
from .workspace_edits import EditConflict, EditPlan

_TOKEN = re.compile(r"[0-9a-f]{32}")
_MAX_JOURNAL = 256 * 1024
_PHASES = frozenset({"prepared", "ready", "applied", "undo_ready", "undone"})


def _is_identity(value):
    return (type(value) is list and len(value) == 2
            and all(type(part) is int for part in value))


class WorkspaceConflict(EditConflict):
    """A binding, file or checkpoint no longer matches the reviewed state."""


@dataclass(frozen=True)
class SkippedCheckpoint:
    name: str
    reason: str  # corrupt | unsafe | foreign | unreadable


@dataclass(frozen=True)
class IncompleteCheckpointReport:
    tokens: tuple[str, ...]
    skipped: tuple[SkippedCheckpoint, ...]


class _JournalSkipped(Exception):
    """Internal classification for a journal that preview/undo must refuse."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# Enumerated path failures that remain WorkspaceConflict (missing/symlink/
# not-a-directory). Other OSError errnos are pure syscall failures and
# propagate raw with errno preserved.
_CONFLICT_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})


def _identity(info):
    return (info.st_dev, info.st_ino)


def _directory(path):
    path = Path(os.path.abspath(path))
    if path == Path(path.anchor) or path.resolve(strict=True) != path or path.is_symlink():
        raise WorkspaceConflict("Select a canonical, non-symlink directory.")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    return path, fd


def _hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class AppliedEdit:
    snapshot: ProjectSnapshot
    checkpoint: str


@dataclass(frozen=True, slots=True)
class TrustedWorkspace:
    root: Path
    project_id: str
    paths: tuple[str, ...]
    checkpoint_dir: Path
    root_identity: tuple[int, int]
    checkpoint_identity: tuple[int, int]

    @classmethod
    def bind(cls, root, project_id, paths, checkpoint_dir):
        """Bind only explicitly selected files and an existing private directory."""
        if type(paths) not in (list, tuple) or not 1 <= len(paths) <= 200 or len(set(paths)) != len(paths):
            raise ValueError("Select a bounded, unique list of files.")
        # Reuse snapshot validation for sensitive paths, aliases and limits.
        ProjectSnapshot.create(project_id, dict.fromkeys(paths, ""))
        root, root_fd = _directory(root)
        try:
            import pwd
            homes = (Path.home().resolve(), Path(pwd.getpwuid(os.getuid()).pw_dir).resolve())
            if any(home.is_relative_to(root) for home in homes):
                raise WorkspaceConflict("The home directory and its ancestors cannot be project roots.")
            state, state_fd = _directory(checkpoint_dir)
            try:
                state_info = os.fstat(state_fd)
                if (state_info.st_uid != os.geteuid() or stat.S_IMODE(state_info.st_mode) & 0o077
                        or state.is_relative_to(root) or root.is_relative_to(state)):
                    raise WorkspaceConflict("Checkpoint directory must be private and outside the project.")
                binding = cls(root, project_id, tuple(sorted(paths)), state,
                              _identity(os.fstat(root_fd)), _identity(state_info))
            finally:
                os.close(state_fd)
        finally:
            os.close(root_fd)
        binding.load()
        return binding

    @contextmanager
    def _open_bound(self, state=False):
        path = self.checkpoint_dir if state else self.root
        expected = self.checkpoint_identity if state else self.root_identity
        try:
            _, fd = _directory(path)
        except (OSError, RuntimeError):
            raise WorkspaceConflict("The bound directory changed.") from None
        try:
            info = os.fstat(fd)
            if _identity(info) != expected or (state and
                    (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077)):
                raise WorkspaceConflict("The bound directory changed.")
            yield fd
        finally:
            os.close(fd)

    @contextmanager
    def _parent(self, root_fd, path):
        parts = relative_path_parts(path)
        # os.dup failure is a pure syscall failure: raw OSError propagates.
        fd = os.dup(root_fd)
        try:
            for part in parts[:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                                dir_fd=fd)
                os.close(fd)
                fd = child
        except OSError as exc:
            os.close(fd)
            if exc.errno in _CONFLICT_ERRNOS:
                raise WorkspaceConflict("A selected path is missing or unsafe.") from None
            raise
        try:
            yield fd, parts[-1]
        finally:
            os.close(fd)

    def _read(self, parent, name):
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)
        except OSError as exc:
            if exc.errno in _CONFLICT_ERRNOS:
                raise WorkspaceConflict("A selected path is missing or unsafe.") from None
            raise
        try:
            before = os.fstat(fd)
            try:
                require_single_link_regular_file(before)
            except ValueError:
                raise WorkspaceConflict("A selected file has unsafe metadata.") from None
            if before.st_uid != os.geteuid() or before.st_size > MAX_FILE_BYTES or before.st_mode & 0o7000:
                raise WorkspaceConflict("A selected file exceeds safe limits.")
            data = bytearray()
            while len(data) <= MAX_FILE_BYTES:
                chunk = os.read(fd, min(8192, MAX_FILE_BYTES + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
            after = os.fstat(fd)
            if (len(data) > MAX_FILE_BYTES or _identity(before) != _identity(after)
                    or (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_mode, before.st_nlink)
                    != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_mode, after.st_nlink)):
                raise WorkspaceConflict("A selected file changed during inspection.")
            try:
                text = data.decode("utf-8")
            except UnicodeError:
                raise WorkspaceConflict("A selected file is not UTF-8 text.") from None
            return text, (_identity(after), stat.S_IMODE(after.st_mode), _hash(text))
            # os.fstat/os.read OSError above propagates raw (pure syscall
            # failure, errno preserved); unsafe metadata stays conflict.
        finally:
            os.close(fd)

    def _file(self, root_fd, path):
        if path not in self.paths:
            raise WorkspaceConflict("File is not selected.")
        with self._parent(root_fd, path) as (parent, name):
            return self._read(parent, name)

    def load(self):
        with self._open_bound() as root_fd:
            return ProjectSnapshot.create(self.project_id, {path: self._file(root_fd, path)[0]
                                                            for path in self.paths})

    @contextmanager
    def _locked(self, state):
        import fcntl
        try:
            fd = os.open("workspace.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                         0o600, dir_fd=state)
        except OSError as exc:
            if exc.errno in _CONFLICT_ERRNOS or exc.errno == errno.EISDIR:
                raise WorkspaceConflict("Unsafe checkpoint lock.") from None
            raise
        try:
            # os.fstat and fcntl.flock failures propagate raw (errno preserved).
            info = os.fstat(fd)
            try:
                require_single_link_regular_file(info)
            except ValueError:
                raise WorkspaceConflict("Unsafe checkpoint lock.") from None
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
                raise WorkspaceConflict("Unsafe checkpoint lock.")
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _record(self, state, token, journal):
        data = json.dumps(journal, ensure_ascii=False, separators=(",", ":")).encode()
        if len(data) > _MAX_JOURNAL:
            raise WorkspaceConflict("Checkpoint exceeds its byte limit.")
        temp = ".journal-" + secrets.token_hex(16)
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=state)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, token + ".json", src_dir_fd=state, dst_dir_fd=state)
            os.fsync(state)
        finally:
            try:
                os.unlink(temp, dir_fd=state)
            except OSError:
                pass

    def _journal_classified(self, state, token):
        """Return a valid journal, else raise _JournalSkipped(reason).

        Pure syscall failures from os.fstat/os.read (and non-enumerated
        open errnos such as EACCES/EIO) propagate as raw OSError. Enumerated
        missing entries classify as unreadable here (the listing race) and
        symlink (ELOOP) entries classify as unsafe; the _journal wrapper
        converts either classification to WorkspaceConflict for
        preview_undo/undo. Unsafe metadata is unsafe, parse/structure/hash
        failures are corrupt, and well-formed journals for another binding
        are foreign. Journal contents are never reported in listings.
        """
        try:
            fd = os.open(token + ".json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                         dir_fd=state)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise _JournalSkipped("unsafe") from None
            if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                raise _JournalSkipped("unreadable") from None
            raise
        try:
            info = os.fstat(fd)
            try:
                require_single_link_regular_file(info)
            except ValueError:
                raise _JournalSkipped("unsafe") from None
            if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
                raise _JournalSkipped("unsafe") from None
            raw = bytearray()
            while len(raw) <= _MAX_JOURNAL:
                chunk = os.read(fd, min(8192, _MAX_JOURNAL + 1 - len(raw)))
                if not chunk:
                    break
                raw.extend(chunk)
        finally:
            os.close(fd)
        if len(raw) > _MAX_JOURNAL:
            raise _JournalSkipped("corrupt") from None
        try:
            item = json.loads(bytes(raw))
            if type(item) is not dict or item["phase"] not in _PHASES:
                raise ValueError
            if any(type(item[field]) is not str for field in
                   ("project", "root", "path", "original", "original_hash", "post_hash")):
                raise ValueError
            original_state = item["original_state"]
            if (type(original_state) is not list or len(original_state) != 3
                    or not _is_identity(original_state[0])
                    or type(original_state[1]) is not int
                    or not 0 <= original_state[1] <= 0o7777
                    or original_state[2] != item["original_hash"]):
                raise ValueError
            if "post_identity" in item:
                if not _is_identity(item["post_identity"]):
                    raise ValueError
            elif item["phase"] in ("ready", "applied", "undo_ready"):
                raise ValueError
            if "undo_identity" in item:
                if not _is_identity(item["undo_identity"]):
                    raise ValueError
            elif item["phase"] == "undo_ready":
                raise ValueError
        except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
            raise _JournalSkipped("corrupt") from None
        # Well-formed structure: separate foreign binding from hash corruption.
        if "root_identity" not in item or "paths" not in item:
            raise _JournalSkipped("corrupt") from None
        if not _is_identity(item["root_identity"]):
            raise _JournalSkipped("corrupt") from None
        if type(item["paths"]) is not list or any(type(p) is not str for p in item["paths"]):
            raise _JournalSkipped("corrupt") from None
        if (item["project"] != self.project_id or item["root"] != str(self.root)
                or item["root_identity"] != list(self.root_identity)
                or item["paths"] != list(self.paths) or item["path"] not in self.paths):
            raise _JournalSkipped("foreign") from None
        try:
            original_hash = _hash(item["original"])
        except UnicodeError:
            raise _JournalSkipped("corrupt") from None
        if original_hash != item["original_hash"]:
            raise _JournalSkipped("corrupt") from None
        return item

    def _journal(self, state, token):
        if type(token) is not str or not _TOKEN.fullmatch(token):
            raise WorkspaceConflict("Invalid checkpoint identity.")
        try:
            return self._journal_classified(state, token)
        except _JournalSkipped as skipped:
            if skipped.reason == "unsafe":
                raise WorkspaceConflict("Unsafe checkpoint file.") from None
            raise WorkspaceConflict("Checkpoint does not match this binding.") from None

    def _replace(self, root_fd, path, expected, text, before_replace):
        """Stage at 0o600 through the ready journal; final mode only pre-replace.

        The temp descriptor stays open across before_replace (the ready /
        undo_ready journal write) so a death there leaves a 0o600 orphan.
        After the pre-replacement recheck, the still-open descriptor is
        verified to be the recorded new_id, then fchmodded to the final
        target mode and fsynced immediately before os.replace. The
        unavoidable final-fchmod-to-replace window (including that fsync)
        can leave a target-mode orphan if the process dies there; 0o600
        is not confidentiality against the file owner, and no orphan is
        deleted by .flicker- name alone.
        """
        with self._parent(root_fd, path) as (parent, name):
            parent_id = _identity(os.fstat(parent))
            temp = ".flicker-" + secrets.token_hex(16)
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                         0o600, dir_fd=parent)
            stream = os.fdopen(fd, "wb")
            try:
                stream.write(text.encode())
                stream.flush()
                os.fchmod(stream.fileno(), 0o600)
                os.fsync(stream.fileno())
                new_id = _identity(os.fstat(stream.fileno()))
                before_replace(new_id)
                # Reopen the root and parent immediately before mutation.
                with self._open_bound() as fresh_root, self._parent(fresh_root, path) as (fresh, leaf):
                    if (_identity(os.fstat(fresh)) != parent_id or leaf != name
                            or self._read(fresh, leaf)[1] != expected):
                        raise WorkspaceConflict("The selected file changed before replacement.")
                    if _identity(os.fstat(stream.fileno())) != new_id:
                        raise WorkspaceConflict("The staged replacement changed before replacement.")
                    os.fchmod(stream.fileno(), expected[1])
                    os.fsync(stream.fileno())
                    os.replace(temp, name, src_dir_fd=parent, dst_dir_fd=parent)
                    os.fsync(parent)
                return new_id
            finally:
                try:
                    stream.close()
                except Exception:
                    pass
                try:
                    os.unlink(temp, dir_fd=parent)
                except OSError:
                    pass

    def apply(self, edit):
        if type(edit) is not EditPlan or edit.path not in self.paths:
            raise WorkspaceConflict("A selected, reviewed edit is required.")
        with self._open_bound(state=True) as state, self._locked(state), self._open_bound() as root:
            snapshot = self.load()
            try:
                updated = edit.apply(snapshot)
            except EditConflict as exc:
                raise WorkspaceConflict("The reviewed project snapshot changed.") from exc
            if updated.content(edit.path) == snapshot.content(edit.path):
                raise WorkspaceConflict("The edit makes no change.")
            original, expected = self._file(root, edit.path)
            if original != snapshot.content(edit.path):
                raise WorkspaceConflict("The selected file changed.")
            token = secrets.token_hex(16)
            journal = dict(project=self.project_id, root=str(self.root), root_identity=list(self.root_identity),
                           paths=list(self.paths), path=edit.path, original=original, original_hash=_hash(original),
                           original_state=[list(expected[0]), expected[1], expected[2]],
                           post_hash=_hash(updated.content(edit.path)), phase="prepared")
            self._record(state, token, journal)
            def ready(identity):
                journal.update(phase="ready", post_identity=list(identity))
                self._record(state, token, journal)
            try:
                self._replace(root, edit.path, expected, updated.content(edit.path), ready)
                journal["phase"] = "applied"
                self._record(state, token, journal)
                actual = self.load()
                if actual.digest != updated.digest:
                    raise WorkspaceConflict("The project changed during application.")
            except BaseException:
                # If replacement occurred, restore only the exact recorded post
                # state. Otherwise leave the original or a conflict untouched.
                try:
                    self._undo_locked(root, state, token, journal)
                except (OSError, ValueError, WorkspaceConflict):
                    pass
                raise
            return AppliedEdit(actual, token)

    def _undo_locked(self, root, state, token, journal):
        path = journal["path"]
        _, observed = self._file(root, path)
        original_state = journal["original_state"]
        original = (tuple(original_state[0]), original_state[1], original_state[2])
        if observed == original and journal["phase"] in ("prepared", "ready", "undone"):
            journal["phase"] = "undone"
            self._record(state, token, journal)
            return
        restored_id = journal.get("undo_identity")
        if (restored_id is not None and journal["phase"] in ("undo_ready", "undone") and observed ==
                (tuple(restored_id), original[1], journal["original_hash"])):
            journal["phase"] = "undone"
            self._record(state, token, journal)
            return
        post_id = journal.get("post_identity")
        if (journal["phase"] == "undone" or post_id is None or
                observed != (tuple(post_id), original[1], journal["post_hash"])):
            raise WorkspaceConflict("The checkpoint target changed; undo was refused.")
        def ready(identity):
            journal.update(phase="undo_ready", undo_identity=list(identity))
            self._record(state, token, journal)
        self._replace(root, path, observed, journal["original"], ready)
        journal["phase"] = "undone"
        self._record(state, token, journal)

    def undo(self, checkpoint):
        with self._open_bound(state=True) as state, self._locked(state), self._open_bound() as root:
            journal = self._journal(state, checkpoint)
            self._undo_locked(root, state, checkpoint, journal)
            return self.load()

    def preview_undo(self, checkpoint):
        """Return the exact inverse diff only while the recorded post-state matches."""
        with self._open_bound(state=True) as state, self._locked(state), self._open_bound() as root:
            journal = self._journal(state, checkpoint)
            snapshot = self.load()
            path = journal["path"]
            current, observed = self._file(root, path)
            original_state = journal["original_state"]
            post_id = journal.get("post_identity")
            if (journal["phase"] not in ("ready", "applied", "undo_ready") or post_id is None
                    or observed != (tuple(post_id), original_state[1], journal["post_hash"])
                    or current != snapshot.content(path) or current == journal["original"]):
                raise WorkspaceConflict("The checkpoint target changed; undo was refused.")
            return EditPlan(self.project_id, snapshot.digest, path, current, journal["original"])

    def incomplete_checkpoints(self):
        """Report incomplete checkpoints honestly; never imply a clean scan.

        Empty tokens with non-empty skipped means recovery state is
        unknown, not clean. Both empty means only no incomplete/uninspectable
        journal observed in this scan; does not establish no orphan temps
        exist. (Equivalently: both collections empty means only that no
        incomplete or uninspectable journal was observed in this scan; it
        does not establish that no orphan temporary files exist.)

        Read-only discovery for a checkpoint whose creating process died
        before returning its token: without this, preview_undo/undo cannot
        be called at all because both require the token. Valid non-undone
        journals matching this binding are tokens; token-shaped journal
        entries that are corrupt, unsafe (never followed), foreign, or
        unreadable are reported in skipped by name and reason only (never
        journal contents). Undone valid journals are omitted from both.
        A root enumeration failure raises rather than returning an empty
        report; per-entry read/syscall failures are unreadable. Nothing
        is created or modified.
        """
        with self._open_bound(state=True) as state:
            # Root enumeration failure raises (raw OSError), not an empty report.
            names = os.listdir(state)
            tokens = []
            skipped = []
            for name in sorted(names):
                if not name.endswith(".json"):
                    continue
                token = name[:-len(".json")]
                if not _TOKEN.fullmatch(token):
                    continue
                try:
                    journal = self._journal_classified(state, token)
                except _JournalSkipped as problem:
                    skipped.append(SkippedCheckpoint(name, problem.reason))
                    continue
                except OSError:
                    skipped.append(SkippedCheckpoint(name, "unreadable"))
                    continue
                if journal["phase"] != "undone":
                    tokens.append(token)
            return IncompleteCheckpointReport(tuple(sorted(tokens)), tuple(sorted(skipped, key=lambda s: s.name)))
