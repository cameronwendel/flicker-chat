"""Bounded, immutable in-memory project views for explicitly supplied fixtures.

No filesystem paths are opened. This is not a host workspace adapter.
"""
import ast
import base64
import binascii
import fnmatch
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass

from .workspace import OutsideWorkspace, relative_path_parts

MAX_FILES = 200
MAX_FILE_BYTES = 65_536
MAX_PROJECT_BYTES = 1_048_576
_CURSOR_KEY = secrets.token_bytes(32)


@dataclass(frozen=True, slots=True)
class ProjectPage:
    items: tuple
    next_cursor: str | None


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _cursor(scope, position):
    payload = _json_bytes([scope, *position])
    signature = hmac.digest(_CURSOR_KEY, payload, "sha256")
    return base64.urlsafe_b64encode(signature + payload).rstrip(b"=").decode("ascii")


def _position(cursor, scope):
    if cursor is None:
        return (0, 0)
    if type(cursor) is not str or not 1 <= len(cursor) <= 256:
        raise ValueError("Invalid project cursor.")
    try:
        data = base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True)
        signature, payload = data[:32], data[32:]
        if not hmac.compare_digest(signature, hmac.digest(_CURSOR_KEY, payload, "sha256")):
            raise ValueError
        value = json.loads(payload)
        if (type(value) is not list or len(value) != 3 or value[0] != scope
                or any(type(n) is not int or not 0 <= n <= MAX_PROJECT_BYTES for n in value[1:])
                or _cursor(scope, value[1:]) != cursor):
            raise ValueError
        return tuple(value[1:])
    except (ValueError, UnicodeError, binascii.Error):
        raise ValueError("Invalid or stale project cursor.") from None


def _path(path):
    relative_path_parts(path)
    return path


def _text(value, limit):
    if type(value) is not str or len(value) > limit:
        raise ValueError("Invalid project text.")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise ValueError("Invalid project text.") from None
    if size > limit or "\0" in value:
        raise ValueError("Invalid project text.")
    return size


@dataclass(frozen=True, slots=True)
class ProjectSnapshot:
    project_id: str
    files: tuple[tuple[str, str], ...]

    def __post_init__(self):
        if not _text(self.project_id, 128):
            raise ValueError("A project identity is required.")
        if type(self.files) is not tuple or len(self.files) > MAX_FILES:
            raise ValueError("Too many project files.")
        total = 0
        names = set()
        for entry in self.files:
            if type(entry) is not tuple or len(entry) != 2:
                raise ValueError("Invalid project entry.")
            path, content = entry
            _path(path)
            folded = path.casefold()
            if folded in names:
                raise ValueError("Ambiguous project path.")
            names.add(folded)
            total += _text(content, MAX_FILE_BYTES)
        if total > MAX_PROJECT_BYTES:
            raise ValueError("Project exceeds its byte limit.")
        if any("/".join(path.split("/")[:i]) in names
               for path in names for i in range(1, len(path.split("/")))):
            raise ValueError("A project file is also a directory.")
        object.__setattr__(self, "files", tuple(sorted(self.files)))

    @classmethod
    def create(cls, project_id, files):
        if type(files) is not dict or len(files) > MAX_FILES:
            raise ValueError("Supply a bounded file dictionary.")
        return cls(project_id, tuple(files.items()))

    @property
    def digest(self):
        data = json.dumps([self.project_id, self.files], ensure_ascii=True,
                          separators=(",", ":")).encode("ascii")
        return hashlib.sha256(data).hexdigest()

    def content(self, path):
        _path(path)
        for name, text in self.files:
            if path == name:
                return text
        raise KeyError("Project file not found.")

    def file_hash(self, path):
        return hashlib.sha256(self.content(path).encode("utf-8")).hexdigest()

    def tree(self, prefix=""):
        if prefix:
            _path(prefix)
        return tuple(path for path, _ in self.files
                     if not prefix or path == prefix or path.startswith(prefix + "/"))

    def _page(self, operation, prefix, query, limit, max_bytes, cursor, entries):
        if type(prefix) is not str:
            raise ValueError("Invalid page prefix.")
        if prefix:
            _path(prefix)
        maximum = 50 if operation == "search" else 200
        if type(limit) is not int or not 1 <= limit <= maximum:
            raise ValueError("Invalid page limit.")
        if type(max_bytes) is not int or not 1024 <= max_bytes <= 16384:
            raise ValueError("Invalid page byte limit.")
        scope = hashlib.sha256(_json_bytes([self.digest, operation, prefix, query,
                                           limit, max_bytes])).hexdigest()
        start = _position(cursor, scope)
        iterator = iter(entries(start))
        current = next(iterator, None)
        items = []
        next_cursor = None
        while current is not None and len(items) < limit:
            item, position = current
            following = next(iterator, None)
            continuation = _cursor(scope, position) if following is not None else None
            candidate = items + [item]
            size = len(_json_bytes(dict(items=candidate, next_cursor=continuation)))
            if size > max_bytes:
                if not items:
                    raise ValueError("A project result exceeds the page byte limit.")
                break
            items = candidate
            next_cursor = continuation
            current = following
        return ProjectPage(tuple(items), next_cursor)

    def tree_page(self, prefix="", *, limit=100, max_bytes=8192, cursor=None):
        """Return sorted paths in a snapshot-bound page."""
        def entries(start):
            for index in range(start[0], len(self.files)):
                path = self.files[index][0]
                if not prefix or path == prefix or path.startswith(prefix + "/"):
                    yield path, (index + 1, 0)
        return self._page("tree", prefix, "", limit, max_bytes, cursor, entries)

    def glob_page(self, pattern, *, prefix="", limit=100, max_bytes=8192, cursor=None):
        """Match path components with *, ? and **, within the selected prefix."""
        if not _text(pattern, 256) or len(pattern.split("/")) > 64:
            raise ValueError("Invalid glob pattern.")
        parts = pattern.split("/")
        # Validate literal path syntax while allowing glob metacharacters.
        _path("".join("x" if char in "*?[]" else char for char in pattern))

        def matches(path):
            states = {0}
            for component in path.split("/"):
                expanded = set(states)
                for i in range(len(parts)):
                    if i in expanded and parts[i] == "**":
                        expanded.add(i + 1)
                states = {i if parts[i] == "**" else i + 1 for i in expanded
                          if i < len(parts) and (parts[i] == "**"
                          or fnmatch.fnmatchcase(component, parts[i]))}
                if not states:
                    return False
            for i in range(len(parts)):
                if i in states and parts[i] == "**":
                    states.add(i + 1)
            return len(parts) in states

        def entries(start):
            for index in range(start[0], len(self.files)):
                path = self.files[index][0]
                if (not prefix or path == prefix or path.startswith(prefix + "/")) and matches(path):
                    yield path, (index + 1, 0)
        return self._page("glob", prefix, pattern, limit, max_bytes, cursor, entries)

    def search_page(self, query, *, prefix="", limit=50, max_bytes=8192, cursor=None):
        """Return literal line matches, resuming at the next file and line."""
        if not _text(query, 256):
            raise ValueError("Invalid search.")

        def entries(start):
            for index in range(start[0], len(self.files)):
                path, content = self.files[index]
                if prefix and path != prefix and not path.startswith(prefix + "/"):
                    continue
                lines = content.splitlines()
                first = start[1] if index == start[0] else 0
                for line in range(first, len(lines)):
                    if query in lines[line]:
                        yield (path, line + 1, lines[line][:512]), (index, line + 1)
        return self._page("search", prefix, query, limit, max_bytes, cursor, entries)

    def read(self, path, start=1, end=None):
        lines = self.content(path).splitlines()
        if type(start) is not int or start < 1:
            raise ValueError("Invalid line range.")
        if end is not None and (type(end) is not int or end < start):
            raise ValueError("Invalid line range.")
        if end is None:
            end = max(start - 1, min(len(lines), start + 199))
        if (type(start) is not int or type(end) is not int or start < 1
                or end < start - 1 or end - start >= 200):
            raise ValueError("Invalid line range.")
        return tuple((i + 1, lines[i]) for i in range(start - 1, min(end, len(lines))))

    def search(self, query, *, max_hits=50):
        if not _text(query, 256) or type(max_hits) is not int or not 1 <= max_hits <= 50:
            raise ValueError("Invalid search.")
        hits = []
        for path, content in self.files:
            for line, text in enumerate(content.splitlines(), 1):
                if query in text:
                    hits.append((path, line, text[:512]))
                    if len(hits) == max_hits:
                        return tuple(hits)
        return tuple(hits)

    def symbols(self, path):
        tree = self._python_tree(path)
        return tuple((node.name, node.lineno, node.end_lineno)
                     for node in ast.walk(tree)
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))[:200]

    def _python_tree(self, path):
        if not path.endswith(".py"):
            raise ValueError("Python source required.")
        return ast.parse(self.content(path), filename=path)

    def diagnostics(self, path):
        try:
            self._python_tree(path)
        except SyntaxError as exc:
            return ((path, exc.lineno or 1, exc.offset or 1, exc.msg),)
        return ()

    def guidance(self, path):
        parts = relative_path_parts(path)
        names = ["AGENTS.md"] + ["/".join((*parts[:i], "AGENTS.md"))
                                 for i in range(1, len(parts))]
        contents = dict(self.files)
        result = tuple((name, contents[name]) for name in names if name in contents)
        sizes = [len(text.encode("utf-8")) for _, text in result]
        if any(size > 8192 for size in sizes) or sum(sizes) > 32768:
            raise ValueError("Project guidance exceeds its byte limit.")
        return result
