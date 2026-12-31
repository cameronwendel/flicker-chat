"""Opt-in, versioned SQLite workspace for explicitly supplied virtual files.

Use a dedicated side database. This module never opens host project paths.
Every mutation appends an immutable version and advances the head in one
durable SQLite transaction. Undo also advances the revision to prevent ABA.
"""
import json
import re
import sqlite3
from contextlib import contextmanager

from .projects import ProjectSnapshot
from .workspace_edits import EditConflict, EditPlan

_APP_ID = 0x464C4B50
_VERSION = 1
_TABLES = {"flicker_project_meta", "flicker_project_heads", "flicker_project_versions", "project_notes"}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
MAX_PROJECTS = 32
MAX_VERSIONS = 128
MAX_VERSION_BYTES = 2 * 1024 * 1024
MAX_STORE_BYTES = 16 * 1024 * 1024


class ProjectStoreError(RuntimeError):
    """The database is not a supported durable workspace store."""


class StoreConflict(EditConflict):
    """The expected workspace head or undo target no longer matches."""


def _id(project_id):
    if type(project_id) is not str or not _ID.fullmatch(project_id):
        raise ValueError("Invalid project identity.")
    return project_id


def _connection(db):
    if not isinstance(db, sqlite3.Connection):
        raise ProjectStoreError("A SQLite connection is required.")
    databases = db.execute("PRAGMA database_list").fetchall()
    if (any(row[1] not in ("main", "temp") for row in databases)
            or not any(row[1] == "main" and row[2] for row in databases)):
        raise ProjectStoreError("Use a dedicated file-backed database without attachments.")
    mode = db.execute("PRAGMA main.journal_mode").fetchone()[0].lower()
    sync = db.execute("PRAGMA main.synchronous").fetchone()[0]
    if mode not in ("delete", "truncate", "persist", "wal") or sync < 2:
        raise ProjectStoreError("Durable SQLite journaling and synchronization are required.")


@contextmanager
def _transaction(db):
    _connection(db)
    if db.in_transaction:
        raise ProjectStoreError("A workspace transaction must own its connection.")
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


def _objects(db):
    return {(kind, name) for kind, name in db.execute(
        "SELECT type,name FROM main.sqlite_master WHERE name NOT LIKE 'sqlite_%'")}


def _ensure(db):
    if db.execute("PRAGMA main.application_id").fetchone()[0] != _APP_ID:
        raise ProjectStoreError("Not a managed project database.")
    if _objects(db) != {("table", name) for name in _TABLES}:
        raise ProjectStoreError("Unexpected workspace database objects.")
    row = db.execute("SELECT version FROM flicker_project_meta WHERE singleton=1").fetchone()
    if row is None or row[0] != _VERSION:
        raise ProjectStoreError("Unsupported workspace schema.")


def install(db):
    """Initialize an empty side database or verify an existing workspace."""
    with _transaction(db):
        app_id = db.execute("PRAGMA main.application_id").fetchone()[0]
        if app_id == _APP_ID:
            _ensure(db)
            return
        if (app_id or _objects(db) or db.execute("PRAGMA main.user_version").fetchone()[0]):
            raise ProjectStoreError("Refusing to modify a non-workspace database.")
        db.execute("PRAGMA main.application_id = " + str(_APP_ID))
        db.execute("CREATE TABLE flicker_project_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL)")
        db.execute("INSERT INTO flicker_project_meta VALUES (1, ?)", (_VERSION,))
        db.execute("""CREATE TABLE flicker_project_heads (
            project_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, digest TEXT NOT NULL)""")
        db.execute("""CREATE TABLE flicker_project_versions (
            project_id TEXT NOT NULL, revision INTEGER NOT NULL, digest TEXT NOT NULL,
            content BLOB NOT NULL, undo_target INTEGER, operation TEXT NOT NULL,
            PRIMARY KEY(project_id, revision))""")
        db.execute("""CREATE TABLE project_notes(project_id TEXT NOT NULL, id TEXT NOT NULL,
            created_ns INTEGER NOT NULL, source TEXT, start INTEGER, end INTEGER,
            digest TEXT, content TEXT NOT NULL, PRIMARY KEY(project_id,id))""")


def _encode(snapshot):
    content = json.dumps(dict(snapshot.files), ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    if len(content) > MAX_VERSION_BYTES:
        raise ProjectStoreError("Workspace version exceeds its byte quota.")
    return content


def _decode(project_id, content, digest):
    if type(content) is not bytes or len(content) > MAX_VERSION_BYTES:
        raise ProjectStoreError("Invalid stored workspace content.")
    try:
        snapshot = ProjectSnapshot.create(project_id, json.loads(content))
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise ProjectStoreError("Invalid stored workspace content.") from None
    if snapshot.digest != digest:
        raise ProjectStoreError("Stored workspace digest does not match.")
    return snapshot


def _head(db, project_id):
    _id(project_id)
    row = db.execute("""SELECT h.revision,h.digest,v.digest,
                        CASE WHEN length(v.content) <= ? THEN v.content END, v.undo_target
                        FROM flicker_project_heads h JOIN flicker_project_versions v
                        ON v.project_id=h.project_id AND v.revision=h.revision
                        WHERE h.project_id=?""", (MAX_VERSION_BYTES, project_id)).fetchone()
    if row is None:
        raise KeyError("Unknown managed project.")
    revision_number, head_digest, version_digest, content, undo_target = row
    if (type(revision_number) is not int or not 0 <= revision_number < MAX_VERSIONS
            or head_digest != version_digest
            or (undo_target is not None and (type(undo_target) is not int
                                             or not 0 <= undo_target < revision_number))):
        raise ProjectStoreError("Inconsistent workspace history.")
    return revision_number, _decode(project_id, content, head_digest), undo_target


def load(db, project_id):
    _connection(db)
    _ensure(db)
    return _head(db, project_id)[1]


def revision(db, project_id):
    _connection(db)
    _ensure(db)
    return _head(db, project_id)[0]


def _append(db, snapshot, number, undo_target, operation):
    if number >= MAX_VERSIONS:
        raise ProjectStoreError("Workspace history quota reached.")
    content = _encode(snapshot)
    used = db.execute("SELECT coalesce(sum(length(content)),0) FROM flicker_project_versions").fetchone()[0]
    if used + len(content) > MAX_STORE_BYTES:
        raise ProjectStoreError("Workspace store byte quota reached.")
    db.execute("INSERT INTO flicker_project_versions VALUES (?,?,?,?,?,?)",
               (snapshot.project_id, number, snapshot.digest, content, undo_target, operation))


def create(db, project_id, files):
    _id(project_id)
    if type(files) is ProjectSnapshot:
        if files.project_id != project_id:
            raise ValueError("Project identities differ.")
        snapshot = files
    else:
        snapshot = ProjectSnapshot.create(project_id, files)
    with _transaction(db):
        _ensure(db)
        if db.execute("SELECT 1 FROM flicker_project_heads WHERE project_id=?", (project_id,)).fetchone():
            raise StoreConflict("Project already exists.")
        if db.execute("SELECT count(*) FROM flicker_project_heads").fetchone()[0] >= MAX_PROJECTS:
            raise ProjectStoreError("Workspace project quota reached.")
        _append(db, snapshot, 0, None, "create")
        db.execute("INSERT INTO flicker_project_heads VALUES (?,?,?)", (project_id, 0, snapshot.digest))
    return snapshot


def _expect(actual, expected):
    if type(expected) is not int or actual != expected:
        raise StoreConflict("Workspace revision changed.")


def _advance(db, snapshot, previous, undo_target, operation):
    number = previous + 1
    _append(db, snapshot, number, undo_target, operation)
    changed = db.execute("""UPDATE flicker_project_heads SET revision=?,digest=?
                            WHERE project_id=? AND revision=?""",
                         (number, snapshot.digest, snapshot.project_id, previous)).rowcount
    if changed != 1:
        raise StoreConflict("Workspace head changed.")


def apply(db, project_id, edit, *, expected_revision):
    if type(edit) is not EditPlan:
        raise ValueError("A reviewed edit plan is required.")
    with _transaction(db):
        _ensure(db)
        number, snapshot, _ = _head(db, project_id)
        _expect(number, expected_revision)
        updated = edit.apply(snapshot)
        _advance(db, updated, number, number, "apply")
    return updated


def undo(db, project_id, expected_digest, *, expected_revision):
    with _transaction(db):
        _ensure(db)
        number, snapshot, target = _head(db, project_id)
        _expect(number, expected_revision)
        if snapshot.digest != expected_digest or target is None:
            raise StoreConflict("Workspace undo target changed or is unavailable.")
        row = db.execute("""SELECT digest, CASE WHEN length(content) <= ? THEN content END, undo_target
                            FROM flicker_project_versions WHERE project_id=? AND revision=?""",
                         (MAX_VERSION_BYTES, project_id, target)).fetchone()
        if row is None or (row[2] is not None and
                           (type(row[2]) is not int or not 0 <= row[2] < target)):
            raise ProjectStoreError("Invalid workspace undo history.")
        restored = _decode(project_id, row[1], row[0])
        _advance(db, restored, number, row[2], "undo")
    return restored
