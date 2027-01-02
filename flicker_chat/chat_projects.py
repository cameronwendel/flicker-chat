"""Project chat membership and editable text folders in the chat archive."""

import base64
import hashlib
import io
import re
import uuid
import zipfile

from . import recall
from .workspace import SensitivePath, relative_path_parts

TABLES = frozenset(("chat_projects", "project_chats", "project_files", "project_answer_files"))
MAX_PROJECTS = 32
MAX_FILES = 80
MAX_FILE_BYTES = 64 * 1024
MAX_PROJECT_BYTES = 512 * 1024
AREAS = ("reference", "working")
_IDENTIFIER = re.compile(r"[a-f0-9]{32}")


def install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS chat_projects(
        id TEXT PRIMARY KEY, name TEXT NOT NULL, memory TEXT NOT NULL
        CHECK(memory IN ('private','personal')), instructions TEXT NOT NULL,
        revision INTEGER NOT NULL DEFAULT 1
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS project_chats(
        thread TEXT PRIMARY KEY REFERENCES threads(id) ON DELETE CASCADE,
        project TEXT NOT NULL REFERENCES chat_projects(id) ON DELETE RESTRICT,
        local_only INTEGER NOT NULL DEFAULT 0 CHECK(local_only IN (0,1))
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS project_files(
        project TEXT NOT NULL REFERENCES chat_projects(id) ON DELETE CASCADE,
        area TEXT NOT NULL CHECK(area IN ('reference','working')),
        path TEXT NOT NULL, text TEXT NOT NULL, sha256 TEXT NOT NULL,
        PRIMARY KEY(project,area,path)
    )""")

    db.execute("""CREATE TABLE IF NOT EXISTS project_answer_files(
        thread TEXT NOT NULL, seq INTEGER NOT NULL, ordinal INTEGER NOT NULL,
        project TEXT NOT NULL REFERENCES chat_projects(id) ON DELETE CASCADE,
        area TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL,
        start INTEGER NOT NULL, end INTEGER NOT NULL,
        PRIMARY KEY(thread,seq,ordinal),
        FOREIGN KEY(thread,seq) REFERENCES turns(thread,seq) ON DELETE CASCADE
    )""")


def available(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='chat_projects'").fetchone() is not None


def _id(project):
    if not isinstance(project, str) or not _IDENTIFIER.fullmatch(project):
        raise ValueError("Choose a project.")
    return project


def _text(value, limit, message):
    if not isinstance(value, str) or len(value.encode()) > limit or "\0" in value:
        raise ValueError(message)
    return value


def _settings(data):
    name = _text(data.get("name"), 120, "Use a project name of at most 120 UTF-8 bytes.").strip()
    instructions = _text(data.get("instructions", ""), 1536, "Use at most 1,536 UTF-8 bytes of project instructions.").strip()
    mode = data.get("memory")
    if not name or mode not in ("private", "personal"):
        raise ValueError("Enter a project name and choose its memory scope.")
    return name, mode, instructions


def list_projects(db):
    if not available(db):
        return []
    return [dict(row) for row in db.execute("""SELECT id,name,memory,
        (SELECT count(*) FROM project_chats WHERE project=chat_projects.id) AS chats
        FROM chat_projects ORDER BY name COLLATE NOCASE, id""")]


def get(db, project):
    _id(project)
    if available(db):
        row = db.execute("SELECT * FROM chat_projects WHERE id=?", (project,)).fetchone()
        if row:
            return dict(row)
    raise LookupError("Project not found.")


def membership(db, thread):
    if thread and available(db):
        row = db.execute("SELECT project FROM project_chats WHERE thread=?", (thread,)).fetchone()
        return row["project"] if row else None


def bind(db, thread, project):
    get(db, project)
    db.execute("INSERT INTO project_chats(thread,project) VALUES(?,?)", (thread, project))


def local_restriction(db, thread):
    """Project-only receipts can be hosted. Personal-source use is sticky."""
    if thread and available(db):
        row = db.execute("SELECT local_only FROM project_chats WHERE thread=?", (thread,)).fetchone()
        if row is not None:
            return bool(row["local_only"])
    return None


def record_memory_boundary(db, thread, project, evidence):
    for ref in evidence:
        if ref.get("tier") != "cross":
            continue
        origin = ref["thread"]
        if membership(db, origin) != project or local_restriction(db, origin):
            db.execute("UPDATE project_chats SET local_only=1 WHERE thread=?", (thread,))
            return


def personal_clause(db, thread_column):
    # Callers supply a fixed, module-owned SQL identifier.
    return (f"{thread_column} NOT IN (SELECT thread FROM project_chats)"
            if available(db) else "1")


def scope(db, thread_column, project=None, *, personal=False):
    default = personal_clause(db, thread_column)
    if project is None:
        return default, ()
    mine = f"{thread_column} IN (SELECT thread FROM project_chats WHERE project=?)"
    return (f"({mine} OR {default})" if personal else mine), (project,)


def create(db, data):
    settings = _settings(data)
    if settings[1] == "personal" and data.get("personal_confirmed") is not True:
        raise ValueError("Confirm personal chat recall before enabling it.")
    install(db)
    if db.execute("SELECT count(*) FROM chat_projects").fetchone()[0] >= MAX_PROJECTS:
        raise ValueError("This archive already has 32 projects.")
    project = uuid.uuid4().hex
    db.execute("INSERT INTO chat_projects(id,name,memory,instructions) VALUES(?,?,?,?)", (project, *settings))
    _save_files(db, project, data.get("files", []))
    return project


def check_revision(db, project, revision):
    current = get(db, project)
    if type(revision) is not int or revision != current["revision"]:
        raise ValueError("Project changed. Reopen the project before continuing.")
    return current


def _advance(db, project):
    db.execute("UPDATE chat_projects SET revision=revision+1 WHERE id=?", (project,))


def update(db, project, data):
    current = check_revision(db, project, data.get("project_revision"))
    settings = _settings(data)
    if settings[1] == "personal" and current["memory"] != "personal" and data.get("personal_confirmed") is not True:
        raise ValueError("Confirm personal chat recall before enabling it.")
    db.execute("UPDATE chat_projects SET name=?,memory=?,instructions=? WHERE id=?", (*settings, project))
    _advance(db, project)


def forget_personal_links(db, project, data):
    """Remove direct personal-source receipts, retaining chats and restrictions."""
    check_revision(db, project, data.get("project_revision"))
    if data.get("confirmed") is not True:
        raise ValueError("Confirm forgetting personal links.")
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='cross_answer_evidence'").fetchone():
        db.execute("""DELETE FROM cross_answer_evidence
            WHERE thread IN (SELECT thread FROM project_chats WHERE project=?)
              AND source_thread NOT IN (SELECT thread FROM project_chats)""", (project,))
    db.execute("UPDATE chat_projects SET memory='private' WHERE id=?", (project,))
    _advance(db, project)


def files(db, project):
    return [dict(row) for row in db.execute("""SELECT area,path,sha256,
        length(CAST(text AS BLOB)) AS bytes FROM project_files
        WHERE project=? ORDER BY area,path""", (project,))]


def _file_identity(data):
    area, path = data.get("area"), data.get("path")
    if area not in AREAS:
        raise ValueError("Choose Reference or Working folder.")
    try:
        relative_path_parts(path)
    except SensitivePath:
        raise ValueError("Remove files whose paths are reserved for credentials or private data.") from None
    return area, path


def read_file(db, project, data):
    get(db, project)
    row = db.execute("SELECT area,path,text,sha256 FROM project_files WHERE project=? AND area=? AND path=?",
                     (project, *_file_identity(data))).fetchone()
    if not row:
        raise LookupError("Project file not found.")
    return dict(row)


def download_folder(db, project, area):
    get(db, project)
    if area not in AREAS:
        raise ValueError("Choose Reference or Working folder.")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for row in db.execute("SELECT path,text FROM project_files WHERE project=? AND area=? ORDER BY path",
                              (project, area)):
            relative_path_parts(row["path"])
            bundle.writestr(row["path"], row["text"])
    return dict(zip_base64=base64.b64encode(archive.getvalue()).decode("ascii"))


def save_sources(db, thread, seq, project):
    for ordinal, ref in enumerate(project["files"]):
        db.execute("""INSERT INTO project_answer_files
            (thread,seq,ordinal,project,area,path,sha256,start,end)
            VALUES(?,?,?,?,?,?,?,?,?)""",
                   (thread, seq, ordinal, project["id"], ref["area"], ref["path"], ref["sha256"], ref["start"], ref["end"]))


def attach_sources(db, thread, turns):
    if not turns or not available(db):
        return
    by_seq = {row["seq"]: row for row in turns}
    placeholders = ",".join("?" for _ in turns)
    results = db.execute(f"""SELECT a.seq,a.project,a.area,a.path,a.sha256,a.start,a.end,
        f.sha256 IS NULL OR f.sha256 != a.sha256 AS stale
        FROM project_answer_files a LEFT JOIN project_files f
          ON f.project=a.project AND f.area=a.area AND f.path=a.path
        WHERE a.thread=? AND a.seq IN ({placeholders})
        ORDER BY a.seq,a.ordinal""", (thread, *by_seq))
    for row in results:
        source = dict(row)
        source["stale"] = bool(source["stale"])
        by_seq[source.pop("seq")].setdefault("project_sources", []).append(source)


def _check_file_paths(paths):
    for path in paths:
        parts = path.split("/")
        if any("/".join(parts[:i]) in paths for i in range(1, len(parts))):
            raise ValueError("A folder and a file cannot share the same path.")


def _save_files(db, project, entries, *, overwrite=False):
    if not isinstance(entries, list) or len(entries) > MAX_FILES:
        raise ValueError("Select up to 80 text files.")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid project file.")
        area, path = _file_identity(entry)
        text = _text(entry.get("text"), MAX_FILE_BYTES, "Use UTF-8 text files up to 64 KB each.")
        if (area, path) in seen:
            raise ValueError("Each file needs a unique path within its folder.")
        seen.add((area, path))
        present = db.execute("SELECT 1 FROM project_files WHERE project=? AND area=? AND path=?",
                             (project, area, path)).fetchone()
        if present and not (overwrite and area == "working"):
            raise ValueError("A file at that path already exists. Edit it in Working folder or remove it first.")
        db.execute("""INSERT INTO project_files VALUES(?,?,?,?,?)
            ON CONFLICT(project,area,path) DO UPDATE SET text=excluded.text,sha256=excluded.sha256""",
                   (project, area, path, text, hashlib.sha256(text.encode()).hexdigest()))
    for area in AREAS:
        paths = {row[0] for row in db.execute("SELECT path FROM project_files WHERE project=? AND area=?", (project, area))}
        _check_file_paths(paths)
    count, size = db.execute("""SELECT count(*),coalesce(sum(length(CAST(text AS BLOB))),0)
        FROM project_files WHERE project=?""", (project,)).fetchone()
    if count > MAX_FILES or size > MAX_PROJECT_BYTES:
        raise ValueError("A project can hold up to 80 files and 512 KB of text.")


def change_files(db, project, data, action):
    check_revision(db, project, data.get("project_revision"))
    if action == "add-files":
        _save_files(db, project, data.get("files"))
    elif action == "edit-file":
        entry = dict(area="working", path=data.get("path"), text=data.get("text"))
        _save_files(db, project, [entry], overwrite=True)
    elif action == "remove-file":
        if not db.execute("DELETE FROM project_files WHERE project=? AND area=? AND path=?",
                          (project, *_file_identity(data))).rowcount:
            raise LookupError("Project file not found.")
    else:
        raise LookupError("Unknown file action.")
    _advance(db, project)


def excerpts(db, project, query, selected=None):
    """Return bounded slices of project text. Paths are labels, never host paths."""
    if selected is not None:
        if not isinstance(selected, list) or len(selected) > 2 or any(not isinstance(f, dict) for f in selected):
            raise ValueError("Choose up to two project files.")
        rows = [read_file(db, project, f) for f in selected]
        if any(row["sha256"] != selection.get("sha256") for row, selection in zip(rows, selected)):
            raise ValueError("An attached file changed. Reopen the file to attach its current version.")
        if len({(row["area"], row["path"]) for row in rows}) != len(rows):
            raise ValueError("Choose different project files.")
        if any(not row["text"].strip() for row in rows):
            raise ValueError("An attached project file is empty.")
    else:
        terms = {word for word in recall._words(query) if len(word) >= 3 and word not in recall._GENERIC}
        rows = []
        if terms:
            ranked = []
            for row in db.execute("SELECT area,path,text,sha256 FROM project_files WHERE project=?", (project,)):
                # Only opted-in workflow files are excluded; legacy project files retain recall.
                from . import project_workflows
                if project_workflows.is_workflow_file(row["area"], row["path"], row["text"]):
                    continue
                path_terms = set(recall._words(row["path"]))
                text_terms = set(recall._words(row["text"]))
                score = 4 * len(terms & path_terms) + len(terms & text_terms)
                if score:
                    ranked.append((-score, row["area"], row["path"], dict(row)))
            rows = [row for _, _, _, row in sorted(ranked)[:2]]

    results = []
    for row in rows:
        text = row.pop("text")
        # Favor the first line that mentions the request, with surrounding code.
        words = list(dict.fromkeys(w for w in recall._words(query) if len(w) >= 3 and w not in recall._GENERIC))[:16]
        match = re.search(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", text, re.I) if words else None
        start = max(0, match.start() - 160) if match else 0
        end = min(start + 540, len(text))
        results.append(dict(row, start=start, end=end, text=text[start:end]))
    return results
