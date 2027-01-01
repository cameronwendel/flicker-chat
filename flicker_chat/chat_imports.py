"""Local, read-only external conversations. Never insert source text into turns."""
import hashlib
import json
import secrets
import threading
import time
import uuid

from . import chat_formats, chat_projects


def install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS imported_chats(
        id TEXT PRIMARY KEY, batch TEXT NOT NULL, imported_ms INTEGER NOT NULL,
        account TEXT NOT NULL, provider TEXT NOT NULL, identity TEXT NOT NULL,
        digest TEXT NOT NULL, file_digest TEXT NOT NULL, position INTEGER NOT NULL,
        parser INTEGER NOT NULL, title TEXT NOT NULL, count INTEGER NOT NULL, payload TEXT NOT NULL,
        UNIQUE(account,provider,identity,digest)
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS import_batches ON imported_chats(batch)")
    # Keep the restriction even when the linked source disappears.
    db.execute("""CREATE TABLE IF NOT EXISTS local_context(
        thread TEXT PRIMARY KEY REFERENCES threads(id) ON DELETE CASCADE,
        kind TEXT NOT NULL CHECK(kind IN ('import','cross')),
        source TEXT REFERENCES imported_chats(id) ON DELETE SET NULL, position INTEGER
    )""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS detach_import BEFORE DELETE ON imported_chats BEGIN
        UPDATE threads SET trace=NULL WHERE id IN (SELECT thread FROM local_context WHERE source=OLD.id);
    END""")
    # The DELETE trigger protects pre-upgrade receipts when their origin is removed.
    for action, row in (("INSERT", "NEW"), ("DELETE", "OLD")):
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS restrict_cross_{action}
            AFTER {action} ON cross_answer_evidence BEGIN
            INSERT OR IGNORE INTO local_context(thread,kind)
                SELECT id,'cross' FROM threads WHERE id={row}.thread;
        END""")


def available(db):
    return bool(db.execute("SELECT 1 FROM sqlite_schema WHERE name='local_context' AND type='table'").fetchone())


def restricted(db, key):
    if not key or not available(db):
        return False
    project = chat_projects.local_restriction(db, key)
    if project is not None:
        return project or bool(db.execute("SELECT 1 FROM local_context WHERE thread=? AND kind='import'", (key,)).fetchone())
    if db.execute("SELECT 1 FROM local_context WHERE thread=?", (key,)).fetchone():
        return True
    return bool(db.execute("SELECT 1 FROM sqlite_schema WHERE name='cross_answer_evidence'").fetchone()
                and db.execute("SELECT 1 FROM cross_answer_evidence WHERE thread=? LIMIT 1", (key,)).fetchone())


def check_hosted(db, key):
    if restricted(db, key):
        raise ValueError("This chat used local-only sources. Choose a local model or start a new chat.")


def imported_thread(db, key):
    return bool(key and available(db) and db.execute(
        "SELECT 1 FROM local_context WHERE thread=? AND kind='import'", (key,)).fetchone())


def _digest(payload):
    return hashlib.sha256(payload.encode()).hexdigest()


def _decode(row):
    if _digest(row["payload"]) != row["digest"]:
        raise ValueError("Imported source changed. Remove and reimport the conversation.")
    return json.loads(row["payload"])


def linked(db, key):
    if not key or not available(db):
        return None
    row = db.execute("""SELECT i.*, c.position AS slot FROM local_context c
                     JOIN imported_chats i ON i.id=c.source WHERE c.thread=?""", (key,)).fetchone()
    if row is None:
        return None
    message = _decode(row)["messages"][row["slot"]]
    return dict(provider=row["provider"], title=row["title"], role=message["role"],
                text=message["text"], source=row["id"], message=message["id"], digest=row["digest"])


def reference(db, key):
    item = linked(db, key)
    return {k: item[k] for k in ("source", "message", "digest")} if item else None


def continue_local(db, ident, message_id):
    from . import memory
    chat = read(db, ident)
    for index, message in enumerate(chat["messages"]):
        if message["id"] == message_id and message["text"].strip():
            key = memory.create(db, "Local continuation")
            db.execute("INSERT INTO local_context VALUES (?,'import',?,?)", (key, ident, index))
            return key
    raise ValueError("Choose an imported text message.")


def _account(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 64 or not value.isprintable():
        raise ValueError("Use a short printable source account label.")
    return value.strip()


def prepare(raw, account):
    account = _account(account)
    file_digest = hashlib.sha256(raw).hexdigest()
    records = []
    size = 0
    for position, item in enumerate(chat_formats.parse(raw)):
        # Native identity is independent of an optional external account label.
        record_account = "Flicker native" if item["provider"] == "Flicker Chat" else account
        transport_warnings = item.pop('transport_warnings', [])
        payload = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        size += len(payload.encode())
        if size > 64 * 1024 * 1024:
            raise ValueError("Normalized conversations exceed the import limit.")
        digest = _digest(payload)
        identity = "id:" + item["external_id"] if item["external_id"] else "content:" + digest
        records.append(dict(account=record_account, provider=item["provider"], identity=identity,
                            digest=digest, file_digest=file_digest, position=position, parser=1,
                            title=item["title"] or "Untitled", count=len(item["messages"]), payload=payload,
                            transport_warnings=transport_warnings))
    if not records:
        raise ValueError("No supported chats found.")
    return records


def describe(db, records):
    seen = {}
    chats = []
    for index, row in enumerate(records):
        key = row["account"], row["provider"], row["identity"]
        if key not in seen:
            seen[key] = {r[0] for r in db.execute(
                "SELECT digest FROM imported_chats WHERE account=? AND provider=? AND identity=?", key)}
        versions = seen[key]
        status = "duplicate" if row["digest"] in versions else "conflict" if versions else "new"
        versions.add(row["digest"])
        chats.append(dict(index=index, account=row["account"], provider=row["provider"],
                          title=row["title"], count=row["count"], status=status,
                          warnings=json.loads(row["payload"])["warnings"] + row.get("transport_warnings", [])))
    return chats


def save(db, records, selected):
    """Caller holds a write transaction. Retries never overwrite source versions."""
    if (not isinstance(selected, list) or not selected or len(selected) > len(records)
            or any(type(i) is not int or not 0 <= i < len(records) for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("Select one or more previewed conversations.")
    batch = uuid.uuid4().hex
    now = time.time_ns() // 1000000
    count = 0
    for i in selected:
        count += db.execute("""INSERT INTO imported_chats
            (id,batch,imported_ms,account,provider,identity,digest,file_digest,position,parser,title,count,payload)
            VALUES (:id,:batch,:now,:account,:provider,:identity,:digest,:file_digest,:position,:parser,:title,:count,:payload)
            ON CONFLICT(account,provider,identity,digest) DO NOTHING""",
            dict(records[i], id=uuid.uuid4().hex, batch=batch, now=now)).rowcount
    return dict(batch=batch, imported=count, skipped=len(selected)-count)


_SUMMARY = "id,title,provider,account,count,batch,imported_ms"


def search(db, query="", offset=0):
    if not isinstance(query, str) or len(query) > 512 or type(offset) is not int or not 0 <= offset < 2**63:
        raise ValueError("Invalid import search.")
    term = query.strip().casefold()
    matches, total = [], 0
    fields = _SUMMARY + (",payload,digest" if term else "")
    for row in db.execute(f"SELECT {fields} FROM imported_chats ORDER BY imported_ms DESC,rowid DESC"):
        if term and not any(term in row[name].casefold() for name in ("title", "provider", "account")):
            if not any(term in m["text"].casefold() for m in _decode(row)["messages"]):
                continue
        if offset <= total < offset + 50:
            matches.append({name: row[name] for name in _SUMMARY.split(",")})
        total += 1
    return dict(chats=matches, total=total)


def read(db, ident):
    row = db.execute("SELECT * FROM imported_chats WHERE id=?", (ident,)).fetchone()
    if not row:
        raise LookupError("Imported chat unavailable.")
    return dict(_decode(row), **{k: row[k] for k in ("id", "batch", "account", "imported_ms", "digest",
                                                    "file_digest", "position", "parser")})


def delete(db, data):
    fields = [k for k in ("id", "batch") if k in data]
    if len(fields) != 1 or not isinstance(data[fields[0]], str):
        raise ValueError("Select one imported chat or batch.")
    field, = fields
    return dict(deleted=db.execute(f"DELETE FROM imported_chats WHERE {field}=?", (data[field],)).rowcount)


class Previews:
    """One bounded, ephemeral upload per single-user server. Tokens are single use."""
    def __init__(self):
        self.lock = threading.Lock()
        self.upload_lock = threading.Lock()
        self.token = self.records = self.timer = None

    def _issue(self, records, seconds, session):
        self.session = session
        if self.timer:
            self.timer.cancel()
        self.records = records
        self.token = secrets.token_urlsafe(32)
        self.timer = threading.Timer(seconds, self._expire, (self.token,))
        self.timer.daemon = True
        self.timer.start()
        return self.token

    def _expire(self, token):
        with self.lock:
            if token == self.token:
                self.token = self.records = None

    def ticket(self, session=None):
        with self.lock:
            return self._issue(None, 60, session)

    def take(self, token, *, upload=False, session=None):
        with self.lock:
            if not token or token != self.token or session != self.session or upload != (self.records is None):
                raise ValueError("Import preview expired or replaced. Choose the file again.")
            records = self.records
            self.timer.cancel()
            self.token = self.records = None
            return records

    def stage(self, db, raw, account, session=None):
        records = prepare(raw, account)
        chats = describe(db, records)
        with self.lock:
            return dict(preview=self._issue(records, 600, session), chats=chats)
