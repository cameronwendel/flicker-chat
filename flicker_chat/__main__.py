"""Run the Flicker Chat loopback app with python3 -m flicker_chat."""

import argparse
import hashlib
import json
import mimetypes
import sqlite3
import sys
import tempfile
import threading
import time
from contextlib import closing, contextmanager, nullcontext
from functools import lru_cache
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from . import archive, audit, backup, calibration, chat_formats, chat_imports, chat_projects, chat_trace, privacy_policy, project_previews
from . import knowledge, ledger, memory, oauth, providers, recall, routing, semantic
from .settings import Connection, EmbeddingConnection, Sessions, KEY_NAMES, control_support

STATIC = Path(__file__).parent / "static"
STUDIES = Path(__file__).resolve().parent.parent / "case_studies"
SCHEMA_VERSION = 3
_REQUEST_TIMEOUT = 30
_LEGACY_EMBEDDINGS = """CREATE TABLE embeddings(
    turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    model TEXT NOT NULL, port INTEGER NOT NULL, vector BLOB NOT NULL,
    PRIMARY KEY(turn_id, model, port)
)"""


def study_report():
    # Only serve the checked-in synthetic examples, never an arbitrary local path.
    report = json.loads((STUDIES / "examples/granite-revised.json").read_text(encoding="utf8"))
    fixtures = {case["id"]: case for file in (STUDIES / "fixtures").glob("*.json")
                for case in [json.loads(file.read_text(encoding="utf8"))]}
    for case in report["cases"]:
        example = fixtures[case["id"]]
        case["question"] = example["query"]
        case["source_notes"] = [text for name, text, _ in example["archive"] if name in example["required"]]
    return report


def state(db, key, config, embedding, *, cross_chat=False, project_id=None):
    if key:
        project_id = chat_projects.membership(db, key)
    project = chat_projects.get(db, project_id) if project_id else None
    scope, params = chat_projects.scope(db, "threads.id", project_id)
    threads = [dict(r) for r in db.execute(f"""
        SELECT id, title, sample,
            (SELECT id FROM turns WHERE thread=threads.id ORDER BY seq DESC LIMIT 1) AS latest
        FROM threads WHERE {scope} ORDER BY latest DESC, rowid DESC
    """, params)]
    if not key and threads:
        key = threads[0]["id"]
    trace = memory.thread(db, key)["trace"] if key else None
    status = None
    if cross_chat and embedding.settings:
        status = dict(db.execute("""SELECT coalesce(sum(through_seq-done_seq),0) AS pending,
                                   count(*) FILTER (WHERE retry_at<0) AS blocked
                                   FROM vector_jobs WHERE space=?""",
                                 (semantic.archive_space(embedding.settings),)).fetchone())
    pool = config.pool
    routes = pool.view() if pool else None
    connection = config.public()
    if routes and routes["next_index"] is not None:
        config = pool.routes[routes["next_index"]].config
        connection = dict(config.public(), revision=connection["revision"])
    archive_path = db.execute("PRAGMA database_list").fetchone()[2]
    archive_scope = hashlib.sha256(archive_path.encode()).hexdigest() if archive_path else None
    return dict(threads=threads, current=key, archive_scope=archive_scope,
                project={field: project[field] for field in ("id", "name", "memory", "revision")} if project else None,
                trace=json.loads(trace) if trace else None,
                routing=routes, effort=routes["effort"] if routes else config.controls.reasoning_effort or "",
                effort_choices=routes["effort_choices"] if routes else connection.get("effort_choices", []),
                cross_chat=cross_chat, archive_status=status,
                local_only=chat_imports.restricted(db, key),
                import_linked=chat_imports.imported_thread(db, key),
                imported_context=chat_imports.linked(db, key),
                control_support=control_support(),
                turns=memory.history(db, key) if key else [], model=config.model, budget=config.budget.limit,
                connection=connection, embedding=embedding.settings, embedding_revision=embedding.revision,
                vector_status=semantic.status(db, key, embedding.settings) if key and embedding.settings else None,
                followups=ledger.followups(db, key) if key else [],
                retained=memory.retained_passages(db, key) if key else [],
                pins=knowledge.pins(db, key, include_inactive=True) if key else [],
                knowledge=knowledge.list_items(db, key) if key else [],
                knowledge_links=knowledge.list_links(db, key) if key else [],
                links=ledger.links(db, key) if key else {})


@contextmanager
def _open_archive(admission):
    admission.assert_identity()
    with closing(memory.connect(admission.path.as_uri() + "?mode=rw", uri=True)) as db:
        admission.assert_identity()
        yield db


class Handler(BaseHTTPRequestHandler):
    timeout = _REQUEST_TIMEOUT

    def reply(self, body, status=200, mime="application/json", *, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'")
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return (host in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
                and (origin is None or origin == "http://" + host))

    def log_message(self, format, *args):
        # Request lines, including invalid paths and query strings, can
        # contain credentials or private text. Diagnostics are explicit.
        return

    def oauth_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def oauth_callback(self, raw_query):
        flow = getattr(self.server, "oauth", None)
        if flow is None or not self.oauth_host():
            return self.reply(b"{}", 403)
        headers = []
        ok = False
        try:
            query = oauth.parse_callback(raw_query)
            name = oauth.cookie_name(query["state"])
            cookies = SimpleCookie(self.headers.get("Cookie", ""))
            if name in cookies and cookies[name].value.isascii():
                with providers.use_transport_policy(self.server.transport_policy):
                    ok = flow.finish(query, cookies[name].value)
                headers.append(("Set-Cookie", f"{name}=; Path={oauth.CALLBACK}; Max-Age=0; HttpOnly; SameSite=Lax"))
        except (ValueError, RuntimeError, CookieError):
            pass
        headers.append(("Location", "/auth/complete" if ok else "/auth/failed"))
        self.reply(b"", 303, headers=headers)

    def do_GET(self):
        if not self.allowed():
            return self.reply(b"{}", 403)
        path, _, query = self.path.partition("?")
        if path == oauth.CALLBACK:
            return self.oauth_callback(query)
        if self.path in {"/auth/complete", "/auth/failed"}:
            message = ("Provider connected. Return to Flicker Chat."
                       if self.path == "/auth/complete" else
                       "Provider sign-in did not complete. Return to Flicker Chat and try again.")
            return self.reply(message.encode("utf-8"), mime="text/plain")
        if self.path == "/studies.json":
            return self.reply(memory.encode(study_report()))
        name = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css",
                "/routing.js": "routing.js", "/routing.css": "routing.css",
                "/projects.js": "projects.js", "/skills.js": "skills.js",
                "/managed-edits.js": "managed-edits.js"}.get(self.path)
        if name is None:
            return self.reply(b"{}", 404)
        self.reply((STATIC / name).read_bytes(), mime=mimetypes.guess_type(name)[0])

    def import_upload(self, size):
        if not 0 < size <= chat_formats.MAX_BYTES:
            raise ValueError("Choose a nonempty file up to 32 MiB.")
        previews = self.server.previews
        session = self.headers.get("X-Import-Session")
        self.server.sessions.get(session)
        if not previews.upload_lock.acquire(blocking=False):
            raise ValueError("Another import is in progress.")
        try:
            previews.take(self.headers.get("X-Import-Ticket"), upload=True, session=session)
            account = unquote(self.headers.get("X-Import-Account", "default"), errors="strict")
            raw = bytes(self.read_body(size))
            with _open_archive(self.server.admission) as db:
                result = previews.stage(db, raw, account, session)
            return self.reply(memory.encode(result))
        finally:
            previews.upload_lock.release()

    def do_POST(self):
        upload = self.path == "/api/import-preview"
        private = self.path.startswith(("/api/routing", "/api/chat-selection", "/api/projects", "/api/import", "/api/traces", "/api/chat-export", "/api/privacy"))
        mime = "application/octet-stream" if upload else "application/json"
        if (not self.allowed() or self.headers.get_content_type() != mime or
                (private and (not self.headers.get("Origin") or self.headers.get("Transfer-Encoding")
                              or len(self.headers.get_all("Content-Length", [])) != 1))):
            return self.reply(b"{}", 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if upload:
                try:
                    return self.import_upload(size)
                except TimeoutError:
                    self.close_connection = True
                    return self.reply(memory.encode({"error": "Import upload timed out."}), 408)
            if not 0 < size <= 1_048_576:
                raise ValueError("Request exceeds the size limit.")
            try:
                body = self.read_body(size)
            except TimeoutError:
                self.close_connection = True
                return self.reply(memory.encode({"error": "The request body timed out."}), 408)
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            if self.path in {"/api/oauth/start", "/api/oauth/status", "/api/oauth/cancel",
                             "/api/oauth/disconnect", "/api/oauth/models", "/api/oauth/check"}:
                return self.oauth_post(data)
            with providers.use_transport_policy(self.server.transport_policy), _open_archive(self.server.admission) as db:
                owner = getattr(self.server, "owner", None)
                dispatch = None
                if owner:
                    def revision():
                        config = self.server.sessions.get(data.get("session"))
                        return config.revision + ":" + self.server.embedding.revision
                    dispatch = owner.for_call(self.path, data.get("thread"), revision)
                with providers.use_dispatch(dispatch):
                    result = self.dispatch(db, data)
            self.reply(memory.encode(result))
        except (TypeError, KeyError, UnicodeError, OverflowError, RecursionError):
            self.reply(memory.encode({"error": "Invalid request data."}), 400)
        except ValueError as exc:
            self.reply(memory.encode({"error": str(exc)}), 400)
        except LookupError as exc:
            self.reply(memory.encode({"error": str(exc)}), 404)
        except RuntimeError as exc:
            self.reply(memory.encode({"error": str(exc)}), 503)
        except sqlite3.OperationalError:
            self.reply(memory.encode({"error": "The archive is unavailable."}), 503)

    def oauth_post(self, data):
        flow = getattr(self.server, "oauth", None)
        if (flow is None or getattr(self.server, "owner", None) or not self.oauth_host()
                or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}"):
            return self.reply(memory.encode({"error": "Provider sign-in requires the loopback address shown at startup."}), 403)
        headers = []
        with providers.use_transport_policy(self.server.transport_policy):
            if self.path == "/api/oauth/start":
                result, browser = flow.begin(data)
                name = oauth.cookie_name(result["state"])
                headers.append(("Set-Cookie", f"{name}={browser}; Path={oauth.CALLBACK}; "
                                              f"Max-Age={oauth.LIFETIME}; HttpOnly; SameSite=Lax"))
            elif self.path == "/api/oauth/status":
                result = flow.status(data.get("session"), data.get("state"))
            elif self.path == "/api/oauth/cancel":
                result = flow.cancel(data.get("session"), data.get("state"))
            elif self.path in {"/api/oauth/models", "/api/oauth/check"}:
                result = flow.chatgpt(data, test=self.path == "/api/oauth/check")
            else:
                result = flow.disconnect(data)
        return self.reply(memory.encode(result), headers=headers)

    def read_body(self, size):
        deadline = time.monotonic() + _REQUEST_TIMEOUT
        original_timeout = self.connection.gettimeout()
        data = bytearray()
        try:
            while len(data) < size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                self.connection.settimeout(remaining)
                chunk = self.rfile.read1(size - len(data))
                if not chunk:
                    raise ValueError("The request body ended before its declared length.")
                data.extend(chunk)
        finally:
            self.connection.settimeout(original_timeout)
        return data

    def archive_action(self, db, data, key, config, session, cross_chat):
        path = self.path
        if path == "/api/chat-export":
            from . import privacy
            with db:
                db.execute("BEGIN")
                return dict(chat=privacy.export_chat(db, key))
        if not chat_imports.available(db) or not chat_trace.available(db):
            raise ValueError("Imports and diagnostics need a new archive. Keep the existing agent pair intact.")
        if path == "/api/import-ticket":
            return dict(ticket=self.server.previews.ticket(session))
        if path == "/api/import-cancel":
            self.server.previews.take(data.get("preview"), session=session)
            return dict(cancelled=True)
        if path == "/api/imports":
            return chat_imports.search(db, data.get("query", ""), data.get("offset", 0))
        if path == "/api/import-read":
            return dict(chat=chat_imports.read(db, data["id"]))
        with self.server.writer, db:
            db.execute("BEGIN IMMEDIATE")
            if path in ("/api/privacy", "/api/privacy-update", "/api/privacy-export"):
                from . import privacy
                allowed = getattr(self.server, "store_preview", True)
                if path == "/api/privacy-update":
                    privacy_policy.update(db, data, allowed=allowed)
                else:
                    chat_trace.prune(db, time.time_ns() // 1_000_000)
                if path == "/api/privacy-export":
                    return dict(bundle=privacy.export_data(db, data.get("scopes")))
                return dict(inventory=privacy.inventory(db), policy=privacy_policy.read(db, allowed=allowed))
            if path == "/api/import-save":
                if data.get("authorized") is not True:
                    raise ValueError("Confirm that you have permission to keep these chats on this device.")
                records = self.server.previews.take(data.get("preview"), session=session)
                return chat_imports.save(db, records, data.get("selected"))
            if path == "/api/import-delete":
                return chat_imports.delete(db, data)
            if path == "/api/import-continue":
                key = chat_imports.continue_local(db, data["id"], data["message"])
                return state(db, key, config, self.server.embedding, cross_chat=cross_chat)
            if path == "/api/traces":
                return dict(attempts=chat_trace.recent(db))
            if path == "/api/traces-clear":
                privacy_policy.clear(db)
                return dict(cleared=True)
            raise LookupError("Unknown archive action.")

    def project_action(self, db, data):
        if getattr(self.server, "owner", None):
            raise ValueError("Projects are available in the ordinary chat archive.")
        action = self.path.removeprefix("/api/projects-")
        ident = data.get("project")
        with self.server.writer, db:
            db.execute("BEGIN IMMEDIATE")
            if action in ("workflow-status", "workflow-preview"):
                from . import project_workflows
                if action == "workflow-status":
                    return project_workflows.status(db, ident)
                changes = project_workflows.proposal(db, ident, data)
                return self.server.project_previews.stage(
                    db, session=data.get("session"), project=ident, revision=data.get("project_revision"),
                    changes=changes, kind="template")
            if action == "preview-apply":
                return self.server.project_previews.apply(db, data.get("session"), data,
                                                         model_revision=self.server.sessions.get(data.get("session")).revision)
            if action == "managed-undo":
                return self.server.project_previews.undo(db, data.get("session"), data)
            if action == "preview-cancel":
                return self.server.project_previews.cancel(data.get("session"), data)
            if action == "list":
                return dict(projects=chat_projects.list_projects(db))
            if action == "detail":
                return dict(project=chat_projects.get(db, ident), files=chat_projects.files(db, ident))
            if action == "file":
                return chat_projects.read_file(db, ident, data)
            if action == "download":
                return chat_projects.download_folder(db, ident, data.get("area"))
            if action == "create":
                ident = chat_projects.create(db, data)
                key = memory.create(db)
                chat_projects.bind(db, key, ident)
                return dict(project=ident, thread=key)
            if action == "settings":
                chat_projects.update(db, ident, data)
            elif action == "forget-personal-links":
                chat_projects.forget_personal_links(db, ident, data)
            elif action in ("add-files", "edit-file", "remove-file"):
                chat_projects.change_files(db, ident, data, action)
            elif action == "delete":
                chat_projects.check_revision(db, ident, data.get("project_revision"))
                if data.get("confirmed") is not True:
                    raise ValueError("Confirm deletion of all project chats and files.")
                keys = db.execute("SELECT thread FROM project_chats WHERE project=?", (ident,)).fetchall()
                for row in keys:
                    memory.delete(db, row["thread"])
                db.execute("DELETE FROM chat_projects WHERE id=?", (ident,))
                return dict(deleted=True)
            else:
                raise LookupError("Unknown project action.")
            return dict(project=chat_projects.get(db, ident), files=chat_projects.files(db, ident))

    def dispatch(self, db, data):
        cross_chat = getattr(self.server, "cross_chat", False)
        key = data.get("thread")
        if key is not None and not isinstance(key, str):
            raise ValueError("Invalid conversation.")
        session = data.get("session")
        sessions = self.server.sessions
        config = sessions.get(session)
        if self.path in ("/api/projects-skill-propose", "/api/projects-managed-propose"):
            from . import skill_proposals
            return skill_proposals.stage(self.server, db, data, managed=self.path == "/api/projects-managed-propose")
        if self.path.startswith("/api/projects-"):
            return self.project_action(db, data)
        if self.path.startswith(("/api/import", "/api/traces", "/api/chat-export", "/api/privacy")):
            return self.archive_action(db, data, key, config, session, cross_chat)
        if self.path == "/api/rehearsal" and getattr(self.server, "owner", None):
            from . import worker
            if self.server.rehearsal.failure:
                raise RuntimeError("Rehearsal paused. Verify the archive and audit log.")
            self.server.rehearsal.verify()
            envelope = {"session", "thread", "revision", "embedding_revision"}
            result = worker.request(db, {k: v for k, v in data.items() if k not in envelope})
            if data["operation"] in ("submit", "resume"):
                self.server.rehearsal.signal.set()
            return result
        if self.path == "/api/search":
            fields = ("query", "scope", "match", "date_from", "date_to", "zone", "undated", "offset", "sort")
            with db:
                db.execute("BEGIN")
                return archive.search(db, key, project=data.get("open_project"),
                                      **{name: data[name] for name in fields if name in data})
        if self.path == "/api/around":
            with db:
                db.execute("BEGIN")
                return archive.around(db, key, int(data["seq"]))
        if self.path == "/api/source":
            row = memory.source(db, key, int(data["id"]))
            row["pair"] = recall.pair(db, key, row["id"])
            return row
        if self.path == "/api/history":
            return memory.history(db, key, int(data["before"]))
        if self.path == "/api/state":
            with db:
                db.execute("BEGIN")
                result = state(db, key, config, self.server.embedding, cross_chat=cross_chat,
                               project_id=data.get("open_project"))
                flow = getattr(self.server, "oauth", None)
                result["routing_available"] = not (getattr(self.server, "owner", None) or
                    getattr(getattr(self.server, "options", None), "offline_only", False))
                if flow is not None and self.oauth_host():
                    result["oauth_providers"] = list(flow.drivers)
                if getattr(self.server, "owner", None):
                    result["agent_mode"] = True
                return result
        if self.path == "/api/models":
            if data.get("provider") != "local":
                raise ValueError("Discovery is available only for local models.")
            return providers.local_models(data["port"], config.credential(data))
        if self.path == "/api/calibrate-embedding":
            selection = data["embedding"]
            if not isinstance(selection, dict):
                raise ValueError("Invalid embedding settings.")
            selection = {name: selection[name] for name in ("model", "port", "profile", "revision", "threshold")}
            return calibration.calculate(selection, data["examples"])
        if self.path == "/api/routing-preview":
            with self.server.writer, db:
                db.execute("BEGIN")
                config = sessions.get(session)
                if data.get("revision") != config.revision or config.pool is None:
                    raise ValueError("Model settings changed. Reload before sending.")
                if key:
                    memory.thread(db, key)
                flags = routing.shape(db, key, data.get("text"))
                scores = routing.preference_scores(config.pool, data.get("adaptive_preferences"), flags)
                view = config.pool.view(scores if config.pool.mode == "adaptive" else None)
                return dict(shapes=flags, routing=view)
        if self.path == "/api/send":
            from . import send
            # Track only in-flight readers. Under the writer, every mutation
            # invalidates the corresponding readers, including correction undo.
            generation = None
            readers = getattr(self.server, "readers", None)
            original = key
            if key and readers is not None:
                with self.server.writer:
                    counter = readers.setdefault(key, [0, 0])
                    counter[1] += 1
                def generation():
                    return counter[0]
            live_preview = {}
            try:
                key, config, snapshot = send.perform(
                    db, self.server.writer, lambda: (sessions.get(session), self.server.embedding),
                    key, data, generation=generation,
                    associations=getattr(self.server, "association_pilot", False),
                    store_preview=getattr(self.server, "store_preview", True), live_preview=live_preview,
                    cross_chat=cross_chat)
            finally:
                if generation is not None:
                    with self.server.writer:
                        counter[1] -= 1
                        if not counter[1]:
                            del readers[original]
            with db:
                db.execute("BEGIN")
                result = state(db, key, config, snapshot, cross_chat=cross_chat)
                # This response can show the just-sent request without creating
                # another copy in SQLite. Never attach it to a different turn.
                if live_preview and result["turns"] and result["turns"][-1]["seq"] == live_preview["seq"]:
                    result["trace"] = live_preview
                return result
        with self.server.writer, db:
            config = sessions.get(session)
            snapshot = self.server.embedding
            if data.get("revision") != config.revision:
                raise ValueError("Model settings changed. Reload before sending another message.")
            if (self.path == "/api/embedding"
                    and data.get("embedding_revision") != snapshot.revision):
                raise ValueError("Embedding settings changed. Reload and check the local model and endpoint.")
            if self.path == "/api/embedding":
                selection = data.get("embedding")
                if selection is not None:
                    if not isinstance(selection, dict):
                        raise ValueError("Invalid embedding settings.")
                    selection = {name: selection[name] for name in ("model", "port", "profile", "revision", "threshold")}
                    semantic.validate_settings(**selection)
                if selection and key:
                    semantic.unblock(db, key, selection)
                if selection and cross_chat:
                    semantic.enqueue_archive(db, selection)
                    db.execute("""UPDATE vector_jobs SET retry_at=0, attempts=0, token=randomblob(16)
                                  WHERE space=? AND retry_at<0""", (semantic.archive_space(selection),))
                updated = EmbeddingConnection(selection)
                result = state(db, key, config, updated, cross_chat=cross_chat)
                self.server.embedding = updated
                return result
            if self.path in ("/api/routing", "/api/routing-disable", "/api/routing-members", "/api/chat-selection"):
                if self.path == "/api/routing":
                    if getattr(self.server, "owner", None) or getattr(getattr(self.server, "options", None), "offline_only", False):
                        raise ValueError("Hosted routing is unavailable in offline-only or agent mode.")
                    if config.pool is not None:
                        raise ValueError("Disable the active pool before replacing it.")
                    updated = routing.configure(data)
                elif self.path == "/api/chat-selection":
                    updated = routing.select(config, data)
                elif self.path == "/api/routing-members":
                    if config.pool is None:
                        raise ValueError("Configure a routing pool before choosing members.")
                    updated = config.pool.members(data.get("enabled"))
                else:
                    if config.pool is None:
                        raise ValueError("No routing pool is active.")
                    updated = Connection()
                sessions.set(session, updated)
                flow = getattr(self.server, "oauth", None)
                if flow is not None:
                    flow.settings_changed(session)
                return dict(routing=updated.pool.view() if updated.pool else None)
            if self.path == "/api/settings":
                if getattr(self.server, "owner", None) and data["provider"] not in ("offline", "local"):
                    raise ValueError("Agent mode only supports local models.")
                config = config.configure(data)
                if config.provider == "openai" and config.oauth is not None:
                    config.oauth.require_model(config.model)
                sessions.set(session, config)
                flow = getattr(self.server, "oauth", None)
                if flow is not None:
                    flow.settings_changed(session)
                return config.public()
            readers = getattr(self.server, "readers", None)
            if readers and key in readers and self.path != "/api/new":
                readers[key][0] += 1
            if self.path == "/api/followup":
                ledger.track(db, key, data["source_id"], data["kind"], data.get("resolved_by"))
            elif self.path == "/api/retain-passage":
                memory.confirm_passage(db, key, data["selection"])
            elif self.path == "/api/revoke-passage":
                memory.revoke_passage(db, key, data["passage_id"])
            elif self.path == "/api/knowledge-add":
                knowledge.add(db, key, data["source_id"], data["kind"], data["text"],
                              role=data.get("role"), start=data.get("start"), end=data.get("end"),
                              source_hash=data.get("source_hash"))
            elif self.path == "/api/pin-turn":
                knowledge.pin(db, key, data["source_id"], data.get("user_hash"), data.get("assistant_hash"))
            elif self.path == "/api/unpin-turn":
                knowledge.unpin(db, key, data["source_id"])
            elif self.path == "/api/knowledge-remove":
                knowledge.remove(db, key, data["item_id"])
            elif self.path == "/api/knowledge-link":
                knowledge.link(db, key, data["from_id"], data["to_id"], data["kind"])
            elif self.path == "/api/knowledge-unlink":
                knowledge.unlink(db, key, data["from_id"], data["to_id"], data["kind"])
            elif self.path == "/api/correct":
                if data["newer"] is None:
                    ledger.undo(db, key, data["older"])
                else:
                    ledger.supersede(db, key, data["older"], data["newer"])
            elif self.path == "/api/new":
                key = memory.create(db)
                if data.get("project") is not None:
                    if getattr(self.server, "owner", None):
                        raise ValueError("Projects are available in the ordinary chat archive.")
                    chat_projects.bind(db, key, data["project"])
            elif self.path == "/api/delete":
                project = chat_projects.membership(db, key)
                memory.delete(db, key)
                return state(db, None, config, snapshot, cross_chat=cross_chat, project_id=project)
            else:
                raise LookupError("Unknown route")
            return state(db, key, config, snapshot, cross_chat=cross_chat)


def _catalog(db):
    return {(kind, name, table): " ".join(sql.split())
            for kind, name, table, sql in db.execute("""
                SELECT type, name, tbl_name, sql FROM sqlite_schema
                WHERE name NOT GLOB 'sqlite_*' AND sql IS NOT NULL
            """)}


@lru_cache(maxsize=2)
def _current_schema(agent_mode=False, projects=False):
    # Construct the reference in memory from the same installers used for a new archive.
    with closing(memory.connect(":memory:")) as db:
        memory.install(db)
        if projects:
            chat_projects.install(db)
        if agent_mode:
            from . import runtime_startup
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            runtime_startup.install_identity(db)
        return _catalog(db), db.execute("SELECT value FROM recall_meta WHERE key='token_version'").fetchone()[0]


def _verify_current_archive(path, *, agent_mode=False, allow_prior_receipts=False):
    # Older releases bypass the process lease, so startup cannot exclude a dormant legacy writer.
    message = ("This archive requires a verified upgrade on a fresh copy. "
               "Stop any older Flicker Chat process, then use "
               "--upgrade-from OLD --db NEW --recovery-backup BACKUP.")
    # A version check alone misses installers that repair missing objects or stale token metadata.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
        db.execute("BEGIN")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise backup.BackupError("This archive was created by a newer version of Flicker Chat.")
        # Existing agent archives are bound to a separate v2 audit identity.
        # Permit their exact previous catalog without altering the pair.
        prior_agent = agent_mode and version == 2
        if version != SCHEMA_VERSION and not prior_agent:
            raise backup.BackupRequired(message)
        current = _catalog(db)
        has_projects = any(name in chat_projects.TABLES for _, name, _ in current)
        expected, token_version = _current_schema(agent_mode, has_projects and not agent_mode)
        if agent_mode != (("table", "agent_archive_identity", "agent_archive_identity") in current):
            raise backup.BackupRequired("Archive mode mismatch. Use --agent-mode for agent archives only. "
                                        "To adopt a chat archive, use --agent-mode --upgrade-from on a fresh copy.")
        # Some v2 installations retain the unused v1 float64 embedding table.
        legacy = ("table", "embeddings", "embeddings")
        if current.get(legacy) == " ".join(_LEGACY_EMBEDDINGS.split()):
            del current[legacy]
        # The previous release supports ordinary sends without the optional
        # receipt table. Accept only its exact catalog, never a partial install.
        if allow_prior_receipts and ("table", "cross_answer_evidence", "cross_answer_evidence") not in current:
            expected = {k: v for k, v in expected.items() if k[2] != "cross_answer_evidence"}
        # Early schema-3 archives adopt the preferences table only when
        # the user saves choices. Never silently install it during startup.
        preferences = ("table", "privacy_preferences", "privacy_preferences")
        if preferences not in current:
            expected = {k: v for k, v in expected.items() if k != preferences}
        if prior_agent:
            expected = {k: v for k, v in expected.items()
                        if k[2] not in ("chat_attempts", "imported_chats", "local_context", "privacy_preferences")
                        and not k[1].startswith("restrict_cross_")}
        if current != expected:
            raise backup.BackupRequired(message)
        marker = db.execute("SELECT value FROM recall_meta WHERE key='token_version'").fetchone()
        if marker != (token_version,):
            raise backup.BackupRequired(message)


def initialize(path, *, admission=None, agent_mode=False, cross_chat=False):
    """Check an existing archive or publish a newly initialized private archive."""
    with backup.lease(path) if admission is None else nullcontext(admission) as archive_lease:
        archive_lease.assert_identity()
        path = archive_lease.path
        if path.exists():
            _verify_current_archive(path, agent_mode=agent_mode, allow_prior_receipts=not cross_chat)
        else:
            with tempfile.TemporaryDirectory(prefix=".initialize-", dir=path.parent) as stage:
                staged = Path(stage) / "archive.sqlite3"
                staged.touch(mode=0o600, exist_ok=False)
                with closing(memory.connect(staged)) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    memory.install(db)
                    memory.seed(db)
                    db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                    if agent_mode:
                        from . import runtime_startup
                        runtime_startup.install_identity(db)
                    if db.execute("PRAGMA foreign_key_check").fetchone():
                        raise backup.BackupError("The new archive failed its foreign key check.")
                if agent_mode:
                    runtime_startup.publish_fresh(archive_lease, staged)
                else:
                    archive_lease.publish_new(staged)
        archive_lease.assert_identity()


def run_maintenance(parser, options):
    if options.upgrade_from is not None:
        operation = "Upgrade"
    elif options.backup_to is not None:
        operation = "Backup"
    else:
        operation = "Restore"
    if options.db is None:
        parser.error(f"{operation} requires an explicit --db PATH.")
    if options.upgrade_from is not None and options.recovery_backup is None:
        parser.error("--upgrade-from requires --recovery-backup NEW.")
    try:
        if getattr(options, "agent_mode", False):
            from . import runtime_startup
            if options.backup_to is not None:
                with backup.lease(options.db) as admission:
                    _verify_current_archive(admission.path, agent_mode=True)
                    runtime_startup.backup_bundle(admission, options.backup_to, writer=threading.Lock())
                print(f"Verified unencrypted agent bundle at {options.backup_to}.")
            elif options.restore_from is not None:
                runtime_startup.restore_bundle(options.restore_from, options.db)
                print(f"Verified agent restore at {options.db}.")
            else:
                runtime_startup.adopt_archive(options.upgrade_from, options.db,
                                              recovery_backup=options.recovery_backup)
                print(f"Created agent archive at {options.db}. Recovery backup at {options.recovery_backup}.")
            return
        if options.backup_to is not None:
            backup.preflight_create(options.db, options.backup_to)
            with backup.lease(options.db) as admission:
                with closing(sqlite3.connect(admission.path.as_uri() + "?mode=ro", uri=True)) as db:
                    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='agent_archive_identity'").fetchone():
                        raise backup.BackupError("Use --agent-mode to preserve the audit bundle.")
                backup.create(admission.path, options.backup_to)
                admission.assert_identity()
            print(f"Verified unencrypted backup at {options.backup_to}.")
        elif options.restore_from is not None:
            if "agent_archive_identity" in backup.verify(options.restore_from)["tables"]:
                raise backup.BackupError("Restore the complete agent bundle with --agent-mode.")
            backup.restore(options.restore_from, options.db)
            print(f"Verified restore at {options.db}.")
            print(f"Report at {options.db.parent / 'restore_report.json'}.")
        else:
            from . import upgrade

            upgrade.migrate(options.upgrade_from, options.db, backup_to=options.recovery_backup)
            print(f"Verified upgraded archive at {options.db}.")
            print(f"Verified unencrypted recovery backup at {options.recovery_backup}.")
            print(f"Report at {options.db.with_name(options.db.name + '.upgrade_report.json')}.")
    except backup.BackupError as exc:
        detail = f"{operation} failed. {exc}\n"
        report = getattr(exc, "report_path", None)
        if report is not None:
            detail += f"Report at {report}.\n"
        parser.exit(1, detail)
    except (OSError, RuntimeError, ValueError, sqlite3.Error):
        parser.exit(1, f"{operation} failed. Check the supplied paths and file permissions.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true",
                        help="Run the North Point recall and correction demo in memory and exit. Use alone.")
    parser.add_argument("--db", type=Path, help="Archive path (app default: .data/harness.sqlite3)")
    maintenance = parser.add_mutually_exclusive_group()
    maintenance.add_argument("--backup-to", type=Path, metavar="NEW", help="Back up the specified --db and exit")
    maintenance.add_argument("--restore-from", type=Path, metavar="BACKUP", help="Restore to a new --db and exit")
    maintenance.add_argument("--upgrade-from", type=Path, metavar="OLD", help="Upgrade an old archive to a new --db and exit")
    parser.add_argument("--recovery-backup", type=Path, metavar="NEW", help="Required backup path for --upgrade-from")
    parser.add_argument("--agent-mode", action="store_true",
                        help="Use a separate audit-bound archive and require local approval for model requests")
    maintenance.add_argument("--headless", action="store_true",
                             help="Process one rehearsal or snapshot JSON command on stdin and exit")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--offline-only", action="store_true", help="Block hosted model connections and allow loopback models")
    parser.add_argument("--no-request-preview", action="store_true",
                        help="Omit the full assembled prompt preview on new sends")
    parser.add_argument("--association-pilot", action="store_true",
                        help="Use source-linked associations for local chat and offline recall")
    parser.add_argument("--cross-chat", action="store_true",
                        help="Recall user messages from all non-sample chats for local and offline sends. "
                             "With embeddings enabled, queue all non-sample chats for local indexing.")
    parser.add_argument("--provider", choices=["offline", *KEY_NAMES], help="Default is local with a model, otherwise offline")
    parser.add_argument("--model", help="Model ID for the selected provider")
    parser.add_argument("--omlx", action="store_true", help="Use the local Granite Tiny DWQ preset")
    parser.add_argument("--model-port", type=int)
    parser.add_argument("--context", type=int, help="Model context size in tokens, 0 if unknown")
    parser.add_argument("--target", type=int, default=0, help="Input target in estimated tokens, 0 for automatic")
    parser.add_argument("--max-output", type=int, default=512)
    parser.add_argument("--embedding-model", help="Opt into local vector recall via /v1/embeddings")
    parser.add_argument("--embedding-port", type=int, default=1234)
    parser.add_argument("--embedding-profile", choices=["plain", "bge", "minilm", "e5", "qwen3", "embeddinggemma"], default="plain")
    parser.add_argument("--embedding-revision", default="unversioned")
    parser.add_argument("--embedding-threshold", type=float, default=0.50)
    options = parser.parse_args()
    if options.demo:
        if sys.argv[1:] != ["--demo"]:
            parser.error("Use --demo alone. It runs in memory without an archive or model.")
        from . import demo
        return demo.run()
    if options.headless and not options.agent_mode:
        parser.error("--headless requires --agent-mode and an explicit --db.")
    if options.recovery_backup is not None and options.upgrade_from is None:
        parser.error("--recovery-backup requires --upgrade-from OLD.")
    if any(path is not None for path in (options.backup_to, options.restore_from, options.upgrade_from)):
        return run_maintenance(parser, options)
    if options.agent_mode and options.db is None:
        parser.error("--agent-mode requires an explicit --db PATH.")
    if getattr(options, "agent_mode", False):
        if options.provider not in (None, "local", "offline"):
            parser.error("Agent mode only supports local models.")
        options.offline_only = True
    if options.db is None:
        options.db = Path(".data/harness.sqlite3")
    if options.omlx:
        if options.provider not in (None, "local"):
            parser.error("--omlx requires the local provider.")
        options.provider = "local"
        options.model = options.model or "Granite-4.0-H-Tiny-4bit-DWQ"
    if options.model_port is None:
        options.model_port = 8000 if options.omlx else 1234
    if options.context is None:
        options.context = 32768 if options.omlx else 0
    embedding = None
    try:
        config = Connection.from_cli(options)
        if options.embedding_model:
            providers.validate_port(options.embedding_port)
            providers.validate_model("local", options.embedding_model)
            embedding = dict(model=options.embedding_model, port=options.embedding_port,
                             profile=options.embedding_profile, revision=options.embedding_revision,
                             threshold=options.embedding_threshold)
            semantic.validate_settings(**embedding)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        options.db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with backup.lease(options.db) as admission:
            options.db = admission.path
            initialize(options.db, admission=admission, agent_mode=options.agent_mode, cross_chat=options.cross_chat)
            if getattr(options, "agent_mode", False):
                from . import runtime_startup
                options.audit_pair = runtime_startup.startup(admission)
                if options.headless:
                    from . import headless
                    with _open_archive(admission) as db:
                        code = headless.execute(db, lambda: runtime_startup.startup(admission))
                    parser.exit(code)
            run_server(options, config, embedding, admission)
    except backup.BackupError as exc:
        parser.exit(1, f"Could not start Flicker Chat. {exc}\n")
    except audit.AuditError:
        parser.exit(1, "Could not verify the agent archive and audit history. Restore a complete verified bundle.\n")
    except (OSError, sqlite3.Error, RuntimeError):
        parser.exit(1, "Could not start Flicker Chat. Check the archive, permissions and loopback port.\n")


def run_server(options, config, embedding, admission):
    transport_policy = providers.transport_policy(offline_only=options.offline_only)
    with ThreadingHTTPServer(("127.0.0.1", options.port), Handler) as server:
        # ThreadingHTTPServer defaults to daemon request threads. Join active handlers on close.
        server.daemon_threads = False
        server.sessions = Sessions(config)
        server.previews = chat_imports.Previews()
        server.project_previews = project_previews.PreviewStore()
        server.store_preview = not getattr(options, "no_request_preview", False)
        with _open_archive(admission) as db, db:
            if chat_trace.available(db):
                chat_trace.prune(db, time.time_ns() // 1_000_000)
        server.embedding = EmbeddingConnection(embedding)
        server.association_pilot = options.association_pilot
        server.cross_chat = options.cross_chat
        if server.cross_chat and embedding:
            with _open_archive(admission) as archive_db, archive_db:
                semantic.enqueue_archive(archive_db, embedding)
        server.options = options
        server.admission = admission
        server.transport_policy = transport_policy
        server.writer = threading.Lock()
        server.oauth = (None if options.offline_only else
                        oauth.BrowserOAuth(server.sessions, server.writer, server.server_port, oauth.drivers()))
        server.readers = {}
        server.owner = None
        if getattr(options, "agent_mode", False):
            from .owner import Owner
            from . import runtime_startup
            from .worker import Worker
            def verify():
                current = runtime_startup.association(admission)
                if current != options.audit_pair[1]:
                    raise RuntimeError("Agent archive association changed.")
                options.audit_pair[0].assert_association(current)
            server.owner = Owner(transport_policy, options.audit_pair, verify=verify)
            server.rehearsal = Worker(lambda: _open_archive(admission), verify)
            server.rehearsal.start()
        stop = threading.Event()
        def work():
            with providers.use_transport_policy(transport_policy):
                while not stop.is_set():
                    snapshot = server.embedding
                    current = snapshot.settings
                    count = 0
                    if current:
                        try:
                            def revision():
                                if server.embedding is not snapshot or stop.is_set():
                                    return "revoked"
                                return snapshot.revision
                            dispatch = None
                            if server.owner:
                                dispatch = server.owner.for_call("worker", None, revision)
                            def guard():
                                if revision() != snapshot.revision:
                                    from .egress import EgressDenied
                                    raise EgressDenied("dispatch_changed", "The embedding job was revoked.")
                            with (_open_archive(admission) as worker_db, providers.use_dispatch(dispatch),
                                  providers.source_guard(guard)):
                                if server.cross_chat:
                                    count = semantic.run_pending(worker_db, current, cross_chat=True)
                                else:
                                    count = semantic.run_pending(worker_db, current)
                        except (RuntimeError, OSError, sqlite3.OperationalError):
                            pass
                    if not count:
                        stop.wait(2)
        worker = threading.Thread(target=work)
        worker.start()
        try:
            print(f"Flicker Chat at http://127.0.0.1:{server.server_port} • {config.provider} {config.model}",
                  flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            if server.owner:
                server.rehearsal.close()
            worker.join()


if __name__ == "__main__":
    main()
