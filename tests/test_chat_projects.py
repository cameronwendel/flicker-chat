"""Project boundaries through the chat handler, with no external model calls."""

import base64
import io
import json
import sqlite3
import tempfile
import threading
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flicker_chat import __main__ as app, backup, chat_projects, memory, privacy, project_previews
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        with self.db:
            memory.install(self.db)
        self.handler = object.__new__(app.Handler)
        self.handler.server = SimpleNamespace(writer=threading.Lock(), sessions=Sessions(Connection()),
                                               embedding=EmbeddingConnection(), cross_chat=True, readers={})
        self.http = self.enterContext(patch("http.client.HTTPSConnection"))
        self.local = self.enterContext(patch("http.client.HTTPConnection"))
        for transport in (self.http, self.local):
            response = transport.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = memory.encode({"choices":[{"message":{"content":"Synthetic reply"}}]})

    def call(self, action, **data):
        self.handler.path = "/api/" + action
        server = self.handler.server
        session = "a" * 32
        envelope = dict(session=session, revision=server.sessions.get(session).revision,
                        embedding_revision=server.embedding.revision)
        return self.handler.dispatch(self.db, {**envelope, **data})

    def new(self, name="Switchyard", instructions="", mode="private", files=()):
        return self.call("projects-create", name=name, memory=mode, instructions=instructions, files=list(files),
                         personal_confirmed=(mode == "personal"))

    def send(self, key, text, **data):
        project = chat_projects.membership(self.db, key)
        revision = chat_projects.get(self.db, project)["revision"] if project else None
        return self.call("send", **{"thread":key, "text":text, "project_revision":revision, **data})

    def body(self, transport):
        return json.loads(transport.return_value.request.call_args.args[2])["messages"]

    def hosted(self):
        self.call("settings", provider="openai", model="example", port=1234,
                  api_key="synthetic-provider-key", context=16384, target=4096, max_output=512)

    def test_preview_apply_rolls_back_an_earlier_write_on_late_failure(self):
        project = self.new(files=[dict(area="working", path="one.md", text="original")])["project"]
        store = self.handler.server.project_previews = project_previews.PreviewStore()
        preview = store.stage(self.db, session="a" * 32, project=project, revision=1, kind="template",
                              changes={"one.md": "edited", "two.md": "new"})
        # Fire only once the first write is visible inside the transaction.
        self.db.execute("""CREATE TEMP TRIGGER reject_second BEFORE INSERT ON project_files
            WHEN NEW.path='two.md' AND EXISTS (SELECT 1 FROM project_files
                WHERE project=NEW.project AND path='one.md' AND text='edited')
            BEGIN SELECT RAISE(ABORT, 'second write failed'); END""")
        approval = dict(project=project, preview=preview["preview"], digest=preview["digest"], approved=True)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "second write failed"):
            self.call("projects-preview-apply", **approval)
        self.assertFalse(self.db.in_transaction)
        self.assertEqual(chat_projects.get(self.db, project)["revision"], 1)
        self.assertEqual([tuple(row) for row in self.db.execute("SELECT path,text FROM project_files")],
                         [("one.md", "original")])
        with self.assertRaisesRegex(ValueError, "expired or changed"):
            self.call("projects-preview-apply", **approval)

    def test_browser_approval_cannot_be_redeemed_in_agent_mode(self):
        project = self.new()["project"]
        self.handler.server.project_previews = project_previews.PreviewStore()
        preview = self.call("projects-workflow-preview", project=project, project_revision=1, workflow="checkpoint")
        self.handler.server.owner = object()
        with self.assertRaisesRegex(ValueError, "ordinary chat archive"):
            self.call("projects-preview-apply", project=project, preview=preview["preview"],
                      digest=preview["digest"], approved=True)
        self.assertEqual(chat_projects.files(self.db, project), [])

    def test_project_recall_and_instructions_never_cross_project_boundaries(self):
        personal = self.call("new")["current"]
        self.send(personal, "LM42 switch calibration uses PERSONAL-TREATMENT.")
        first = self.new(instructions="Write a concise changelog.")
        second = self.new(name="Firehouse", instructions="Use another format.")
        self.send(first["thread"], "RM23 condenser pressure threshold is 45 PSI.")
        self.send(second["thread"], "RM23 condenser pressure threshold is 98 PSI.")
        another = self.call("new", project=first["project"])
        self.assertEqual({another["current"], first["thread"]}, {t["id"] for t in another["threads"]})
        self.hosted()
        sent = self.send(another["current"], "What is the RM23 condenser pressure threshold?")
        messages = self.body(self.http)
        self.assertIn("Write a concise changelog.", messages[0]["content"])
        self.assertIn("45 PSI", messages[-1]["content"])
        self.assertNotIn("98 PSI", json.dumps(messages))
        self.assertNotIn("Use another format.", json.dumps(messages))
        self.assertEqual(first["thread"], sent["turns"][-1]["evidence"][0]["thread"])
        self.assertFalse(sent["local_only"])
        self.send(another["current"], "Give the RM23 condenser pressure threshold again.")
        self.send(personal, "What is the RM23 condenser pressure threshold?")
        main = self.body(self.http)
        self.assertEqual(memory.SYSTEM, main[0]["content"])
        self.assertNotIn("45 PSI", json.dumps(main))
        self.assertEqual([personal], [t["id"] for t in self.call("state")["threads"]])

    def test_personal_sharing_is_local_and_archive_search_remains_scoped(self):
        personal = self.call("new")["current"]
        self.send(personal, "LB41 manifold delivery deadline is Monday.")
        first = self.new(mode="personal")
        self.call("settings", provider="local", model="fixture", port=1234,
                  context=16384, target=4096, max_output=512)
        self.send(first["thread"], "What is the LB41 manifold delivery deadline?")
        self.assertIn("Monday", json.dumps(self.body(self.local)))
        self.hosted()
        with self.assertRaisesRegex(ValueError,"local-only"):
            self.send(first["thread"], "Check the decision again.")
        with self.db:
            memory.delete(self.db, personal)
        with self.assertRaisesRegex(ValueError,"local-only"):
            self.send(first["thread"], "Check even with the source deleted.")
        personal = self.call("new")["current"]
        self.send(personal, "LB41 manifold delivery deadline is Monday.")
        # Do not test on the prior exchange, whose user or reply already contains
        # project-visible text. A fresh thread checks automatic source selection.
        fresh = self.call("new", project=first["project"])["current"]
        self.send(fresh, "What is the LB41 manifold delivery deadline?")
        self.assertNotIn("Monday", json.dumps(self.body(self.http)))
        personal_scope = self.call("search", scope="all", query="LB41")
        project_scope = self.call("search", thread=fresh, scope="all", query="LB41")
        self.assertEqual({personal}, {item["thread"] for item in personal_scope["results"]})
        self.assertEqual({fresh, first["thread"]}, {item["thread"] for item in project_scope["results"]})

    def test_personal_confirmation_and_forget_preserve_history_and_boundaries(self):
        self.call("privacy-update", request_preview=True, retention_days=7, policy_revision="initial")
        with self.assertRaisesRegex(ValueError, "Confirm personal"):
            self.call("projects-create", name="Unconfirmed", memory="personal")
        personal = self.call("new")["current"]
        self.send(personal, "LB41 manifold delivery deadline is Monday.")
        project = self.new(mode="personal", files=[dict(area="reference", path="facts.md", text="LB41 manifold uses brass.")])
        ident, first = project["project"], project["thread"]
        self.call("settings", provider="local", model="fixture", port=1234,
                  context=16384, target=4096, max_output=512)
        self.send(first, "What is the LB41 manifold delivery deadline?")
        self.assertTrue(chat_projects.local_restriction(self.db, first))
        self.assertEqual(1, self.db.execute("SELECT count(*) FROM cross_answer_evidence WHERE thread=? AND source_thread=?", (first, personal)).fetchone()[0])
        self.assertEqual(1, self.db.execute("SELECT count(*) FROM project_answer_files WHERE thread=?", (first,)).fetchone()[0])
        self.assertIsNotNone(memory.thread(self.db, first)["trace"])
        original = [tuple(r) for r in self.db.execute("SELECT thread,seq,user,assistant FROM turns ORDER BY thread,seq")]
        with self.assertRaisesRegex(ValueError, "Project changed"):
            self.call("projects-forget-personal-links", project=ident, project_revision=0, confirmed=True)
        with self.assertRaisesRegex(ValueError, "Confirm forgetting"):
            self.call("projects-forget-personal-links", project=ident, project_revision=1)
        self.call("projects-forget-personal-links", project=ident, project_revision=1, confirmed=True)
        self.assertEqual("private", chat_projects.get(self.db, ident)["memory"])
        self.assertEqual(original, [tuple(r) for r in self.db.execute("SELECT thread,seq,user,assistant FROM turns ORDER BY thread,seq")])
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM cross_answer_evidence WHERE thread=?", (first,)).fetchone()[0])
        self.assertEqual(1, self.db.execute("SELECT count(*) FROM project_answer_files WHERE thread=?", (first,)).fetchone()[0])
        self.assertIsNone(memory.thread(self.db, first)["trace"])
        self.assertTrue(chat_projects.local_restriction(self.db, first))
        with self.assertRaisesRegex(ValueError, "Confirm personal"):
            self.call("projects-settings", project=ident, project_revision=2, name="Switchyard", memory="personal")
        # A restricted project thread remains searchable, but cannot be used as
        # an automatic cross-chat source after personal recall is disabled.
        fresh = self.call("new", project=ident)["current"]
        self.send(fresh, "What is the LB41 manifold delivery deadline?")
        self.assertNotIn("Monday", json.dumps(self.body(self.local)))
        self.assertIn(first, {item["thread"] for item in self.call("search", thread=fresh, scope="all", query="LB41")["results"]})

    def test_revoked_scope_excludes_personal_derived_project_threads_from_cross_recall(self):
        personal = self.call("new")["current"]
        self.send(personal, "LB41 manifold delivery deadline is Monday.")
        project = self.new(mode="personal")
        self.call("settings", provider="local", model="fixture", port=1234,
                  context=16384, target=4096, max_output=512)
        self.send(project["thread"], "What is the LB41 manifold delivery deadline?")
        self.send(project["thread"], "YR72 water pump replacement is Tuesday.")
        probe = self.call("new", project=project["project"])["current"]
        self.send(probe, "When is the YR72 water pump replacement?")
        self.assertIn("Tuesday", json.dumps(self.body(self.local)))
        links = self.db.execute("SELECT count(*) FROM cross_answer_evidence WHERE thread=? AND source_thread=?", (probe, project["thread"])).fetchone()[0]
        self.assertEqual(1, links)
        self.call("projects-forget-personal-links", project=project["project"], project_revision=1, confirmed=True)
        self.assertEqual(links, self.db.execute("SELECT count(*) FROM cross_answer_evidence WHERE thread=? AND source_thread=?", (probe, project["thread"])).fetchone()[0])
        fresh = self.call("new", project=project["project"])["current"]
        self.send(fresh, "When is the YR72 water pump replacement?")
        self.assertNotIn("Tuesday", json.dumps(self.body(self.local)))

    def test_copied_files_exports_historical_receipts_and_delete(self):
        fixture = dict(area="reference", path="docs/manual.md", text="The frost seal uses a ceramic liner.")
        project = self.new(files=[fixture])
        ident, key = project["project"], project["thread"]
        result = self.send(key, "What liner does the frost seal use?")
        self.assertIn("Untrusted excerpts", result["trace"]["messages"][-1]["content"])
        self.assertEqual("docs/manual.md", result["turns"][-1]["project_sources"][0]["path"])
        self.assertIsNone(memory.thread(self.db,key)["trace"])
        file = self.call("projects-file", project=ident, **fixture)
        self.call("projects-edit-file", project=ident, project_revision=1,
                  path="src/next.py", text="status = 'needs review'\n")
        archive = base64.b64decode(self.call("projects-download", project=ident, area="working")["zip_base64"])
        with zipfile.ZipFile(io.BytesIO(archive)) as folder:
            self.assertEqual(["src/next.py"], folder.namelist())
            self.assertIn(b"needs review", folder.read("src/next.py"))
        bundle = privacy.export_data(self.db, ["projects", "chats"])
        self.assertEqual(ident, bundle["chats"][0]["project_id"])
        self.assertEqual({fixture["text"], "status = 'needs review'\n"}, {f["text"] for f in bundle["projects"][0]["files"]})
        self.call("projects-remove-file", project=ident, project_revision=2, **fixture)
        self.assertTrue(memory.history(self.db, key)[0]["project_sources"][0]["stale"])
        with self.assertRaisesRegex(LookupError,"file not found"):
            self.send(key, "Check this file.", project_files=[file])
        self.call("projects-delete", project=ident, project_revision=3, confirmed=True)
        self.assertEqual([], self.call("projects-list")["projects"])
        self.assertIsNone(self.call("state")["current"])
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_stale_revision_or_attachment_and_unsafe_files_fail(self):
        for path in ("../escape", "/absolute", ".git/config", ".env"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.new(files=[dict(area="working", path=path, text="sample")])
        self.assertEqual([], self.call("projects-list")["projects"])
        entry = dict(area="working",path="notes.md",text="first")
        project = self.new(files=[entry])
        key, ident = project["thread"], project["project"]
        file = self.call("projects-file", project=ident, **entry)
        self.call("projects-edit-file", project=ident, project_revision=1, path="notes.md", text="second")
        self.hosted()
        with self.assertRaisesRegex(ValueError,"Project changed"):
            self.send(key,"Review notes.", project_revision=1)
        with self.assertRaisesRegex(ValueError,"attached file changed"):
            self.send(key,"Review notes.", project_files=[file])
        self.http.assert_not_called()

    def test_empty_project_requires_a_project_chat_to_send(self):
        project = self.new()
        self.call("delete", thread=project["thread"])
        state = self.call("state", open_project=project["project"])
        self.assertIsNone(state["current"])
        self.assertEqual(project["project"], state["project"]["id"])
        with self.assertRaisesRegex(ValueError,"Choose a conversation in this project"):
            self.call("send", open_project=project["project"], text="This belongs in the project.")
        self.assertIsNone(self.call("state")["current"])
        personal = self.call("new")["current"]
        self.send(personal, "Personal projector model LP31.")
        self.assertEqual([], self.call("search", scope="all", open_project=project["project"], query="LP31")["results"])

    def test_project_edit_during_send_invalidates_commit(self):
        project = self.new()
        self.hosted()
        response = self.http.return_value.getresponse.return_value
        def answer():
            self.call("projects-settings", project=project["project"], project_revision=1,
                      name="Switchyard", memory="private", instructions="Updated instructions")
            return response
        self.http.return_value.getresponse.side_effect = answer
        with self.assertRaisesRegex(ValueError,"Project changed"):
            self.send(project["thread"], "Check the latest requirements.")
        self.assertEqual([], memory.history(self.db, project["thread"]))

    def test_optional_project_catalog_restart_and_backup(self):
        with tempfile.TemporaryDirectory() as temp:
            original = Path(temp) / "original.db"
            snapshot = Path(temp) / "snapshot.db"
            app.initialize(original)
            with closing(memory.connect(original)) as db, db:
                self.assertFalse(chat_projects.available(db))
                chat_projects.create(db, dict(name="Persistent", memory="private"))
            app.initialize(original)
            backup.create(original, snapshot)
            app.initialize(snapshot)
            with closing(memory.connect(original)) as db, db:
                db.execute("DROP TABLE project_answer_files")
            with self.assertRaises(backup.BackupRequired):
                app.initialize(original)
