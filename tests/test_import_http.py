"""Exercise loopback handler contracts with synthetic uploads and no sockets."""
import json
import threading
import unittest
from contextlib import closing, nullcontext
from email.message import Message
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flicker_chat import __main__ as app, chat_imports, memory, providers
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions
from tests.test_chat_imports import fixture


class ImportHTTP(unittest.TestCase):
    def setUp(self):
        self.db = self.enterContext(closing(memory.connect(":memory:")))
        memory.install(self.db)
        self.db.commit()
        self.handler = object.__new__(app.Handler)
        self.handler.server = SimpleNamespace(server_port=8765, writer=threading.Lock(), admission=None,
            sessions=Sessions(Connection()), embedding=EmbeddingConnection(), previews=chat_imports.Previews(),
            transport_policy=providers.transport_policy())
        self.enterContext(patch.object(app, "_open_archive", side_effect=lambda _: nullcontext(self.db)))
        self.enterContext(patch.object(providers, "model_connection", side_effect=AssertionError("network")))
        self.session = "a"*32

    def post(self, route, *, raw=None, ticket=None, origin="http://127.0.0.1:8765",
             session=None, expect=200, size=None, **fields):
        handler = self.handler
        handler.reply = Mock()
        handler.path = "/api/" + route
        session = session or self.session
        body = raw if raw is not None else memory.encode(dict(session=session, **fields))
        handler.headers = h = Message()
        h["Host"] = "127.0.0.1:8765"
        h["Content-Type"] = "application/octet-stream" if raw is not None else "application/json"
        h["Content-Length"] = str(size or len(body))
        if origin:
            h["Origin"] = origin
        if ticket:
            h["X-Import-Ticket"] = ticket
            h["X-Import-Session"] = session
            h["X-Import-Account"] = "Test%20account"
        handler.read_body = Mock(return_value=body)
        handler.do_POST()
        args = handler.reply.call_args.args
        self.assertEqual(expect, args[1] if len(args)>1 else 200, args[0][:180])
        return json.loads(args[0])

    def test_origin_size_session_and_single_use(self):
        for origin in (None, "https://other.invalid"):
            self.post("import-ticket", origin=origin, expect=403)
        token = self.post("import-ticket")["ticket"]
        self.post("import-preview", raw=fixture(), ticket=token, session="b"*32, expect=400)
        self.handler.read_body.assert_not_called()
        self.post("import-preview", raw=fixture(), ticket=token, size=32*1024*1024+1, expect=400)
        self.handler.read_body.assert_not_called()
        result = self.post("import-preview", raw=fixture(), ticket=token)
        self.post("import-preview", raw=fixture(), ticket=token, expect=400)
        self.post("import-save", authorized=True, preview=result["preview"], selected=[0], session="b"*32, expect=400)
        self.post("import-cancel", preview=result["preview"])
        self.post("import-save", authorized=True, preview=result["preview"], selected=[0], expect=400)
        self.assertEqual(0,self.post("imports")["total"])
        self.post("import-save", size=1_048_577, expect=400)
        self.handler.read_body.assert_not_called()

    def test_offline_workflow(self):
        ticket = self.post("import-ticket")["ticket"]
        preview = self.post("import-preview", raw=fixture(), ticket=ticket)
        self.assertEqual("Test account", preview["chats"][0]["account"])
        batch = self.post("import-save", authorized=True, preview=preview["preview"], selected=[0])["batch"]
        key = self.post("imports", query="May 23")["chats"][0]["id"]
        self.assertEqual("Claude",self.post("import-read",id=key)["chat"]["provider"])
        state = self.post("import-continue",id=key,message="a")
        self.assertTrue(state["local_only"])
        self.assertEqual([],state["turns"])
        sent = self.post("send",thread=state["current"],text="Question",revision=state["connection"]["revision"],
                         embedding_revision=state["embedding_revision"])
        self.assertIn("May 23",str(sent["trace"]["messages"]))
        export = self.post("chat-export",thread=state["current"])["chat"]
        self.assertNotIn("May 23",str(export))
        self.assertEqual("Question",export["turns"][0]["user"])
        receipt, = self.post("traces")["attempts"]
        self.assertEqual("committed", receipt["status"])
        self.assertNotIn("Question",str(receipt))
        self.assertEqual(1,self.post("import-delete",batch=batch)["deleted"])
        self.assertIsNone(self.post("traces")["attempts"][0]["imported_source"])
        self.post("traces-clear")
        self.assertEqual([],self.post("traces")["attempts"])
        self.assertEqual(1,len(memory.history(self.db,state["current"])))

    def test_no_preview_server_setting_keeps_sources_and_receipts(self):
        self.handler.server.store_preview = False
        original = self.post("state")
        fields = dict(revision=original["connection"]["revision"],
                      embedding_revision=original["embedding_revision"],store_preview=True)
        first = self.post("send",text="Yesterday",**fields)
        second = self.post("send",thread=first["current"],text="When?",**fields)
        self.assertIsNone(second["trace"])
        self.assertEqual("Yesterday",second["turns"][0]["user"])
        self.assertTrue(second["turns"][1]["evidence"])
        self.assertEqual(2,len(self.post("traces")["attempts"]))

    def test_activity_inputs(self):
        for body in (b"provider,role,content\nMicrosoft Copilot,user,hello",
                     memory.encode([dict(products=["Gemini Apps"],title="Prompted Hello")])):
            token = self.post("import-ticket")["ticket"]
            preview = self.post("import-preview",raw=body,ticket=token)
            self.assertEqual(1,preview["chats"][0]["count"])
            self.post("import-cancel",preview=preview["preview"])

    def test_import_requires_affirmative_authority_before_saving(self):
        ticket = self.post("import-ticket")["ticket"]
        preview = self.post("import-preview", raw=fixture(), ticket=ticket)["preview"]
        for flag in ({}, {"authorized": 1}, {"authorized": False}):
            self.post("import-save", preview=preview, selected=[0], expect=400, **flag)
            self.assertEqual(0, self.post("imports")["total"])
        self.assertEqual(1, self.post("import-save", preview=preview, selected=[0], authorized=True)["imported"])

    def test_privacy_scopes_defaults_and_stale_tabs(self):
        for route in ("privacy", "privacy-update", "privacy-export"):
            self.post(route, origin=None, expect=403)
        initial = self.post("state")
        fields = dict(revision=initial["connection"]["revision"], embedding_revision=initial["embedding_revision"])
        sent = self.post("send", text="Mock private text", **fields)
        key = sent["current"]
        self.assertIn("Mock private text", str(sent["trace"]))
        self.assertIsNone(self.post("state", thread=key)["trace"])
        info = self.post("privacy")
        self.assertFalse(info["policy"]["request_preview"])
        self.assertEqual(1, info["inventory"]["diagnostics"])
        self.post("privacy-export", scopes=[], expect=400)
        for flag, days in ((1, 1), (True, False), (False, 3)):
            self.post("privacy-update", request_preview=flag, retention_days=days, expect=400,
                      policy_revision=info["policy"]["revision"])
        choice = dict(request_preview=True, retention_days=7, policy_revision=info["policy"]["revision"])
        self.handler.server.store_preview = False
        self.post("privacy-update", expect=400, **choice)
        self.handler.server.store_preview = True
        self.post("privacy-update", **choice)
        self.post("privacy-update", expect=400, **choice)
        self.post("send", text="More", thread=key, **fields)
        self.assertIn("More", str(self.post("state", thread=key)["trace"]))
        exported = self.post("privacy-export", scopes=["diagnostics"])["bundle"]
        self.assertNotIn("Mock private text", str(exported))
        self.assertEqual(2, len(exported["diagnostics"]))
        info = self.post("privacy")
        self.assertEqual(1, info["inventory"]["previews"])
        self.post("privacy-update", request_preview=False, retention_days=0,
                  policy_revision=info["policy"]["revision"])
        self.assertIsNone(self.post("state", thread=key)["trace"])
        self.post("send", text="Last", thread=key, **fields)
        self.assertEqual([], self.post("traces")["attempts"])
        chat, = self.post("privacy-export", scopes=["chats"])["bundle"]["chats"]
        self.assertEqual(3, len(chat["turns"]))
        self.assertTrue(chat["turns"][1]["evidence"])

    def test_request_lines_and_error_text_never_reach_access_log(self):
        self.handler.raw_requestline = b"GET /unknown?private=synthetic HTTP/1.1"
        with patch("http.server.BaseHTTPRequestHandler.log_message") as log:
            self.handler.log_message("%s", "synthetic")
            log.assert_not_called()
