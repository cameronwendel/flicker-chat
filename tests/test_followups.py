"""One-shot recall checks with real SQLite storage and no live providers."""

import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from flicker_chat import backup, ledger, memory
from flicker_chat.__main__ import Handler, initialize
from flicker_chat.budget import Budget
from flicker_chat.settings import Connection, EmbeddingConnection, Sessions


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)
        self.other = memory.create(self.db)
        self.db.commit()
        self.config = Connection()
        self.handler = object.__new__(Handler)
        self.handler.server = SimpleNamespace(sessions=Sessions(self.config),
                                              writer=threading.Lock(), embedding=EmbeddingConnection())

    def call(self, action, **kwargs):
        self.handler.path = "/api/" + action
        return self.handler.dispatch(self.db, dict(session="c"*32, thread=self.key,
                                                   embedding_revision=self.handler.server.embedding.revision,
                                                   revision=self.config.revision, **kwargs))

    def send(self, text, **kwargs):
        return self.call("send", text=text, **kwargs)["turns"][-1]["id"]

    def test_cold_commitment_survives_decay_and_is_not_permanently_injected(self):
        origin = self.send("I will call Mara at noon.")
        self.call("followup", source_id=origin, kind="commitment")
        for n in range(36):
            last = self.call("send", text=f"Log batch {n}")
        state = self.call("state")
        self.assertNotIn(origin, [t["id"] for t in state["turns"]])
        self.assertEqual(origin, state["followups"][0]["source_id"])
        self.assertIsNone(state["trace"])
        self.assertNotIn("Mara", str(last["trace"]["messages"]))
        trace = self.call("send", text="Who should I contact?", followup_id=origin)["trace"]
        self.assertEqual("commitment", trace["active"][0]["kind"])
        self.assertIn("open commitment", str(trace["messages"]))
        self.assertEqual(1, str(trace["messages"]).count("Mara"))
        self.assertNotIn("Mara", str(self.call("send", text="Weather")["trace"]["messages"]))

    def test_hot_and_lexical_duplicates_are_not_injected_twice(self):
        origin = self.send("Which lighthouse has the archive?")
        self.call("followup", source_id=origin, kind="question")
        for _ in range(2):
            trace = memory.build(self.db, self.key, "Archive?", followup_id=origin)
            self.assertEqual(1, str(trace["messages"]).count("Which lighthouse"))
            self.assertEqual(1, sum(h["turn_id"] == origin for tier in ("active", "hot", "related")
                                    for h in trace[tier]))
            self.assertLessEqual(trace["used"], trace["budget"])
            self.assertEqual(trace["seq"] - 1, trace["passive"] +
                             sum(len(trace[k]) for k in ("active", "hot", "related")))
            for i in range(3):
                self.send(f"Batch {i}")

    def test_resolve_reopen_remove_and_replace(self):
        old = self.send("Where is the invoice?")
        answer = self.send("In box 7.")
        correction = self.send("Actually in box 8.")
        update = dict(source_id=old, kind="question")
        closed = self.call("followup", **update, resolved_by=answer)
        self.assertEqual(2, closed["followups"][0]["resolved_seq"])
        with self.assertRaises(ValueError):
            self.send("What now?", followup_id=old)
        review = self.call("correct", older=answer, newer=correction)["followups"][0]
        self.assertTrue(review["needs_review"])
        self.assertIsNone(review["resolved_by"])
        self.call("followup", **update, resolved_by=correction)
        reopened = self.call("followup", **update)
        self.assertIsNone(reopened["followups"][0]["resolved_by"])
        self.assertEqual([], self.call("correct", older=old, newer=answer)["followups"])
        with self.assertRaises(ValueError):
            self.send("Something else", followup_id=old)
        self.assertEqual(1, len(self.call("correct", older=old, newer=None)["followups"]))
        self.assertEqual([], self.call("followup", source_id=old, kind=None)["followups"])
        self.assertEqual(3, len(memory.history(self.db, self.key)))

    def test_scope_order_and_cleanup(self):
        one = self.send("First")
        two = self.send("Next")
        self.key, self.other = self.other, self.key
        foreign = self.send("Private")
        self.call("followup", source_id=foreign, kind="question")
        self.key, self.other = self.other, self.key
        for source_id, resolved_by in [(two, one), (one, one), (foreign, None), (one, foreign),
                                        (True, two), (one, False)]:
            with self.assertRaises((LookupError, ValueError)):
                self.call("followup", source_id=source_id, kind="question", resolved_by=resolved_by)
        with self.assertRaises(ValueError):
            self.send("Recall", followup_id=foreign)
        self.assertEqual([], ledger.followups(self.db, self.key))
        memory.delete(self.db, self.other)
        self.assertEqual(0, self.db.execute("SELECT count(*) FROM followups").fetchone()[0])

    def test_oversize_rejected_before_lookup(self):
        note = self.send("船" * 750)
        self.call("followup", source_id=note, kind="commitment")
        lookup = Mock(return_value=[])
        with self.assertRaisesRegex(ValueError, "will not fit"):
            memory.build(self.db, self.key, "Who?", followup_id=note, budget=Budget(2048),
                         vector_hits=lookup)
        lookup.assert_not_called()

    def test_restart_preserves_followups_and_refuses_an_unprotected_upgrade(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.sqlite3"
            initialize(path)
            with closing(memory.connect(path)) as db, db:
                key = db.execute("SELECT id FROM threads").fetchone()[0]
                note = memory.history(db, key)[0]
                ledger.track(db, key, note["id"], "question")
            initialize(path)
            with closing(memory.connect(path)) as db:
                self.assertEqual(note["id"], ledger.followups(db, key)[0]["source_id"])
                self.assertEqual(11, len(memory.history(db, key)))
                db.execute("DROP TABLE followups")
            before = path.read_bytes()
            with self.assertRaises(backup.BackupRequired):
                initialize(path)
            self.assertEqual(before, path.read_bytes())
