"""Synthetic lifecycle checks. No external services or personal archives."""
import tempfile
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from flicker_chat import __main__ as app, backup, chat_trace, memory, privacy_policy, send
from flicker_chat.settings import Connection, EmbeddingConnection


class ArchivePolicy(unittest.TestCase):
    def test_early_schema_optional_preferences_and_verified_restore(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        path = root / "early"
        app.initialize(path)
        with closing(memory.connect(path)) as db, db:
            db.execute("DROP TABLE privacy_preferences")
        before = path.read_bytes()
        app.initialize(path)
        self.assertEqual(before, path.read_bytes())
        with closing(memory.connect(path)) as db, db:
            policy = privacy_policy.read(db)
            self.assertFalse(policy["request_preview"])
            privacy_policy.update(db, dict(request_preview=True, retention_days=7,
                                           policy_revision=policy["revision"]))
            updated = privacy_policy.read(db)
        app.initialize(path)
        backup.create(path, root / "snapshot")
        backup.restore(root / "snapshot", root / "restored")
        app.initialize(root / "restored")
        with closing(memory.connect(root / "restored")) as db:
            self.assertEqual(privacy_policy.read(db), updated)

    def test_age_reduction_and_expansion_no_resurrection(self):
        db = self.enterContext(closing(memory.connect(":memory:")))
        memory.install(db)
        now = time.time_ns() // 1_000_000
        day = 86_400_000
        with db:
            chat_trace.start(db, None, "local", "test", now - 2 * day)
            privacy_policy.update(db, dict(request_preview=False, retention_days=1, policy_revision="initial"))
            self.assertEqual([], chat_trace.recent(db))
            chat_trace.start(db, None, "local", "test", now - 2 * day)
            privacy_policy.update(db, dict(request_preview=False, retention_days=30,
                                           policy_revision=privacy_policy.read(db)["revision"]))
            self.assertEqual([], chat_trace.recent(db))

    def test_clearing_or_disabling_during_generation_prevents_repopulation(self):
        for clear in (True, False):
            with self.subTest(clear=clear), closing(memory.connect(":memory:")) as db:
                memory.install(db)
                with db:
                    privacy_policy.update(db, dict(request_preview=True, retention_days=7, policy_revision="initial"))
                config, embedding = Connection("local", "mock"), EmbeddingConnection()
                writer = threading.Lock()
                def response(*args, **kwargs):
                    with writer, db:
                        if clear:
                            privacy_policy.clear(db)
                        else:
                            privacy_policy.update(db, dict(request_preview=False, retention_days=0,
                                                           policy_revision=privacy_policy.read(db)["revision"]))
                    return "Synthetic response", 8
                live = {}
                with patch("flicker_chat.providers.generate", side_effect=response):
                    key, _, _ = send.perform(db, writer, lambda: (config, embedding), None,
                        dict(text="Synthetic", revision=config.revision, embedding_revision=embedding.revision),
                        live_preview=live)
                self.assertEqual({}, live)
                self.assertIsNone(memory.thread(db, key)["trace"])
                self.assertEqual(1, len(memory.history(db, key)))
                self.assertEqual([], chat_trace.recent(db))
                if not clear:
                    self.assertIsNone(chat_trace.start(db, None, 'local', 'test', 123))
                    self.assertEqual([], chat_trace.recent(db))
