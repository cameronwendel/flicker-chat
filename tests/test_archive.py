import unittest
from contextlib import closing
from datetime import datetime

from flicker_chat import archive, ledger, memory


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        archive.install(self.db)
        self.key = memory.create(self.db, "Repeated")

    def add(self, seq, user, assistant="", *, key=None, started=None, mode="offline"):
        return self.db.execute("""
            INSERT INTO turns(thread,seq,user,assistant,mode,started_ms)
            VALUES(?,?,?,?,?,?)
        """, (key or self.key, seq, user, assistant, mode, started)).lastrowid

    def search(self, **kwargs):
        return archive.search(self.db, self.key, **kwargs)["results"]

    def test_install_on_existing_db_is_transactional_and_idempotent(self):
        with closing(memory.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE threads(id TEXT PRIMARY KEY, title TEXT, trace TEXT, sample INTEGER);
                CREATE TABLE turns(id INTEGER PRIMARY KEY, thread TEXT, seq INTEGER,
                                   user TEXT, assistant TEXT, mode TEXT, UNIQUE(thread,seq));
                INSERT INTO threads VALUES('a','Title',NULL,0);
                INSERT INTO turns VALUES(19,'a',1,'Archived','Original','model');
            """)
            ledger.install(db)
            db.commit()
            db.execute("BEGIN")
            archive.install(db)
            db.rollback()
            self.assertNotIn("started_ms", [r[1] for r in db.execute("PRAGMA table_info(turns)")])
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='archive_fts'").fetchone())
            archive.install(db)
            archive.install(db)
            self.assertTrue(archive.check(db))
            rows = archive.search(db, "a", query="original", undated=True)["results"]
            self.assertEqual([("assistant", 1, None)], [(r["role"], r["seq"], r["started_ms"]) for r in rows])
            self.assertIsNone(memory.thread(db, "a")["created_ms"])
            turn = memory.source(db, "a", 19)
            for field in ("provider", "model", "started_ms", "completed_ms"):
                self.assertIsNone(turn[field])

    def test_recent_and_cold_search_no_side_effects(self):
        for msg in ("blue canoe", "blue boat", "green canoe", "green kayak"):
            memory.append(self.db, self.key, msg, "", memory.build(self.db, self.key, msg), "offline")
        self.db.commit()
        trace = memory.thread(self.db, self.key)["trace"]
        changes = self.db.total_changes
        self.db.execute("PRAGMA query_only=ON")
        self.assertEqual({1, 2, 3}, {r["seq"] for r in self.search(query="blue canoe")})
        self.assertEqual(4, self.search(query="KAYAK", match="literal")[0]["seq"])
        self.assertEqual(4, archive.around(self.db, self.key, 4)["seq"])
        self.assertEqual(changes, self.db.total_changes)
        self.assertEqual(trace, memory.thread(self.db, self.key)["trace"])
        self.assertEqual(1, self.db.execute("SELECT count(*) FROM recall").fetchone()[0])

    def test_scope_before_limit_sample_rows_and_pagination(self):
        other = memory.create(self.db, "Repeated", sample=True)
        self.add(1, "target", key=other, mode="sample")
        for i in range(1, 28):
            self.add(i, "target", "target", started=20)
        self.add(28, "unrelated", started=30)
        for i in range(2, 40):
            self.add(i, "target", key=other, started=40)
        for match in ("terms", "literal"):
            first = archive.search(self.db, self.key, query="target", match=match)
            self.assertTrue(first["more"])
            self.assertEqual(list(range(27, 2, -1)), [r["seq"] for r in first["results"]])
            second = archive.search(self.db, self.key, query="target", match=match, offset=25)
            self.assertFalse(second["more"])
            self.assertEqual([2, 1], [r["seq"] for r in second["results"]])
            self.assertEqual({self.key}, {r["thread"] for r in first["results"] + second["results"]})
            all_rows = self.search(query="target", scope="all", match=match, sort="newest")
            self.assertEqual({other}, {r["thread"] for r in all_rows})
            self.assertEqual(15, len(self.search(query="target", scope="all", match=match, offset=50)))
        self.assertEqual(1, archive.search(self.db, other, undated=True)["results"][0]["seq"])

    def test_literal_word_boundaries_operators_and_unicode_offsets(self):
        reply = "\x00" + "💬" * 380 + "\x01Café / X-123_A *[?] OR" + " 🚤" * 200
        self.add(1, "lunch\x00break", reply)
        for query, kind in (("cafe", "terms"), ('"OR" *', "terms"),
                            ("x-123_a *[?]", "literal"), ("*[?]", "literal")):
            hit, = self.search(query=query, match=kind)
            self.assertEqual("assistant", hit["role"])
            self.assertEqual(reply[hit["start"]:hit["end"]], hit["excerpt"])
            self.assertIn("Café / X-123_A", hit["excerpt"])
        self.assertFalse(self.search(query="cafe", match="literal"))
        self.assertFalse(self.search(query="123 A", match="literal"))
        self.assertFalse(self.search(query="user:NOT AND (NEAR)"))
        self.assertIn("💬" * 300, self.search(query="💬" * 300, match="literal")[0]["excerpt"])

    def test_local_date_boundaries_across_short_and_long_days(self):
        for day, utc_start, hours in (("2026-03-08", "05", 23), ("2026-11-01", "04", 25)):
            start = int(datetime.fromisoformat(day + "T" + utc_start + ":00+00:00").timestamp()) * 1000
            end = start + hours * 3600000
            for i, ms in enumerate((None, start-1, start, end-1, end), 1):
                self.add(i, "topic", started=ms)
            date_args = dict(zone="America/New_York", date_from=day, date_to=day)
            for args in ({}, {"query": "topic"}, {"query": "top", "match": "literal"}):
                self.assertEqual([4, 3], [r["seq"] for r in self.search(**date_args, **args)])
            self.assertEqual([1], [r["seq"] for r in self.search(undated=True)])
            self.assertEqual([5, 4, 3, 2, 1], [r["seq"] for r in self.search()])
            self.assertEqual(3, len(self.search(date_from=day, zone="America/New_York")))
            self.assertEqual(3, len(self.search(date_to=day, zone="America/New_York")))
            self.db.execute("DELETE FROM turns")

    def test_source_navigation_replacements_deletion_and_id_reuse(self):
        ids = [self.add(i, f"harbor {i}") for i in range(1, 51)]
        ledger.supersede(self.db, self.key, ids[3], ids[49])
        source = archive.around(self.db, self.key, 4)
        self.assertEqual([2, 3, 4, 5, 6], [r["seq"] for r in source["turns"]])
        self.assertEqual(50, source["turns"][2]["superseded_by_seq"])
        self.assertEqual(50, self.search(query="harbor 4", match="literal")[-1]["superseded_by_seq"])
        with self.assertRaises(LookupError):
            archive.around(self.db, self.key, 51)
        memory.delete(self.db, self.key)
        self.assertTrue(archive.check(self.db))
        other = memory.create(self.db, "Repeated")
        self.add(4, "replacement", key=other)
        self.assertFalse(self.search(query="harbor", scope="all"))
        with self.assertRaises(LookupError):
            archive.around(self.db, self.key, 4)

    def test_trigger_update_rollback_and_integrity_repair(self):
        self.add(1, "harbor")
        self.db.commit()
        self.db.execute("UPDATE turns SET user='changed'")
        self.assertFalse(self.search(query="harbor"))
        self.assertTrue(self.search(query="changed"))
        self.db.rollback()
        self.assertTrue(self.search(query="harbor"))
        self.db.execute("INSERT INTO archive_fts(archive_fts) VALUES('delete-all')")
        self.assertFalse(archive.check(self.db))
        self.assertFalse(self.search(query="harbor"))
        self.assertTrue(archive.check(self.db, repair=True))
        self.assertTrue(self.search(query="harbor"))

    def test_invalid_filters(self):
        for kwargs in ({"query": None}, {"query": "!"}, {"query": "x"*4097},
                       {"query": " ".join(map(str, range(65)))}, {"sort": "random"},
                       {"scope": "global"}, {"match": "sql"}, {"offset": -1}, {"offset": True},
                       {"undated": 1}, {"undated": True, "date_from": "2026-12-01"},
                       {"date_from": "2026-01-02", "date_to": "2026-01-01"},
                       {"zone": "bogus/zone"}, {"date_from": "2026-02-30"}, {"date_to": "20260101"}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.search(**kwargs)
        for seq in (-1, False, "1", 2**63):
            with self.assertRaises(ValueError):
                archive.around(self.db, self.key, seq)
