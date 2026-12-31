import math
import struct
import unittest
from unittest.mock import patch

from flicker_chat import evidence, ledger, memory, semantic


class AssociationTests(unittest.TestCase):
    def setUp(self):
        self.db = memory.connect(":memory:")
        self.addCleanup(self.db.close)
        memory.install(self.db)
        self.key = memory.create(self.db)
        self.settings = dict(model="synthetic", port=8888)

    def add(self, key, vectors, revision="unversioned"):
        space = semantic.fingerprint(**self.settings, revision=revision)
        rows = []
        for n, _ in enumerate(vectors, 1):
            ident = self.db.execute(
                "INSERT INTO turns(thread,seq,user,assistant,mode) VALUES(?,?,?,?,'offline')",
                (key, n, f"Question {n}", f"Answer {n}")).lastrowid
            rows.append(self.db.execute("SELECT * FROM turns WHERE id=?", (ident,)).fetchone())
        semantic._store(self.db, key, space, rows, vectors)
        return [row["id"] for row in rows]

    def suggest(self, anchors, excluded=(), **kwargs):
        return semantic.associations(self.db, self.key, anchors, excluded,
                                     **self.settings, **kwargs)

    def test_scoped_ranked_bounded_and_attributed_without_network(self):
        a, b, c, d, e, f = self.add(self.key, [(1, 0), (0, 1), (1, 0), (1, 0), (0, 1), (1, 0)])
        other = memory.create(self.db)
        self.add(other, [(1, 0)])
        with patch.object(semantic, "_embed", side_effect=AssertionError("network")):
            hits = self.suggest([a, b, a], [d], limit=99)
        self.assertEqual([f, e, c], [h["turn_id"] for h in hits])
        self.assertEqual([a, b, a], [h["anchor_id"] for h in hits])
        self.assertTrue(all(h["semantic"] and h["association_similarity"] == 1 for h in hits))
        self.assertEqual(evidence.turn_hash("Question 3", "Answer 3"), hits[2]["source_hash"])
        self.assertEqual([], self.suggest([a], revision="different"))
        self.assertEqual([], self.suggest([a], limit=0))

    def test_superseded_and_stale_sources_cannot_anchor_or_be_suggested(self):
        a, b, c, d = self.add(self.key, [(1, 0)] * 4)
        ledger.supersede(self.db, self.key, b, c)
        self.db.execute("UPDATE vector_data SET source_hash=? WHERE turn_id=?", (b"stale", d))
        self.assertEqual([c], [h["turn_id"] for h in self.suggest([a])])
        self.assertEqual([], self.suggest([b, d]))

    def test_corrupt_vectors_are_skipped(self):
        a, b, c, d, e = self.add(self.key, [(1, 0)] * 5)
        for ident, blob in ((b, b"x"), (c, struct.pack("<2f", math.nan, 0)),
                            (d, struct.pack("<2f", 0, 0)), (e, struct.pack("<2f", math.inf, 0))):
            self.db.execute("UPDATE vector_data SET vector=? WHERE turn_id=?", (blob, ident))
        self.assertEqual([], self.suggest([a]))
        self.assertEqual([], self.suggest([b, c, d, e]))

    def test_anchor_cap_threshold_and_tie_order(self):
        ids = self.add(self.key, [(1, 0)] * 8 + [(0, 1)])
        hits = self.suggest(ids[:6], threshold=0.9)
        self.assertEqual([ids[7], ids[6], ids[5]], [h["turn_id"] for h in hits])
        self.assertTrue(all(h["anchor_id"] == ids[0] for h in hits))
        self.assertEqual([], self.suggest([ids[-1]], excluded=ids[:-1], threshold=0.9))
