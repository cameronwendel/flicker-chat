"""Tab-local preferences over already eligible sources, verified against receipts."""

import hashlib

from . import recall


def _terms(text):
    return set(recall._words(text)) - recall._GENERIC


class Ratings:
    def __init__(self, db, key, query, votes):
        self.db = db
        self.key = key
        self.terms = _terms(query) if votes else set()
        self.votes = {}
        if votes is None:
            return
        if not isinstance(votes, list) or len(votes) > 32:
            raise ValueError("Expected at most 32 recall ratings.")
        for vote in votes:
            if (not isinstance(vote, dict) or type(vote.get("useful")) is not bool
                    or any(type(vote.get(k)) is not int or not 0 < vote[k] < 2**63
                           for k in ("answer", "turn"))):
                raise ValueError("Invalid recall rating.")
            self.votes.setdefault(vote["turn"], []).append(vote)

    def _receipts(self, vote, kind):
        args = self.key, vote["answer"], vote["turn"]
        if kind == "cross":
            return self.db.execute("""
                SELECT a.user, e.source_hash, t.user AS original
                FROM cross_answer_evidence e
                JOIN turns a ON a.thread=e.thread AND a.seq=e.answer_seq
                JOIN turns t ON t.thread=e.source_thread AND t.seq=e.source_seq AND t.id=e.source_id
                WHERE e.thread=? AND e.answer_seq=? AND e.source_id=?
            """, args).fetchall()
        rows = self.db.execute("""
            SELECT a.user, e.reason, e.source_hash,
                   CASE e.role WHEN 'user' THEN t.user WHEN 'assistant' THEN t.assistant END AS original
            FROM answer_evidence e
            JOIN turns a ON a.thread=e.thread AND a.seq=e.answer_seq
            JOIN turns t ON t.thread=e.thread AND t.seq=e.source_seq
            WHERE e.thread=? AND e.answer_seq=? AND t.id=? AND e.tier='active'
        """, args)
        if kind == "association":
            return [r for r in rows if r["reason"].startswith(("Linked ", "Similar to turn "))]
        return [r for r in rows if r["reason"] == "Recall"]

    def rank(self, ident, kind):
        if not self.terms:
            return 0
        for vote in reversed(self.votes.get(ident, ())):
            prior = self._receipts(vote, kind)
            if not prior or any(r["original"] is None or
                                hashlib.sha256(r["original"].encode()).hexdigest() != r["source_hash"]
                                for r in prior):
                continue
            previous = _terms(prior[0]["user"])
            overlap = self.terms & previous
            if (recall.identifiers(self.terms) == recall.identifiers(previous)
                    and (self.terms == previous or
                         (len(overlap) >= 2 and 2 * len(overlap) >= len(self.terms | previous)))):
                return -1 if vote["useful"] else 1
        return 0

    def mark(self, hit, kind):
        rank = self.rank(hit["turn_id"], kind)
        if rank:
            hit["feedback"] = "useful" if rank < 0 else "not useful"
        return rank

    def direct(self, hits):
        # Corrections retain their original positions. Ties preserve retrieval order.
        ordinary = [hit for hit in hits if not hit.get("replaces")]
        ordered = iter(sorted(ordinary, key=lambda h: self.mark(h, "direct")))
        return [hit if hit.get("replaces") else next(ordered) for hit in hits]
