"""Extractive recall for evicted turns. The caller owns transactions and eviction."""

import heapq
import re
import sqlite3
from collections import Counter
from itertools import islice
from .evidence import turn_hash


_WORD = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+|[^\W_]+(?:[-_][^\W_]+)*")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")
_STOP = set("""
    a about again all am an and any are as at be been before but by can could did do
    does earlier for from gave give had has have he her here him his how i if in into
    is it its just keep know last ll me mentioned my of on or our please re recall remind remember
    s said say she should so tell that the their them then there they this to us use ve was
    we were what when where which who why will with would you your
""".split())
_GENERIC = set("access answer code date details information name number project time".split())
_CONTEXT = _GENERIC | set("account group team work".split())
_FREQUENT = 8


def _words(text, *, expand=False):
    # Keep identifiers intact in queries. Index their components for partial lookup.
    for match in _WORD.finditer(text):
        word = match.group().casefold()
        parts = re.split("[-_]", word) if expand and ("-" in word or "_" in word) else []
        for term in [word, *parts]:
            if term not in _STOP and (len(term) > 1 or term.isdigit()):
                yield term
        # Japanese is often written without spaces. Index overlapping character
        # pairs as additional, imperfect lexical cues, preserving the full token.
        for run in _CJK.findall(word):
            yield from (run[i:i + 2] for i in range(len(run) - 1))


def identifiers(terms):
    return {t for t in terms if re.search("[-_]", t) and any(c.isdigit() for c in t)}


def _names(text):
    """Conservative cue for a shared multiword name in two source spans."""
    names = set()
    for match in re.finditer(r"(?<![\w-])[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)+(?![\w-])", text):
        words = match[0].split()
        if words[0].casefold() in _STOP:
            words = words[1:]
        if len(words) >= 2:
            names.add(" ".join(words))
    return names


def association_cues(query, anchor, candidate):
    """Check a vector neighbor against the question and the visible user source."""
    wanted = set(_words(query))
    origin = set(_words(anchor))
    other = set(_words(candidate))
    # A requested attribute (e.g. access or date) becomes useful once the
    # entity is matched separately. Ignore broad topic and filler words.
    missing = (wanted & other) - origin - {"project", "details", "information", "answer"}
    details = sorted(t for t in missing if len(t) >= 4 and t.isalpha())
    if not details or not ((wanted & origin) - _CONTEXT):
        return None
    def codes_in(terms):
        # Even a shared venue name must not join two different units there.
        return identifiers(terms) | {t for t in terms if any(c.isalpha() for c in t)
                                     and any(c.isdigit() for c in t)}

    codes, neighbor_codes, query_codes = map(codes_in, (origin, other, wanted))
    if codes or neighbor_codes or query_codes:
        if len(codes) != 1 or codes != neighbor_codes or not query_codes <= codes:
            return None
        entity, = codes
    else:
        names = _names(anchor) & _names(candidate)
        if len(names) != 1:
            return None
        entity, = names
    return dict(entity=entity, details=details)


def _variants(terms):
    """Try a few regular English forms without stemming identifiers or changing the index."""
    for term in terms:
        if len(term) >= 4 and term.isascii() and term.isalpha():
            if term.endswith("s") and not term.endswith("ss"):
                yield term[:-1]
            if term.endswith("ed") and len(term) >= 6:
                yield term[:-2]
            if term.endswith("ated") and len(term) >= 7:
                yield term[:-2] + "ion"
            yield term + "s"
            yield term + ("d" if term.endswith("e") else "ed")


def _scope(thread_id):
    # An exact single FTS token even for arbitrary, case-sensitive thread IDs.
    return "t" + thread_id.encode().hex()


def install(db: sqlite3.Connection):
    db.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS recall USING fts5(
            scope, slot, user_terms, assistant_terms,
            turn_id UNINDEXED, question UNINDEXED, answer UNINDEXED,
            tokenize="unicode61 tokenchars '-_'"
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS recall_pairs(
            scope TEXT, turn_id INTEGER, question TEXT, answer TEXT, speaker TEXT,
            PRIMARY KEY(scope, turn_id)
        )
    """)
    db.execute("CREATE TABLE IF NOT EXISTS recall_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    version = db.execute("SELECT value FROM recall_meta WHERE key='token_version'").fetchone()
    if not version or version[0] != '3':
        # Original source text is retained in the FTS table. Reindex in the
        # caller's transaction, so an interrupted migration cannot mark itself done.
        rows = db.execute("SELECT rowid, question, answer FROM recall").fetchall()
        for rowid, question, answer in rows:
            db.execute("UPDATE recall SET user_terms=?, assistant_terms=? WHERE rowid=?",
                       (" ".join(_words(question, expand=True)),
                        " ".join(_words(answer, expand=True)), rowid))
        db.execute("INSERT OR REPLACE INTO recall_meta VALUES ('token_version', '3')")


def _pair(user, assistant):
    """Make a compact, attributed index card without inferring missing answers."""
    if user.rstrip().endswith("?"):
        return _excerpt(user, set(), 160), _excerpt(assistant, set()), "assistant"
    topics = list(islice(dict.fromkeys(_words(user)), 4))
    cue = "Which note mentions " + ", ".join(topics) + "?" if topics else "What was recorded?"
    return cue, _excerpt(user, set()), "user"


def pair(db, thread_id, turn_id):
    row = db.execute(
        "SELECT question, answer, speaker FROM recall_pairs WHERE scope=? AND turn_id=?",
        (_scope(thread_id), turn_id),
    ).fetchone()
    if not row:
        return None
    if _has_sources(db):
        source = db.execute(f"SELECT user, assistant FROM recall {_SOURCE_JOIN} WHERE recall MATCH ? AND t.id=?",
                            (thread_id, f"scope:{_scope(thread_id)} AND slot:i{int(turn_id)}", turn_id)).fetchone()
        if not source or tuple(row) != _pair(*source):
            return None
    return dict(row)


def index_turn(db: sqlite3.Connection, thread_id: str, turn_id: int, user: str, assistant: str):
    scope, slot = _scope(thread_id), f"i{int(turn_id)}"
    db.execute("DELETE FROM recall WHERE recall MATCH ?", (f"scope:{scope} AND slot:{slot}",))
    db.execute("INSERT INTO recall VALUES (?, ?, ?, ?, ?, ?, ?)", (
        scope, slot, " ".join(_words(user, expand=True)),
        " ".join(_words(assistant, expand=True)), turn_id, user, assistant,
    ))
    db.execute("INSERT OR REPLACE INTO recall_pairs VALUES (?, ?, ?, ?, ?)",
               (scope, turn_id, *_pair(user, assistant)))


def forget(db: sqlite3.Connection, thread_id: str):
    db.execute("DELETE FROM recall WHERE recall MATCH ?", (f"scope:{_scope(thread_id)}",))
    db.execute("DELETE FROM recall_pairs WHERE scope=?", (_scope(thread_id),))


def _excerpt_span(text, hits, width=240):
    """Keep a contiguous source span near the densest set of query words."""
    if len(text) <= width:
        return text, 0, len(text)
    starts = (match.start() for match in _WORD.finditer(text)
              if hits.intersection(_words(match.group(), expand=True)))
    # Prefer the first occurrence on ties. Bound work on repetitive transcripts.
    windows = (max(0, min(pos - 48, len(text) - width)) for pos in islice(starts, 64))
    start = max(windows if hits else (), default=0,
                key=lambda i: len(hits.intersection(_words(text[i:i + width], expand=True))))
    end = min(len(text), start + width)
    return (("…" if start else "") + text[start:end] +
            ("…" if end < len(text) else "")), start, end


def _excerpt(text, hits, width=240):
    return _excerpt_span(text, hits, width)[0]


_SOURCE_JOIN = """JOIN turns AS t ON t.thread=? AND t.id=recall.turn_id
                  AND t.user=recall.question AND t.assistant=recall.answer"""


def _has_sources(db):
    # The standalone synthetic ranker has only the index. The application
    # always has authoritative turns, which must match before ranking.
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='turns'").fetchone()


def _rank(db, thread_id, terms, limit, excluded, required=None):
    if not terms:
        return []
    # Only tokens from _WORD reach MATCH. Quoting also handles FTS operators.
    alternatives = " OR ".join(f'"{term}"' for term in sorted(terms))
    expression = f"scope:{_scope(thread_id)} AND {{user_terms assistant_terms}}:({alternatives})"
    join = ""
    params = (expression,)
    if _has_sources(db):
        join = _SOURCE_JOIN
        params = (thread_id, expression)
    sql = f"""
        SELECT turn_id, question, answer, user_terms, assistant_terms
        FROM recall {join} WHERE recall MATCH ?
    """

    def matches():
        for row in db.execute(sql, params):
            if row["turn_id"] in excluded:
                continue
            user = terms.intersection(row["user_terms"].split())
            hits = user.union(terms.intersection(row["assistant_terms"].split()))
            if hits and (not required or required.intersection(hits)):
                yield row, hits, user

    # FTS5 bm25 uses corpus-wide statistics even with a scope filter.
    # Count local frequencies before truncating so a rare old match can win.
    # Repeat the scan only for large result sets to bound in-memory text.
    capacity = max(64, 4 * limit)
    candidates = []
    frequencies = Counter()
    for candidate in matches():
        frequencies.update(candidate[1])
        if len(candidates) <= capacity:
            candidates.append(candidate)

    def scored():
        rows = candidates if len(candidates) <= capacity else matches()
        for row, hits, user in rows:
            # An isolated word repeated in many sources is a weak associative link.
            if required is None and len(hits) == 1 and frequencies[next(iter(hits))] > _FREQUENT:
                continue
            # Coverage dominates. Reward specificity within this thread's candidates,
            # and prefer a user statement over a question or an assistant-only claim.
            rarity = sum(1 / frequencies[t] for t in sorted(hits)) / len(hits)
            evidence = (0.3 if "?" in row["question"] else 0.6) * len(user) / len(hits)
            score = len(hits) + evidence + 0.25 * rarity
            yield score, row["turn_id"], hits, row

    return heapq.nlargest(capacity, scored(), key=lambda item: item[:2])


def _card(item, *, full=False):
    score, turn_id, hits, row = item
    if full:
        # A replacement follow carries the whole correction, not a window:
        # the packer decides whether it fits the assembled budget.
        question, qstart, qend = row["question"], 0, len(row["question"])
        answer, astart, aend = row["answer"], 0, len(row["answer"])
    else:
        question, qstart, qend = _excerpt_span(row["question"], hits)
        answer, astart, aend = _excerpt_span(row["answer"], hits)
    return dict(turn_id=turn_id, score=round(score, 3), terms=sorted(hits),
                source_hash=turn_hash(row["question"], row["answer"]),
                question=question, answer=answer,
                question_start=qstart, question_end=qend, answer_start=astart, answer_end=aend,
                summary=f"User: {question}" + (f"\nAssistant: {answer}" if answer else ""))


def excerpt_card(turn, terms, score, *, full=False):
    """A correction can use different words from the original search hit.

    With ``full=True`` the card carries the replacement's complete
    question/answer text and full ranges, so the packer can include the
    whole correction when it fits. The default (direct-hit) excerpt keeps
    the existing bounded query-term window; callers fall back to it when a
    full replacement does not fit the assembled budget.
    """
    row = dict(question=turn["user"], answer=turn["assistant"])
    return _card((score, turn["id"], set(terms), row), full=full)


def search(db: sqlite3.Connection, thread_id: str, query: str, limit: int = 5
           ) -> tuple[list[dict], list[dict]]:
    """Return direct matches and a disjoint, one-hop list linked by user terms."""
    if limit <= 0:
        return [], []
    query_terms = dict.fromkeys(_words(query))
    codes = identifiers(query_terms)
    # Keep the MATCH expression bounded without dropping a late identifier.
    terms = set(sorted(query_terms, key=lambda term: term not in codes)[:32])
    codes &= terms
    ranked = _rank(db, thread_id, terms, limit, set(), codes or terms - _GENERIC)
    # A short conversation may not have enough repetitions to trigger the
    # repeated-topic fallback below. Expand only absent forms, and retain the
    # exact identifier constraint. This supports e.g. repair/repairs without
    # pretending that an unrelated project is evidence for an unknown ID.
    found = set().union(*(item[2] for item in ranked)) if ranked else set()
    missing = terms - found - _CONTEXT - codes
    variants = set(_variants(missing)) - terms
    if variants:
        expanded = _rank(db, thread_id, terms | variants, limit, set(),
                         codes or (terms - _GENERIC) | variants)
        if any(item[2] & variants for item in expanded):
            ranked = expanded
    if not ranked:
        return [], []
    # One shared character pair alone is too weak to promote Japanese matches.
    # Other language tokens and exact identifiers continue through the usual path.
    cjk_terms = {term for term in terms if _CJK.fullmatch(term)}
    if len(cjk_terms) >= 2 and not (terms - cjk_terms):
        weak = ranked
        ranked = [item for item in ranked if len(item[2] & cjk_terms) >= 2]
        if not ranked:
            return [], [_card(item) for item in weak[:limit]]
    # A repeated topic can be useful to browse without supporting the requested
    # detail. Keep such matches off prompt. A topic-only request still works.
    counts = Counter(word for _, _, hits, _ in ranked for word in hits)
    topics = {word for word, count in counts.items() if count > _FREQUENT}
    if topics and len(terms) > 1:
        # A passive verb alone ("was ordered") doesn't identify what was ordered.
        passive = set(re.findall(r"\b(?:was|were|is|are|been)\s+([a-z]+ed)\b", query.casefold()))
        context = _CONTEXT | passive

        def supported(item):
            hits = item[2]
            return (terms <= hits or not hits & topics or len(hits) >= 3
                    or len(hits - context) >= 2)

        strong = [item for item in ranked if supported(item)]
        missing = terms - counts.keys() - _CONTEXT
        if missing and (not strong or any(t.endswith(("ed", "s")) for t in missing)):
            # Re-query for missing inflections of a detail, preserving
            # the source spelling in excerpts and the exact identifier constraint.
            variants = set(_variants(missing)) - terms
            if variants:
                expanded = _rank(db, thread_id, terms | variants, limit, set(), codes or topics)
                if any(item[2] & variants for item in expanded):
                    strong = [item for item in expanded if supported(item)]
        if not strong:
            return [], [_card(item) for item in ranked[:limit]]
        ranked = strong
    # If a query names a project mid-sentence, avoid filling a missing detail
    # with a more generic match belonging to another project.
    anchors = {m.group().casefold() for m in islice(_WORD.finditer(query), 128)
               if m.group().istitle() and m.start() and query[:m.start()].rstrip()[-1:] not in ".?!"
               and m.group().casefold() in terms}
    best = len(ranked[0][2])
    strong = [item for item in ranked if len(item[2]) * 2 > best]
    if anchors and best >= 3:
        strong = [item for item in strong if anchors.intersection(item[2])]
    # A complete match outranks near duplicates that omit a key qualifier.
    if strong and strong[0][2] == terms and len(terms) >= 3:
        strong = [item for item in strong if item[2] == terms]
    active = [_card(item) for item in strong[:limit]]
    links = dict.fromkeys(term for card in active[:3] for term in _words(card["question"])
                          if term not in _GENERIC and len(term) >= 4 and not term.isdigit())
    related = _rank(db, thread_id, set(islice(links, 24)), limit,
                    {card["turn_id"] for card in active})
    return active, [_card(item) for item in related[:limit]]
