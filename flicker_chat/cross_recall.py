"""Read-only, opt-in cross-chat evidence selection. No model calls or indexing."""

import math
import re

from . import chat_imports, chat_projects, recall, semantic

# Generic attributes cannot establish identity on their own.
_FILLER = recall._CONTEXT | set("""
    need needed must also now current currently latest status recorded note notes
    project projects time times date dates access available availability opening
    opens open closed close closing deadline requirement requirements constraint
    constraints scheduled schedule location located cost price limit capacity
    happen happens happening change changed changes find check confirm
""".split())
_CODES = re.compile(r"\b[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*\b")
_UNCERTAIN = re.compile(
    r"\b(?:maybe|perhaps|might|possibly|unsure|uncertain|hypothetical|"
    r"suppose|assuming|example|fictional|formerly|previously|outdated|"
    r"cancelled|canceled|obsolete|superseded|no longer)\b", re.I)


def _terms(text):
    return set(recall._words(text))


def _entities(text):
    codes = {m.group().casefold() for m in _CODES.finditer(text)
             if any(c.isalpha() for c in m.group()) and any(c.isdigit() for c in m.group())}
    return codes | {name.casefold() for name in recall._names(text)}


def _statement(text):
    # Questions and speculative/historical statements cannot establish user facts.
    return bool(text.strip()) and "?" not in text and not _UNCERTAIN.search(text)


def _vector(values):
    if not isinstance(values, (tuple, list)) or not 1 <= len(values) <= 8192:
        return None
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in values):
        return None
    norm = math.hypot(*values)
    if not math.isfinite(norm) or not norm:
        return None
    return tuple(v / norm for v in values)


def find(db, key, query, anchors, *, embedding=None, vector=None,
         project=None, personal=False, hosted=False):
    """Return up to two current foreign user-source turns with short reasons.

    A direct lexical or semantic match can anchor one further lookup.
    Compare only user vectors from the selected model and representation.
    """
    if not isinstance(query, str):
        return []
    qterms = _terms(query)
    qentities = _entities(query)
    qcodes = {e for e in qentities if any(c.isdigit() for c in e)}
    distinctive = qterms - _FILLER
    visible = [a for a in anchors if isinstance(a, str) and _statement(a)][:12]
    origins = [(a, _entities(a), _terms(a)) for a in visible]
    space = None
    qvector = _vector(vector)
    if embedding and qvector:
        try:
            space = semantic.archive_space(embedding)
        except (TypeError, ValueError):
            pass
    threshold = embedding.get("threshold", 0.50) if space else 0.50

    # Fetch authoritative turns directly, including hot turns never placed in
    # the recall index. The optional vector join is keyed by the full space.
    sql = """
        SELECT t.* {vectors}
        FROM turns t JOIN threads h ON h.id=t.thread {join}
        WHERE h.sample=0 AND (? IS NULL OR t.thread != ?)
          AND t.mode != 'sample'
          AND NOT EXISTS (SELECT 1 FROM supersessions s
                          WHERE s.thread=t.thread AND s.older_id=t.id)
    """
    if chat_imports.available(db):
        sql += " AND t.thread NOT IN (SELECT thread FROM local_context WHERE kind='import')"
    allowed, params = chat_projects.scope(db, "t.thread", project, personal=personal)
    sql += " AND " + allowed
    # Once personal recall is off, another project chat that previously used
    # personal sources must not reintroduce those sources through recall.
    if project is not None and not personal and chat_projects.available(db):
        sql += " AND t.thread NOT IN (SELECT thread FROM project_chats WHERE local_only=1)"
    plain_sql = sql.format(vectors="", join="")
    vector_sql = sql.format(vectors=", v.vector AS cross_vector, v.source_hash AS cross_hash",
                            join="LEFT JOIN vector_data v ON v.thread=t.thread AND v.turn_id=t.id AND v.space=?")
    relevant_codes = {e for _, entities, terms in origins if (qterms & terms) - _FILLER
                      for e in entities if any(c.isdigit() for c in e)}

    def sources(*, with_vectors=False):
        use_vectors = with_vectors and space is not None
        rows = (db.execute(vector_sql, (space, key, key, *params)) if use_vectors
                else db.execute(plain_sql, (key, key, *params)))
        for row in rows:
            text = row["user"]
            if hosted and chat_imports.restricted(db, row["thread"]):
                continue
            if not _statement(text):
                continue
            entities, terms = _entities(text), _terms(text)
            codes = {e for e in entities if any(c.isdigit() for c in e)}
            if qcodes and codes != qcodes:
                continue
            # An identifier in a relevant visible source constrains the hop.
            if not qcodes and relevant_codes and codes and not (codes & relevant_codes):
                continue
            similarity = 0.0
            if use_vectors and row["cross_hash"] == semantic._source_hash(row):
                stored = semantic._stored_vector(row["cross_vector"], len(qvector))
                if stored:
                    values, length = stored
                    similarity = semantic._dot(qvector, values) / length
                    if not math.isfinite(similarity):
                        similarity = 0.0
            item = dict(row)
            item.pop("cross_vector", None)
            item.pop("cross_hash", None)
            yield item, entities, codes, terms, similarity

    # Retain only the best two distinct statements in each ranking. The
    # runner-up matters even when just below the acceptance threshold.
    lexical, semantic_hits = [], []

    def retain(ranking, score, item):
        normalized = " ".join(item["user"].casefold().split())
        for index, (prior, text, _) in enumerate(ranking):
            if normalized == text:
                if prior >= score:
                    return
                ranking.pop(index)
                break
        ranking.append((score, normalized, item))
        ranking.sort(key=lambda hit: hit[0], reverse=True)
        del ranking[2:]

    for item, entities, _, terms, similarity in sources(with_vectors=True):
        shared = entities & qentities
        hits = terms & distinctive
        if shared or (not qentities and len(hits) >= 2):
            retain(lexical, (len(shared), len(hits)), item)
        elif not qentities and similarity > 0:
            retain(semantic_hits, similarity, item)

    chosen = None
    results = []
    if lexical:
        if len(lexical) == 1 or lexical[0][0] > lexical[1][0]:
            chosen = lexical[0][2]
            results.append(dict(row=chosen, reason="Matching words or identifier"))
    elif semantic_hits:
        score, _, candidate = semantic_hits[0]
        if score >= threshold and (len(semantic_hits) == 1 or score - semantic_hits[1][0] >= 0.08):
            chosen = candidate
            results.append(dict(row=chosen, reason=f"User message similarity {score:.2f}"))

    if chosen:
        text = chosen["user"]
        origins.append((text, _entities(text), _terms(text)))
    if not any(entities for _, entities, _ in origins):
        return results

    hop = None
    for item, entities, codes, terms, _ in sources():
        if chosen and item["id"] == chosen["id"]:
            continue
        for anchor, aentities, aterms in origins:
            common = aentities & entities
            acodes = {e for e in aentities if any(c.isdigit() for c in e)}
            if acodes or codes:
                if len(acodes) != 1 or acodes != codes:
                    continue
                common = acodes
            if len(common) != 1 or (qentities and not common & qentities):
                continue
            if not qentities and not ((qterms & aterms) - _FILLER):
                if distinctive or not visible or anchor != visible[-1]:
                    continue
            details = sorted(d for d in (qterms & terms) - aterms
                             - {"project", "details", "information", "answer"}
                             if d.isalpha() and len(d) >= 4)
            if details:
                if hop and hop["row"]["user"].casefold() != item["user"].casefold():
                    return results
                entity, = common
                hop = dict(row=item, reason=f"Shared {entity} · matched {', '.join(details)}")
                break
    if hop:
        results.append(hop)
    return results
