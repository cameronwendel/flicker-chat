"""Local, opt-in threshold calibration against explicitly labeled examples."""

import math
import struct

from . import semantic


def calculate(settings, examples):
    """Estimate a cutoff on train pairs and report it on separate holdout pairs.

    Each example contains query, user, optional assistant, relevant (boolean),
    and split (train or holdout). No examples or results are persisted.
    """
    if not isinstance(settings, dict):
        raise ValueError("Invalid embedding settings.")
    semantic.validate_settings(**settings)
    if not isinstance(examples, list) or not 4 <= len(examples) <= 200:
        raise ValueError("Provide between 4 and 200 labeled examples.")
    profile, model, port = settings["profile"], settings["model"], settings["port"]
    groups = {"train": [], "holdout": []}
    queries = {"train": set(), "holdout": set()}
    sources = {"train": set(), "holdout": set()}
    inputs = {"train": set(), "holdout": set()}
    for item in examples:
        if not isinstance(item, dict) or item.get("split") not in groups:
            raise ValueError("Each example needs a train or holdout split.")
        split = item["split"]
        query, user, assistant = item.get("query"), item.get("user"), item.get("assistant", "")
        if (not isinstance(query, str) or not query.strip() or len(query) > 4000
                or not isinstance(user, str) or not user.strip() or len(user) > 4000
                or not isinstance(assistant, str) or len(assistant) > 4000
                or type(item.get("relevant")) is not bool):
            raise ValueError("Each example needs a query, source user text and boolean relevant label.")
        queries[split].add(query.strip().casefold())
        sources[split].add((user.strip().casefold(), assistant.strip().casefold()))
        question = semantic._query_input(query, profile)
        document = semantic._document_input(user, assistant, profile)
        inputs[split].update((question.strip().casefold(), document.strip().casefold()))
        groups[split].append((question, document, item["relevant"]))
    if queries["train"] & queries["holdout"]:
        raise ValueError("Train and holdout queries must be distinct.")
    if sources["train"] & sources["holdout"]:
        raise ValueError("Train and holdout sources must be distinct.")
    if inputs["train"] & inputs["holdout"]:
        raise ValueError("Train and holdout inputs must be distinct after formatting and clipping.")
    if any({label for _, _, label in group} != {True, False} for group in groups.values()):
        raise ValueError("Each split must contain both relevant and irrelevant examples.")

    scores = {"train": [], "holdout": []}
    width = None

    def embed_batch(texts):
        nonlocal width
        vectors = semantic._embed(model, port, texts)
        if width is None:
            width = len(vectors[0])
        if any(len(vector) != width for vector in vectors):
            raise RuntimeError("Embedding dimensions changed during calibration.")
        return vectors

    for split, group in groups.items():
        for start in range(0, len(group), semantic._BATCH_LIMIT):
            batch = group[start:start + semantic._BATCH_LIMIT]
            q = embed_batch([question for question, _, _ in batch])
            docs = embed_batch([document for _, document, _ in batch])
            for (_, _, label), query, document in zip(batch, q, docs, strict=True):
                # Indexed documents are stored as unit float32 vectors.
                packed = struct.pack(f"<{len(document)}f", *document)
                stored = struct.unpack(f"<{len(document)}f", packed)
                score = semantic._dot(query, stored)
                if not math.isfinite(score):
                    raise RuntimeError("Invalid calibration similarity.")
                scores[split].append((score, label))

    def metrics(values, cutoff):
        tp = sum(score >= cutoff and label for score, label in values)
        fp = sum(score >= cutoff and not label for score, label in values)
        fn = sum(score < cutoff and label for score, label in values)
        tn = sum(score < cutoff and not label for score, label in values)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1)

    candidates = {-1.0, 1.0} | {max(-1.0, min(1.0, score)) for score, _ in scores["train"]}
    cutoff = max(candidates, key=lambda t: (metrics(scores["train"], t)["f1"],
                                            metrics(scores["train"], t)["precision"], t))
    return dict(threshold=cutoff, train=metrics(scores["train"], cutoff),
                holdout=metrics(scores["holdout"], cutoff),
                warning="This pair-level estimate may not generalize to other conversations, languages, or full retrieval and answers. Use a large, representative and independently labeled holdout.")
