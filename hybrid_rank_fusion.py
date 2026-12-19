"""Hybrid rank fusion for vector + lexical retrieval legs."""

import math


RRF_CONSTANT = 60
METHODS = ("relative", "rrf")


def _key(row):
    return row["collection_id"], row["chunk_id"]


def _unique(leg):
    """Yield the first row of each ``(collection_id, chunk_id)`` key, in leg order."""
    seen = set()
    for row in leg:
        key = _key(row)
        if key not in seen:
            seen.add(key)
            yield row


def _unit_scale(values):
    """Scale one leg's scores to the unit interval, best 1 and worst 0.

    This is Qdrant's ``min_max_norm``. A single score or a flat list shows no
    separation and scores 0.5. A row without a finite score contributes 0.
    """
    finite = [value for value in values if value is not None]
    if len(finite) < 2:
        middle = 0.5 if finite else 0.0
        return [middle if value is not None else 0.0 for value in values]
    low, high = min(finite), max(finite)
    if high - low <= 1e-12:
        return [0.5 if value is not None else 0.0 for value in values]
    return [0.0 if value is None else min(1.0, max(0.0, (value - low) / (high - low))) for value in values]


def _finite(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) \
        else None


def _reciprocal(vector, lexical, vector_weight, lexical_weight):
    """Weighted reciprocal rank fusion: a row scores ``weight / (60 + rank)``."""
    results = {}
    for leg, weight in ((vector, vector_weight), (lexical, lexical_weight)):
        if weight <= 0:
            continue
        for rank, row in enumerate(_unique(leg), start=1):
            contribution = weight / (RRF_CONSTANT + rank)
            merged = results.get(_key(row))
            if merged is None:
                results[_key(row)] = dict(row, final_score=contribution)
            else:
                merged["final_score"] += contribution
                if "bm25_score" in row:
                    merged["bm25_score"] = row["bm25_score"]
    return _ordered(results)


def _relative(vector, lexical, vector_weight, lexical_weight):
    """Weighted relative score fusion.

    Each leg's own scores are scaled to the unit interval, multiplied by the
    leg weight and summed for a row present in both legs. Vector rows score by
    negated distance (lower is better) and lexical rows by their BM25 score.
    """
    results = {}
    legs = ((vector, vector_weight, lambda row: -_finite(row.get("distance")) if _finite(row.get("distance")) is not None else None),
            (lexical, lexical_weight, lambda row: _finite(row.get("bm25_score"))))
    for leg, weight, score in legs:
        if weight <= 0:
            continue
        rows = list(_unique(leg))
        for row, scaled in zip(rows, _unit_scale([score(row) for row in rows]), strict=True):
            merged = results.get(_key(row))
            if merged is None:
                merged = dict(row, final_score=0.0)
                results[_key(row)] = merged
            merged["final_score"] += weight * scaled
            if "bm25_score" in row:
                merged["bm25_score"] = row["bm25_score"]
    return _ordered(results)


def _ordered(results):
    fused = list(results.values())
    fused.sort(key=lambda row: (-row["final_score"], row["collection_id"], row["chunk_id"]))
    return fused


_FUSIONS = {"rrf": _reciprocal, "relative": _relative}


def boost_scale(method):
    """How much a keyword or phrase boost counts against one leg's best row.

    A full boost equals the first rank of a leg with that weight, so the
    weights keep one meaning under either fusion.
    """
    return 1 / (RRF_CONSTANT + 1) if method == "rrf" else 1


def fuse_candidates(vector, lexical, *, vector_weight, lexical_weight, method="relative"):
    """Fuse vector and lexical candidate lists into a single ranked list.

    Each leg is iterated in order (vector first, then lexical) and keyed by
    ``(collection_id, chunk_id)``; only the first occurrence of a key counts.
    ``relative`` scores each row by its scaled position inside its leg and
    ``rrf`` by its rank alone. A row copied from the vector leg keeps all of
    its fields, and an overlapping lexical row adds its score and its
    ``bm25_score``.

    Returns the fused rows sorted by ``(-final_score, collection_id, chunk_id)``.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown hybrid fusion {method!r}.")
    return _FUSIONS[method](vector, lexical, vector_weight, lexical_weight)
