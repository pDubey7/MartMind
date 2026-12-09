"""Pure metric functions for the evaluation harness (no I/O, unit-tested)."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence


def recall_at_k(ranked: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Share of the relevant ids that appear in the first ``k`` results."""
    wanted = set(relevant)
    if not wanted:
        raise ValueError("recall needs at least one relevant id")
    return len(wanted & set(ranked[:k])) / len(wanted)


def reciprocal_rank(ranked: Sequence[int], relevant: Iterable[int]) -> float:
    """``1 / rank`` of the first relevant result (1-based); 0 if none was returned."""
    wanted = set(relevant)
    for rank, item in enumerate(ranked, start=1):
        if item in wanted:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile: the smallest value with at least ``pct``% at or below it.

    Nearest-rank is easy to explain and never invents a value that was not observed,
    which matters for small samples (p95 of 15 runs is simply the 15th-slowest).
    """
    if not values:
        return float("nan")
    if not 0 < pct <= 100:
        raise ValueError("pct must be in (0, 100]")
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def dedupe_products(chunk_products: Iterable[int], limit: int) -> list[int]:
    """Product ids in first-seen order, at most ``limit`` (one hit per product)."""
    seen: list[int] = []
    for product_id in chunk_products:
        if product_id not in seen:
            seen.append(product_id)
            if len(seen) == limit:
                break
    return seen


_SPACE_RE = re.compile(r"[\s_]+")


def normalise(text: str) -> str:
    """Lower-case, drop thousands separators and collapse spaces/hyphens for matching."""
    text = text.lower().replace(",", "")
    text = text.replace("-", " ")
    return _SPACE_RE.sub(" ", text).strip()


def contains_fact(haystack: str, fact: str) -> bool:
    """``fact`` occurs in ``haystack`` ignoring case, commas, hyphens and spacing.

    ``"16800"`` matches ``"INR 16,800.00"``; ``"SS-304"`` matches ``"ss 304"``; and
    ``"230 V"`` matches ``"230V"`` (spaces are also compared removed).
    """
    hay, needle = normalise(haystack), normalise(fact)
    if needle in hay:
        return True
    return needle.replace(" ", "") in hay.replace(" ", "")
