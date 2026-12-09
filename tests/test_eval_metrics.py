"""The evaluation harness's metrics, caches and scoring (no database, no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval.cache import CachingEmbedder, JsonCache
from eval.metrics import (
    contains_fact,
    dedupe_products,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from eval.run_eval import score_answer

HERE = Path(__file__).resolve().parent.parent / "eval"


def test_recall_at_k_counts_relevant_ids_in_the_top_k() -> None:
    assert recall_at_k([4, 2, 9], [2], 1) == 0.0
    assert recall_at_k([4, 2, 9], [2], 2) == 1.0
    assert recall_at_k([4, 2, 9], [2, 7], 3) == 0.5
    with pytest.raises(ValueError):
        recall_at_k([1], [], 1)


def test_reciprocal_rank_uses_the_first_relevant_hit() -> None:
    assert reciprocal_rank([5, 3, 1], [1, 3]) == 0.5
    assert reciprocal_rank([5], [1]) == 0.0


def test_percentile_is_nearest_rank() -> None:
    values = [float(v) for v in range(1, 21)]  # 1..20
    assert percentile(values, 50) == 10.0
    assert percentile(values, 95) == 19.0
    assert percentile([7.0], 95) == 7.0
    assert percentile([3.0, 1.0, 2.0], 100) == 3.0


def test_dedupe_products_keeps_first_seen_order() -> None:
    assert dedupe_products([3, 3, 1, 3, 2, 1], 2) == [3, 1]


@pytest.mark.parametrize(
    ("hay", "fact", "expected"),
    [
        ("INR 16,800.00 per unit", "16800", True),
        ("material: ss 304", "SS-304", True),
        ("Voltage 230V", "230 V", True),
        ("Single phase", "three phase", False),
    ],
)
def test_contains_fact_ignores_formatting(hay: str, fact: str, expected: bool) -> None:
    assert contains_fact(hay, fact) is expected


class _CountingEmbedder:
    name = "fake:model"
    dim = 2

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return [0.6, 0.8]


def test_caching_embedder_hits_the_provider_once_per_text(tmp_path: Path) -> None:
    inner = _CountingEmbedder()
    first = CachingEmbedder(inner, tmp_path)
    assert first.embed_query("pump") == [0.6, 0.8]
    assert first.embed_query("pump") == [0.6, 0.8]
    again = CachingEmbedder(inner, tmp_path)  # a later run, same cache directory
    assert again.embed_query("pump") == [0.6, 0.8]
    assert inner.calls == 1
    assert (first.live_calls, again.live_calls) == (1, 0)


def test_json_cache_round_trips(tmp_path: Path) -> None:
    cache = JsonCache("vision", tmp_path)
    assert cache.get("model", "abc") is None
    cache.put({"title": "Pump"}, "model", "abc")
    assert cache.get("model", "abc") == {"title": "Pump"}


def _q(kind: str, **extra: Any) -> dict[str, Any]:
    return {"kind": kind, "expect_ids": [], "expect_facts": [], **extra}


def test_score_answer_rules() -> None:
    answerable = _q("answerable", expect_ids=[2], expect_facts=["16800"])
    assert score_answer(answerable, "It costs INR 16,800.00 [2].", True, [2])["correct"]
    assert not score_answer(answerable, "It costs INR 16,800.00 [3].", True, [3])["correct"]
    assert not score_answer(answerable, "It costs INR 15,000 [2].", True, [2])["correct"]

    unanswerable = _q("unanswerable")
    assert score_answer(unanswerable, "not found", False, [])["correct"]
    assert not score_answer(unanswerable, "Try product 4 [4].", True, [4])["correct"]

    not_listed = _q("not_listed", expect_ids=[31])
    assert score_answer(not_listed, "The warranty is not listed [31].", True, [31])["correct"]
    assert not score_answer(not_listed, "It has a 24 months warranty [31].", True, [31])[
        "correct"
    ]


def test_eval_datasets_are_well_formed() -> None:
    queries = json.loads((HERE / "queries.json").read_text())["queries"]
    assert len(queries) >= 50
    assert {q["kind"] for q in queries} == {"keyword", "paraphrase", "no_overlap"}
    assert all(q["relevant"] and all(1 <= i <= 45 for i in q["relevant"]) for q in queries)
    grounding = json.loads((HERE / "grounding.json").read_text())
    assert len(grounding["questions"]) == 15
    labels = json.loads((HERE / "vision_labels.json").read_text())["images"]
    assert all((HERE.parent / "samples" / image["file"]).exists() for image in labels)
