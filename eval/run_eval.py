"""MartMind evaluation harness. Results go to ``eval/results/*.json`` and ``summary.md``.

    uv run python -m eval.run_eval retrieval   # recall@5/10 + MRR; cached query embeddings
    uv run python -m eval.run_eval fusion      # hybrid weight/floor sweep; cached embeddings
    uv run python -m eval.run_eval search      # /search latency (52 live embeddings)
    uv run python -m eval.run_eval ask         # /ask grounding + latency (<=15 chat calls)
    uv run python -m eval.run_eval agent       # agent grounding + latency (5 turns)
    uv run python -m eval.run_eval vision      # extraction accuracy (<=5 vision calls)
    uv run python -m eval.run_eval effort      # listing input effort vs listing_gold.json
    uv run python -m eval.run_eval report      # rebuild summary.md from saved results

Free-tier budget: every live step saves its raw results, and a rerun reuses them
unless ``--refresh`` is given, so a report can be rebuilt any number of times for
free. Query embeddings and vision extractions are also cached on disk
(``eval/.cache``), and ``--refresh`` of ``retrieval``, ``fusion`` or ``vision``
keeps that cache, so it costs nothing once the cache is warm.

Live latency runs go through the real FastAPI app in-process (``TestClient``:
routing, validation, DB, real Gemini calls), so they exclude only the loopback
network hop. The client-side rate limiters and the provider calls are wrapped with
timers, so each request's time splits into *throttle wait* (our own free-tier
limiter sleeping), *model/API time* and *everything else* (DB, graph, JSON).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.agent.support import check_support
from app.config import Settings, get_settings
from app.db import SessionLocal
from app.models import PUBLISHED, Product, ProductChunk
from app.schemas import ExtractedProduct, SearchMode
from app.seed_data import PRODUCTS
from app.services.embeddings import GeminiEmbedder, HashingEmbedder, RateLimiter, build_embedder
from app.services.ingest import IngestError, check_upload, extract_listing
from app.services.rag import load_sources
from app.services.retrieval import search_chunks
from app.services.vision import VisionExtractionError, extract_product_from_image
from eval.cache import CachingEmbedder, JsonCache
from eval.effort import score_listing
from eval.metrics import (
    contains_fact,
    dedupe_products,
    mean,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
SAMPLES = ROOT / "samples"
KS = (5, 10)


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((HERE / name).read_text())
    return data


def _save(name: str, payload: dict[str, Any]) -> Path:
    RESULTS.mkdir(exist_ok=True)
    payload = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds"), **payload}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, default=str) + "\n")
    return path


def _saved(name: str) -> dict[str, Any] | None:
    path = RESULTS / f"{name}.json"
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def check_catalog(db: Session) -> None:
    """Fail loudly if product ids no longer follow the seed order the labels assume."""
    rows = dict(db.execute(select(Product.id, Product.title)).tuples().all())
    for index, seed in enumerate(PRODUCTS, start=1):
        if rows.get(index) != seed["title"]:
            raise SystemExit(
                f"Product {index} is {rows.get(index)!r}, expected {seed['title']!r}. "
                "Reseed with `python -m app.seed --reset` before evaluating."
            )


# ---------------------------------------------------------------------------
# Timers around the free-tier limiters and provider calls
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Timers:
    chat_throttle_s: float = 0.0
    chat_model_s: float = 0.0
    chat_calls: int = 0
    embed_throttle_s: float = 0.0
    embed_api_s: float = 0.0
    embed_calls: int = 0

    def reset(self) -> None:
        for name in self.__slots__:
            setattr(self, name, 0 if name.endswith("calls") else 0.0)

    def snapshot(self) -> dict[str, float]:
        return {
            "chat_throttle_ms": self.chat_throttle_s * 1000,
            "chat_model_ms": self.chat_model_s * 1000,
            "chat_calls": self.chat_calls,
            "embed_throttle_ms": self.embed_throttle_s * 1000,
            "embed_api_ms": self.embed_api_s * 1000,
            "embed_calls": self.embed_calls,
        }


TIMERS = Timers()


@contextmanager
def instrumented() -> Iterator[None]:
    """Patch timers onto the limiters and provider calls for the duration of a run."""
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_google_genai import ChatGoogleGenerativeAI

    patches: list[tuple[Any, str, Any]] = []

    def patch(owner: Any, name: str, make: Callable[[Any], Any]) -> None:
        original = getattr(owner, name)
        patches.append((owner, name, original))
        setattr(owner, name, make(original))

    def chat_acquire(original: Any) -> Any:
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return original(self, *args, **kwargs)
            finally:
                TIMERS.chat_throttle_s += time.perf_counter() - started

        return wrapper

    def embed_acquire(original: Any) -> Any:
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return original(self, *args, **kwargs)
            finally:
                TIMERS.embed_throttle_s += time.perf_counter() - started

        return wrapper

    def embed_call(original: Any) -> Any:
        # Time inside _embed includes the limiter; subtract it afterwards.
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            throttle_before = TIMERS.embed_throttle_s
            try:
                return original(self, *args, **kwargs)
            finally:
                waited = TIMERS.embed_throttle_s - throttle_before
                TIMERS.embed_api_s += time.perf_counter() - started - waited
                TIMERS.embed_calls += 1

        return wrapper

    def generate(original: Any) -> Any:
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return original(self, *args, **kwargs)
            finally:
                TIMERS.chat_model_s += time.perf_counter() - started
                TIMERS.chat_calls += 1

        return wrapper

    def stream(original: Any) -> Any:
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                yield from original(self, *args, **kwargs)
            finally:
                TIMERS.chat_model_s += time.perf_counter() - started
                TIMERS.chat_calls += 1

        return wrapper

    patch(InMemoryRateLimiter, "acquire", chat_acquire)
    patch(RateLimiter, "acquire", embed_acquire)
    patch(GeminiEmbedder, "_embed", embed_call)
    patch(ChatGoogleGenerativeAI, "_generate", generate)
    patch(ChatGoogleGenerativeAI, "_stream", stream)
    try:
        yield
    finally:
        for owner, name, original in reversed(patches):
            setattr(owner, name, original)


def _latency_summary(values_ms: list[float]) -> dict[str, float]:
    return {
        "n": len(values_ms),
        "p50_ms": percentile(values_ms, 50),
        "p95_ms": percentile(values_ms, 95),
        "mean_ms": mean(values_ms),
        "max_ms": max(values_ms) if values_ms else float("nan"),
    }


# ---------------------------------------------------------------------------
# Retrieval quality
# ---------------------------------------------------------------------------

_OVERLAP_SQL = text(
    """
    SELECT array_agg(DISTINCT w) FROM unnest(tsvector_to_array(to_tsvector('english', :q))) w
    WHERE EXISTS (
        SELECT 1 FROM product_chunk c, unnest(tsvector_to_array(c.search_tsv)) l
        WHERE c.product_id = ANY(:ids) AND l = w)
    """
)


def _hash_ranker(db: Session, settings: Settings) -> Callable[[str, int], list[int]]:
    """Exact cosine search over hash vectors of the same chunks, in memory.

    The database holds Gemini vectors only (one vector space per column), so the
    hash baseline embeds the same chunk texts locally and ranks them exactly.
    """
    rows = db.execute(
        select(ProductChunk.product_id, ProductChunk.content)
        .join(Product, ProductChunk.product_id == Product.id)
        .where(Product.status == PUBLISHED)
    ).all()
    hasher = HashingEmbedder(settings.embedding_dim)
    vectors = hasher.embed([row.content for row in rows])
    owners = [row.product_id for row in rows]

    def rank(query: str, limit: int) -> list[int]:
        q = hasher.embed_query(query)
        scored = sorted(
            ((sum(a * b for a, b in zip(q, vec, strict=True)), owner)
             for vec, owner in zip(vectors, owners, strict=True)),
            key=lambda pair: -pair[0],
        )
        return dedupe_products((owner for _, owner in scored), limit)

    return rank


def _index_plans(db: Session, vector: list[float]) -> dict[str, Any]:
    """Which scan Postgres picks for the vector and keyword queries, and how fast."""
    literal = "[" + ",".join(f"{x:.6f}" for x in vector) + "]"
    vector_sql = (
        "EXPLAIN (ANALYZE, COSTS OFF) SELECT id FROM product_chunk "
        "ORDER BY embedding <=> CAST(:v AS vector) LIMIT 40"
    )
    keyword_sql = (
        "EXPLAIN (ANALYZE, COSTS OFF) SELECT id FROM product_chunk "
        "WHERE search_tsv @@ plainto_tsquery('english', 'pump') LIMIT 40"
    )

    def plan(sql: str, *, force_index: bool) -> list[str]:
        with db.begin_nested():
            if force_index:
                db.execute(text("SET LOCAL enable_seqscan = off"))
            lines = [row[0] for row in db.execute(text(sql), {"v": literal})]
        return lines

    return {
        "chunks": db.scalar(select(text("count(*)")).select_from(ProductChunk)),
        "vector_default": plan(vector_sql, force_index=False),
        "vector_seqscan_off": plan(vector_sql, force_index=True),
        "keyword_default": plan(keyword_sql, force_index=False),
        "keyword_seqscan_off": plan(keyword_sql, force_index=True),
    }


@contextmanager
def fusion_settings(weight: float, min_rank: float) -> Iterator[None]:
    """Temporarily set the hybrid keyword weight and ts_rank floor."""
    settings = get_settings()
    saved = settings.hybrid_keyword_weight, settings.hybrid_keyword_min_rank
    settings.hybrid_keyword_weight, settings.hybrid_keyword_min_rank = weight, min_rank
    try:
        yield
    finally:
        settings.hybrid_keyword_weight, settings.hybrid_keyword_min_rank = saved


def run_retrieval(refresh: bool) -> dict[str, Any]:
    settings = get_settings()
    queries = _load("queries.json")["queries"]
    live = build_embedder(settings)
    if not live.name.startswith("gemini"):
        raise SystemExit(f"EMBEDDING_PROVIDER must be gemini for this run, got {live.name}")
    # --refresh re-ranks but keeps the embedding cache: it never spends quota.
    # Delete eval/.cache/embeddings to measure against the live API again.
    del refresh
    embedder = CachingEmbedder(live)
    modes: dict[str, Callable[[str], list[int]]] = {}
    per_query: list[dict[str, Any]] = []
    with SessionLocal() as db:
        check_catalog(db)
        hash_rank = _hash_ranker(db, settings)

        def via_search(mode: SearchMode) -> Callable[[str], list[int]]:
            def run(query: str) -> list[int]:
                hits = search_chunks(db, query, limit=10, mode=mode, embedder=embedder)
                return [hit.citation.product_id for hit in hits]

            return run

        def plain_rrf(query: str) -> list[int]:
            # The pre-tuning hybrid: both lists weighted 1.0, every keyword match kept.
            with fusion_settings(1.0, 0.0):
                return via_search("hybrid")(query)

        modes = {
            "keyword": via_search("keyword"),
            "hash_vector": lambda q: hash_rank(q, 10),
            "gemini_vector": via_search("vector"),
            "hybrid_plain_rrf": plain_rrf,
            "hybrid": via_search("hybrid"),
        }
        for q in queries:
            shared = db.scalar(_OVERLAP_SQL, {"q": q["query"], "ids": q["relevant"]}) or []
            row: dict[str, Any] = {**q, "shared_lexemes": sorted(shared), "rankings": {}}
            for name, ranker in modes.items():
                row["rankings"][name] = ranker(q["query"])
            per_query.append(row)
        plans = _index_plans(db, embedder.embed_query(queries[0]["query"]))
        db.rollback()

    buckets = ["all", "keyword", "paraphrase", "no_overlap"]
    table: dict[str, dict[str, dict[str, float]]] = {}
    for mode in modes:
        table[mode] = {}
        for bucket in buckets:
            rows = [r for r in per_query if bucket == "all" or r["kind"] == bucket]
            table[mode][bucket] = {
                "n": len(rows),
                **{
                    f"recall@{k}": mean([recall_at_k(r["rankings"][mode], r["relevant"], k)
                                         for r in rows])
                    for k in KS
                },
                "mrr@10": mean([reciprocal_rank(r["rankings"][mode], r["relevant"])
                                for r in rows]),
            }
    misses = {
        mode: [
            {"id": r["id"], "query": r["query"], "relevant": r["relevant"],
             "top5": r["rankings"][mode][:5]}
            for r in per_query
            if recall_at_k(r["rankings"][mode], r["relevant"], 5) < 1
        ]
        for mode in modes
    }
    result = {
        "embedding_model": live.name,
        "live_embedding_calls": embedder.live_calls,
        "hybrid_keyword_weight": settings.hybrid_keyword_weight,
        "hybrid_keyword_min_rank": settings.hybrid_keyword_min_rank,
        "no_overlap_verified": all(
            not r["shared_lexemes"] for r in per_query if r["kind"] == "no_overlap"
        ),
        "table": table,
        "misses_at_5": misses,
        "index_plans": plans,
        "per_query": per_query,
    }
    _save("retrieval", result)
    return result


# ---------------------------------------------------------------------------
# Live API runs: /search, /ask, /agent/chat
# ---------------------------------------------------------------------------


FUSION_WEIGHTS = (1.0, 0.75, 0.5, 0.3, 0.2, 0.1, 0.0)
FUSION_FLOORS = (0.0, 0.01, 0.02, 0.025, 0.03, 0.05, 0.1)


def run_fusion(refresh: bool) -> dict[str, Any]:
    """Sweep the hybrid keyword weight and ts_rank floor; pick a setting by MRR.

    Rule: maximise MRR@10 over all 52 queries. Many settings tie, including ones
    that silence keyword search entirely, so ties go to a setting whose four grid
    neighbours tie too (not on the edge of the plateau), then to the one where the
    keyword list still changes the most top-10 lists versus vector-only (keyword
    signal is kept for queries the set doesn't cover: part numbers, brand names),
    then to the higher weight.
    """
    del refresh  # embeddings are cached; the sweep itself costs no quota
    queries = _load("queries.json")["queries"]
    live = build_embedder(get_settings())
    if not live.name.startswith("gemini"):
        raise SystemExit(f"EMBEDDING_PROVIDER must be gemini for this run, got {live.name}")
    embedder = CachingEmbedder(live)

    def top10(db: Session, query: str, mode: SearchMode) -> list[int]:
        hits = search_chunks(db, query, limit=10, mode=mode, embedder=embedder)
        return [hit.citation.product_id for hit in hits]

    grid: list[dict[str, Any]] = []
    with SessionLocal() as db:
        check_catalog(db)
        vector_only = {q["id"]: top10(db, q["query"], "vector") for q in queries}
        for weight in FUSION_WEIGHTS:
            for floor in FUSION_FLOORS:
                with fusion_settings(weight, floor):
                    rankings = {q["id"]: top10(db, q["query"], "hybrid") for q in queries}
                cell: dict[str, Any] = {"weight": weight, "min_rank": floor}
                for bucket in ("all", "keyword", "paraphrase", "no_overlap"):
                    rows = [q for q in queries if bucket == "all" or q["kind"] == bucket]
                    cell[bucket] = {
                        "mrr@10": mean([reciprocal_rank(rankings[q["id"]], q["relevant"])
                                        for q in rows]),
                        "recall@5": mean([recall_at_k(rankings[q["id"]], q["relevant"], 5)
                                          for q in rows]),
                    }
                cell["differs_from_vector"] = sum(
                    rankings[q["id"]] != vector_only[q["id"]] for q in queries
                )
                grid.append(cell)
        db.rollback()

    best = max(c["all"]["mrr@10"] for c in grid)
    score = {(c["weight"], c["min_rank"]): c["all"]["mrr@10"] for c in grid}

    def interior(cell: dict[str, Any]) -> bool:
        wi, fi = FUSION_WEIGHTS.index(cell["weight"]), FUSION_FLOORS.index(cell["min_rank"])
        around = [(wi + dw, fi + df) for dw, df in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        return all(
            0 <= w < len(FUSION_WEIGHTS) and 0 <= f < len(FUSION_FLOORS)
            and score[(FUSION_WEIGHTS[w], FUSION_FLOORS[f])] == best
            for w, f in around
        )

    tied = [c for c in grid if c["all"]["mrr@10"] == best and c["weight"] > 0]
    pool = [c for c in tied if interior(c)] or tied
    chosen = max(pool, key=lambda c: (c["differs_from_vector"], c["weight"]))
    result = {
        "embedding_model": live.name,
        "live_embedding_calls": embedder.live_calls,
        "best_mrr": best,
        "settings_at_best": len(tied),
        "chosen": {"weight": chosen["weight"], "min_rank": chosen["min_rank"]},
        "grid": grid,
    }
    _save("fusion", result)
    return {"summary": {k: v for k, v in result.items() if k != "grid"}}


@contextmanager
def api_client() -> Iterator[Any]:
    from fastapi.testclient import TestClient

    from app.main import app

    with instrumented(), TestClient(app) as client:
        with SessionLocal() as db:
            check_catalog(db)
        yield client


def _timed(call: Callable[[], Any]) -> tuple[Any, float, dict[str, float]]:
    TIMERS.reset()
    started = time.perf_counter()
    response = call()
    elapsed_ms = (time.perf_counter() - started) * 1000
    return response, elapsed_ms, TIMERS.snapshot()


def run_search(refresh: bool) -> dict[str, Any]:
    if not refresh and (saved := _saved("search")):
        return saved
    queries = [q["query"] for q in _load("queries.json")["queries"]]
    samples: dict[str, list[dict[str, Any]]] = {"keyword": [], "hybrid": []}
    with api_client() as client:
        client.get("/search", params={"q": "warm up", "mode": "keyword"})
        for mode in samples:
            for query in queries:
                response, ms, timers = _timed(
                    partial(client.get, "/search",
                            params={"q": query, "mode": mode, "limit": 10})
                )
                response.raise_for_status()
                samples[mode].append({"query": query, "ms": ms, **timers})
    summary = {
        mode: {
            **_latency_summary([s["ms"] for s in rows]),
            "embed_api_p50_ms": percentile([s["embed_api_ms"] for s in rows], 50),
            "embed_throttle_total_ms": sum(s["embed_throttle_ms"] for s in rows),
            "server_minus_embedding_p50_ms": percentile(
                [s["ms"] - s["embed_api_ms"] - s["embed_throttle_ms"] for s in rows], 50
            ),
        }
        for mode, rows in samples.items()
    }
    result = {"summary": summary, "samples": samples}
    _save("search", result)
    return result


_NOT_LISTED_RE = re.compile(
    r"not (?:listed|stated|mentioned|specified|provided|available|included)|"
    r"does(?:n't| not) (?:list|state|mention|specify|include)|no warranty",
    re.IGNORECASE,
)


def score_answer(
    q: dict[str, Any], answer: str, grounded: bool, cited: list[int]
) -> dict[str, Any]:
    """Correctness of one answer against its expectation (see grounding.json)."""
    kind = q["kind"]
    if kind == "unanswerable":
        return {"correct": not grounded and not cited}
    if kind == "not_listed":
        invented = re.search(r"\d+\s*(?:months?|years?|yrs?)", answer, re.IGNORECASE)
        return {"correct": (not grounded) or (bool(_NOT_LISTED_RE.search(answer))
                                              and not invented)}
    cited_expected = set(q["expect_ids"]) <= set(cited)
    facts = {fact: contains_fact(answer, fact) for fact in q["expect_facts"]}
    return {
        "correct": grounded and cited_expected and all(facts.values()),
        "cited_expected": cited_expected,
        "facts": facts,
    }


def _support(answer: str, cited: list[int], question: str) -> dict[str, int]:
    """Claim-level support of an answer against the sources it cites (no LLM)."""
    if not cited:
        return {"claims": 0, "unsupported": 0}
    with SessionLocal() as db:
        sources = {pid: src for pid, (_, src) in load_sources(db, cited).items()}
    report = check_support(answer, sources, question=question)
    return {"claims": len(report.claims), "unsupported": len(report.failures)}


def run_ask(refresh: bool) -> dict[str, Any]:
    if not refresh and (saved := _saved("ask")):
        return saved
    questions = _load("grounding.json")["questions"]
    rows: list[dict[str, Any]] = []
    with api_client() as client:
        for q in questions:
            response, ms, timers = _timed(
                partial(client.post, "/ask", json={"question": q["question"]})
            )
            if response.status_code != 200:
                rows.append({**q, "status": response.status_code, "error": response.text,
                             "ms": ms, **timers})
                continue
            body = response.json()
            cited = [c["product_id"] for c in body["citations"]]
            retrieved = [h["citation"]["product_id"] for h in body["retrieved"]]
            rows.append({
                **q,
                "status": 200,
                "answer": body["answer"],
                "grounded": body["grounded"],
                "cited": cited,
                "retrieved": retrieved,
                "rejected_citations": body["rejected_citations"],
                "llm_called": body["timings"]["generation_ms"] is not None,
                "server_timings": body["timings"],
                "ms": ms,
                **timers,
                **score_answer(q, body["answer"], body["grounded"], cited),
                "support": _support(body["answer"], cited, q["question"]),
            })
    result = {"rows": rows, "summary": _ask_summary(rows)}
    _save("ask", result)
    return result


def _ask_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r["status"] == 200]
    by_kind: dict[str, dict[str, int]] = {}
    for r in ok:
        entry = by_kind.setdefault(r["kind"], {"n": 0, "correct": 0})
        entry["n"] += 1
        entry["correct"] += int(r["correct"])
    cited = [(pid, r) for r in ok for pid in r["cited"]]
    called = [r for r in ok if r["llm_called"]]
    return {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "by_kind": by_kind,
        "citations": len(cited),
        "citations_in_retrieved": sum(pid in r["retrieved"] for pid, r in cited),
        "rejected_citations": sum(len(r["rejected_citations"]) for r in ok),
        "claims": sum(r["support"]["claims"] for r in ok),
        "unsupported_claims": sum(r["support"]["unsupported"] for r in ok),
        "llm_calls": len(called),
        "gate_short_circuits": len(ok) - len(called),
        "latency_all": _latency_summary([r["ms"] for r in ok]),
        "latency_llm": _latency_summary([r["ms"] for r in called]),
        "latency_gate_only": _latency_summary([r["ms"] for r in ok if not r["llm_called"]]),
        "model_p50_ms": percentile([r["chat_model_ms"] for r in called], 50),
        "throttle_p50_ms": percentile([r["chat_throttle_ms"] for r in called], 50),
        "throttle_mean_ms": mean([r["chat_throttle_ms"] for r in called]),
        "embed_p50_ms": percentile([r["embed_api_ms"] for r in ok], 50),
    }


def run_agent(refresh: bool) -> dict[str, Any]:
    if not refresh and (saved := _saved("agent")):
        return saved
    turns = _load("grounding.json")["agent_turns"]
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    rows: list[dict[str, Any]] = []
    with api_client() as client:
        for turn in turns:
            payload = {"thread_id": f"{turn['thread']}-{stamp}", "message": turn["message"]}
            response, ms, timers = _timed(partial(client.post, "/agent/chat", json=payload))
            if response.status_code != 200:
                rows.append({**turn, "status": response.status_code, "error": response.text,
                             "ms": ms, **timers})
                continue
            body = response.json()
            cited = [c["product_id"] for c in body["citations"]]
            expected = set(turn["expect_ids"])
            rows.append({
                **turn,
                "status": 200,
                "answer": body["answer"],
                "grounded": body["grounded"],
                "cited": cited,
                "retrieved": [c["product_id"] for c in body["retrieved"]],
                "tools": [s["tool"] for s in body["steps"] if s["type"] == "tool"],
                "llm_calls": body["llm_calls"],
                "attempts": body["attempts"],
                "dropped_claims": body["dropped_claims"],
                "server_elapsed_ms": body["elapsed_ms"],
                "ms": ms,
                **timers,
                "correct": (not body["grounded"]) if not expected
                else body["grounded"] and expected <= set(cited),
                "support": _support(body["answer"], cited, turn["message"]),
            })
    ok = [r for r in rows if r["status"] == 200]
    summary = {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "correct": sum(int(r["correct"]) for r in ok),
        "llm_calls_total": sum(r["llm_calls"] for r in ok),
        "retries_total": sum(r["attempts"] for r in ok),
        "citations": sum(len(r["cited"]) for r in ok),
        "citations_in_retrieved": sum(
            pid in r["retrieved"] for r in ok for pid in r["cited"]
        ),
        "claims": sum(r["support"]["claims"] for r in ok),
        "unsupported_claims": sum(r["support"]["unsupported"] for r in ok),
        "latency": _latency_summary([r["ms"] for r in ok]),
        "throttle_share": (sum(r["chat_throttle_ms"] for r in ok)
                           / max(1.0, sum(r["ms"] for r in ok))),
        "model_share": sum(r["chat_model_ms"] for r in ok) / max(1.0, sum(r["ms"] for r in ok)),
        "embed_share": sum(r["embed_api_ms"] + r["embed_throttle_ms"] for r in ok)
        / max(1.0, sum(r["ms"] for r in ok)),
    }
    result = {"rows": rows, "summary": summary}
    _save("agent", result)
    return result


# ---------------------------------------------------------------------------
# Vision extraction
# ---------------------------------------------------------------------------


def _cached_extractor(cache: JsonCache, model_key: str, stats: dict[str, Any]) -> Callable[
    ..., tuple[ExtractedProduct, str]
]:
    def extract(
        data: bytes, media_type: str, *, hint: str | None = None, settings: Settings
    ) -> tuple[ExtractedProduct, str]:
        digest = hashlib.sha256(data).hexdigest()
        hit = cache.get(model_key, digest)
        if hit is None:
            started = time.perf_counter()
            try:
                extraction, model = extract_product_from_image(
                    data, media_type, hint=hint, settings=settings
                )
                hit = {"extraction": extraction.model_dump(), "model": model}
            except VisionExtractionError as exc:
                hit = {"error": str(exc), "status_code": exc.status_code}
            hit["elapsed_s"] = time.perf_counter() - started
            stats["live_calls"] += 1
            if hit.get("status_code") not in (429, 502, 503):  # never cache outages
                cache.put(hit, model_key, digest)
        stats["elapsed_s"] = hit["elapsed_s"]
        if "error" in hit:
            raise VisionExtractionError(hit["error"], status_code=hit["status_code"])
        return ExtractedProduct.model_validate(hit["extraction"]), hit["model"]

    return extract


def _outcome_ok(expected: str, actual: str) -> bool:
    accepted = {
        "published": {"published"},
        "published_or_draft": {"published", "draft"},
        "rejected_or_draft": {"rejected", "draft"},
        "rejected": {"rejected"},
        "rejected_before_model": {"rejected_before_model"},
    }[expected]
    return actual in accepted


def run_vision(refresh: bool) -> dict[str, Any]:
    if not refresh and (saved := _saved("vision")):
        return saved
    settings = get_settings()
    labels = _load("vision_labels.json")["images"]
    real_dir = SAMPLES / "real"
    model_key = f"{settings.vision_provider}:{settings.gemini_vision_model}"
    stats: dict[str, Any] = {"live_calls": 0}
    extract = _cached_extractor(JsonCache("vision"), model_key, stats)
    rows: list[dict[str, Any]] = []
    for label in labels:
        data = (SAMPLES / label["file"]).read_bytes()
        row: dict[str, Any] = {"file": label["file"], "expect_outcome": label["expect_outcome"]}
        try:
            upload = check_upload(data, mimetypes.guess_type(label["file"])[0], settings=settings)
        except IngestError as exc:
            row.update(outcome="rejected_before_model", status=exc.status_code, detail=str(exc))
            row["outcome_ok"] = _outcome_ok(label["expect_outcome"], row["outcome"])
            rows.append(row)
            continue
        try:
            listing = extract_listing(data, None, settings=settings, upload=upload,
                                      extract=extract)
        except IngestError as exc:
            row.update(outcome="rejected", status=exc.status_code, detail=str(exc),
                       elapsed_s=stats.get("elapsed_s"))
            row["outcome_ok"] = _outcome_ok(label["expect_outcome"], row["outcome"])
            rows.append(row)
            continue
        ex, plan = listing.extraction, listing.plan
        haystack = ex.title + " " + " ".join(f"{k} {v}" for k, v in plan.specs.items())
        row.update(
            outcome=plan.status,
            elapsed_s=stats.get("elapsed_s"),
            model=listing.model,
            title=ex.title,
            raw_category=ex.category,
            mapped_category=plan.category.category,
            confidence=ex.confidence,
            price=ex.suggested_price,
            moq=plan.moq,
            moq_source=plan.moq_source,
            specs=plan.specs,
            review_reasons=plan.reasons,
        )
        row["outcome_ok"] = _outcome_ok(label["expect_outcome"], plan.status)
        if label["categories"]:
            row["category_ok"] = (plan.category.category in label["categories"]
                                  or ("Other" in label["categories"] and ex.category == "Other"))
            row["price_ok"] = ex.suggested_price == label["price"]
            row["moq_ok"] = plan.moq == label["moq"]
            row["title_ok"] = all(t in ex.title.lower() for t in label["title_terms"])
            row["spec_facts"] = {f: contains_fact(haystack, f) for f in label["spec_facts"]}
        rows.append(row)

    listings = [r for r in rows if "category_ok" in r]
    facts = [ok for r in listings for ok in r["spec_facts"].values()]
    summary = {
        "images": len(rows),
        "synthetic": True,
        "real_photos": len(list(real_dir.glob("*"))) if real_dir.exists() else 0,
        "model": model_key,
        "live_calls_this_run": stats["live_calls"],
        "outcome_accuracy": f"{sum(r['outcome_ok'] for r in rows)}/{len(rows)}",
        "listing_images": len(listings),
        **{
            f"{field}_accuracy": f"{sum(r[f'{field}_ok'] for r in listings)}/{len(listings)}"
            for field in ("category", "price", "moq", "title")
        },
        "spec_fact_recall": f"{sum(facts)}/{len(facts)}",
        "vision_latency_s": [round(r["elapsed_s"], 2) for r in rows if r.get("elapsed_s")],
    }
    result = {"summary": summary, "rows": rows}
    _save("vision", result)
    return result


EFFORT_MAX_LIVE_CALLS = 5


def run_effort(refresh: bool) -> dict[str, Any]:
    """Input effort: typing each gold listing by hand vs correcting the image draft.

    Drafts come from the saved vision step. A gold image the vision step didn't
    cover (e.g. one added under samples/real/) is extracted through the same disk
    cache; at most EFFORT_MAX_LIVE_CALLS uncached images are sent to the model.
    """
    del refresh  # pure scoring over saved/cached drafts
    gold = _load("listing_gold.json")["listings"]
    vision = run_vision(False)
    by_file = {r["file"]: r for r in vision["rows"]}
    settings = get_settings()
    model_key = f"{settings.vision_provider}:{settings.gemini_vision_model}"
    stats: dict[str, Any] = {"live_calls": 0}
    extract = _cached_extractor(JsonCache("vision"), model_key, stats)
    listings: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for sheet in gold:
        row = by_file.get(sheet["file"])
        if row is None:
            if stats["live_calls"] >= EFFORT_MAX_LIVE_CALLS:
                skipped.append({"file": sheet["file"], "reason": "live-call budget used"})
                continue
            data = (SAMPLES / sheet["file"]).read_bytes()
            try:
                upload = check_upload(data, mimetypes.guess_type(sheet["file"])[0],
                                      settings=settings)
                listing = extract_listing(data, None, settings=settings, upload=upload,
                                          extract=extract)
            except IngestError as exc:
                skipped.append({"file": sheet["file"], "reason": f"{exc.status_code}: {exc}"})
                continue
            row = {"title": listing.extraction.title,
                   "mapped_category": listing.plan.category.category,
                   "price": listing.extraction.suggested_price, "moq": listing.plan.moq,
                   "specs": listing.plan.specs, "outcome": listing.plan.status}
        if "title" not in row or row.get("title") is None:
            skipped.append({"file": sheet["file"], "reason": f"no draft ({row.get('outcome')})"})
            continue
        draft = {"title": row["title"], "category": row["mapped_category"],
                 "price": row["price"], "moq": row["moq"], "specs": row["specs"]}
        listings.append({**score_listing(sheet, draft).as_dict(), "outcome": row["outcome"]})

    def avg(key: str) -> float:
        return mean([float(item["totals"][key]) for item in listings])

    totals = [item["totals"] for item in listings]
    manual = sum(t["manual_chars"] for t in totals)
    summary = {
        "listings": len(listings),
        "synthetic": True,
        "live_calls_this_run": stats["live_calls"],
        "required_fields": sum(t["required_fields"] for t in totals),
        "auto_correct": sum(t["auto_correct"] for t in totals),
        "auto_incorrect": sum(t["auto_incorrect"] for t in totals),
        "auto_missing": sum(t["auto_missing"] for t in totals),
        "invented_or_unsupported": sum(t["invented_or_unsupported"] for t in totals),
        "manual_chars_total": manual,
        "correction_chars_total": sum(t["correction_chars"] for t in totals),
        "strict_correction_chars_total": sum(t["strict_correction_chars"] for t in totals),
        "manual_chars_avg": avg("manual_chars"),
        "correction_chars_avg": avg("correction_chars"),
        "strict_correction_chars_avg": avg("strict_correction_chars"),
        "corrections_avg": avg("corrections"),
        "typing_saved_share": (
            1 - sum(t["correction_chars"] for t in totals) / manual if manual else None
        ),
        "typing_saved_share_strict": (
            1 - sum(t["strict_correction_chars"] for t in totals) / manual if manual else None
        ),
    }
    result = {"summary": summary, "listings": listings, "skipped": skipped}
    _save("effort", result)
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _f(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def render_report() -> str:
    lines = ["# Evaluation summary (generated by `python -m eval.run_eval report`)", ""]
    if retrieval := _saved("retrieval"):
        lines += [
            f"## Retrieval ({retrieval['generated_at']}, {retrieval['embedding_model']})", "",
            "| Mode | Bucket | n | recall@5 | recall@10 | MRR@10 |",
            "|---|---|---|---|---|---|",
        ]
        for mode, buckets in retrieval["table"].items():
            for bucket, m in buckets.items():
                lines.append(f"| {mode} | {bucket} | {m['n']} | {_f(m['recall@5'])} | "
                             f"{_f(m['recall@10'])} | {_f(m['mrr@10'])} |")
        lines += ["", f"No-overlap queries verified: {retrieval['no_overlap_verified']}", ""]
    if fusion := _saved("fusion"):
        header = " | ".join(str(f) for f in FUSION_FLOORS)
        lines += [
            "## Hybrid fusion sweep (MRR@10 over all 52 queries)", "",
            f"| keyword weight / ts_rank floor | {header} |",
            "|---|" + "---|" * len(FUSION_FLOORS),
        ]
        cells = {(c["weight"], c["min_rank"]): c for c in fusion["grid"]}
        for w in FUSION_WEIGHTS:
            row = " | ".join(_f(cells[(w, f)]["all"]["mrr@10"]) for f in FUSION_FLOORS)
            lines.append(f"| {w} | {row} |")
        lines += ["", f"Chosen: {fusion['chosen']} (best MRR {_f(fusion['best_mrr'])}, "
                      f"reached by {fusion['settings_at_best']} settings with weight > 0)", ""]
    if search := _saved("search"):
        lines += ["## /search latency", "", "| Mode | n | p50 ms | p95 ms | embed API p50 ms |",
                  "|---|---|---|---|---|"]
        for mode, s in search["summary"].items():
            lines.append(f"| {mode} | {s['n']} | {_f(s['p50_ms'], 0)} | {_f(s['p95_ms'], 0)} | "
                         f"{_f(s['embed_api_p50_ms'], 0)} |")
        lines.append("")
    if ask := _saved("ask"):
        s = ask["summary"]
        lines += ["## /ask", "", "```", json.dumps(s, indent=1), "```", ""]
    if agent := _saved("agent"):
        lines += ["## Agent", "", "```", json.dumps(agent["summary"], indent=1), "```", ""]
    if vision := _saved("vision"):
        lines += ["## Vision", "", "```", json.dumps(vision["summary"], indent=1), "```", ""]
    if effort := _saved("effort"):
        lines += [
            "## Listing input effort (synthetic cards)", "",
            "| Image | Required fields | Auto correct | Incorrect | Missing | Invented | "
            "Manual chars | Correction chars (strict) | Corrections |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for item in effort["listings"]:
            t = item["totals"]
            lines.append(
                f"| {item['file']} | {t['required_fields']} | {t['auto_correct']} | "
                f"{t['auto_incorrect']} | {t['auto_missing']} | {t['invented_or_unsupported']} | "
                f"{t['manual_chars']} | {t['correction_chars']} ({t['strict_correction_chars']}) | "
                f"{t['corrections']} |")
        lines += ["", "```", json.dumps(effort["summary"], indent=1), "```", ""]
    report = "\n".join(lines)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.md").write_text(report + "\n")
    return report


STEPS: dict[str, Callable[[bool], dict[str, Any]]] = {
    "retrieval": run_retrieval,
    "fusion": run_fusion,
    "search": run_search,
    "ask": run_ask,
    "agent": run_agent,
    "vision": run_vision,
    "effort": run_effort,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("step", choices=[*STEPS, "report"])
    parser.add_argument("--refresh", action="store_true",
                        help="Re-run live steps instead of reusing saved results.")
    args = parser.parse_args(argv)
    if args.step != "report":
        result = STEPS[args.step](args.refresh)
        print(json.dumps(result.get("summary", result.get("table")), indent=1, default=str))
    print(render_report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
