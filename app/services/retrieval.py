"""Hybrid retrieval over product_chunk: vector + keyword, fused with RRF.

Two retrievers run over the same filtered chunk set:

* **vector** -- pgvector cosine distance (``<=>``) against the HNSW index, using
  only chunks embedded by the active embedder (vectors from different models are
  not comparable);
* **keyword** -- Postgres full-text search over the generated ``search_tsv``
  column (GIN index), ranked with ``ts_rank``.

Each list is ranked independently and the ranks are merged with weighted
reciprocal rank fusion. RRF uses ranks, not raw scores, so a cosine similarity
and a ts_rank never have to be put on the same scale. In hybrid mode the keyword
list is trusted less: it gets a lower RRF weight, and only hits with a ts_rank
above a floor take part, because weak matches on one incidental word (a query's
"powered" against a pump's "power") otherwise push the right product down
(docs/METRICS.md, "Tuning hybrid fusion"). Finally results are deduplicated to the
product level -- the best chunk per product -- after over-fetching candidates so
that deduplication still leaves ``limit`` distinct products.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy import ColumnElement, Select, Text, case, cast, func, literal_column, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.orm import InstrumentedAttribute, Session, load_only

from app.config import get_settings
from app.models import PUBLISHED, TS_CONFIG, Product, ProductChunk, Supplier
from app.schemas import Citation, SearchHit, SearchMode
from app.services.embeddings import Embedder, build_embedder


@dataclass(frozen=True, slots=True)
class SearchFilters:
    """Structured filters shared by every retriever."""

    category: str | None = None
    verified_only: bool = False
    min_price: Decimal | None = None
    max_price: Decimal | None = None
    city: str | None = None
    supplier_id: int | None = None


@dataclass(slots=True)
class _Candidate:
    """A chunk surfaced by at least one retriever."""

    chunk_id: int
    product_id: int
    distance: float | None = None
    keyword_score: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None


def build_citation(product: Product, supplier: Supplier) -> Citation:
    """The provenance record for one product, used by search, /ask and the agent."""
    return Citation(
        product_id=product.id,
        product_title=product.title,
        category=product.category,
        supplier_id=supplier.id,
        supplier_name=supplier.name,
        supplier_city=supplier.city,
        supplier_verified=supplier.verified,
        supplier_rating=float(supplier.rating) if supplier.rating is not None else None,
        price=product.price,
        moq=product.moq,
        source_url=product.source_url,
        image_url=product.image_url,
    )


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> dict[int, float]:
    """Fuse ranked id lists: ``score(d) = sum over lists of w / (k + rank(d))``.

    ``rank`` is 1-based and ``w`` is the list's weight (1.0 each by default). An
    id absent from a list contributes nothing for it, so items found by several
    retrievers rise above items found by only one.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return scores


def _filter_clauses(filters: SearchFilters) -> list[ColumnElement[bool]]:
    # Drafts have no chunks; the status check keeps that invariant explicit.
    clauses: list[ColumnElement[bool]] = [Product.status == PUBLISHED]
    if filters.category:
        clauses.append(Product.category.ilike(filters.category))
    if filters.verified_only:
        clauses.append(Supplier.verified.is_(True))
    if filters.min_price is not None:
        clauses.append(Product.price >= filters.min_price)
    if filters.max_price is not None:
        clauses.append(Product.price <= filters.max_price)
    if filters.city:
        clauses.append(Supplier.city.ilike(filters.city))
    if filters.supplier_id is not None:
        clauses.append(Product.supplier_id == filters.supplier_id)
    return clauses


def _joined(stmt: Select[Any], filters: SearchFilters) -> Select[Any]:
    return (
        stmt.join(Product, ProductChunk.product_id == Product.id)
        .join(Supplier, Product.supplier_id == Supplier.id)
        .where(*_filter_clauses(filters))
    )


def _or_tsquery(query: str) -> ColumnElement[Any]:
    """``plainto_tsquery`` with its ANDs turned into ORs.

    Buyer queries are long and conversational ("LED light for my warehouse"); an
    AND of every lexeme would rarely match anything. Lexemes come back quoted, so
    rewriting the ``&`` operators is safe. Stop-word-only queries yield an empty
    tsquery, which simply matches nothing.
    """
    config: ColumnElement[Any] = literal_column(f"'{TS_CONFIG}'::regconfig")
    anded = cast(func.plainto_tsquery(config, query), Text)
    return cast(func.replace(anded, " & ", " | "), TSQUERY())


def _vector_candidates(
    db: Session, query_vector: list[float], embedder_name: str, filters: SearchFilters, n: int
) -> list[_Candidate]:
    distance = ProductChunk.embedding.cosine_distance(query_vector)
    stmt = _joined(
        select(ProductChunk.id, ProductChunk.product_id, distance.label("distance")), filters
    )
    # Ordering by `<=>` is what lets the planner use the HNSW index.
    stmt = stmt.where(ProductChunk.embedding_model == embedder_name).order_by(distance).limit(n)
    return [
        _Candidate(
            chunk_id=row.id,
            product_id=row.product_id,
            distance=float(row.distance),
            vector_rank=rank,
        )
        for rank, row in enumerate(db.execute(stmt), start=1)
    ]


def _keyword_candidates(
    db: Session,
    query: str,
    query_vector: list[float] | None,
    embedder_name: str | None,
    filters: SearchFilters,
    n: int,
    min_rank: float = 0.0,
) -> list[_Candidate]:
    tsquery = _or_tsquery(query)
    rank = func.ts_rank(ProductChunk.search_tsv, tsquery)
    columns: list[ColumnElement[Any] | InstrumentedAttribute[Any]] = [
        ProductChunk.id,
        ProductChunk.product_id,
        rank.label("rank"),
    ]
    if query_vector is not None and embedder_name is not None:
        # Also report a cosine distance for keyword hits, but only where the chunk
        # lives in the active vector space -- otherwise it would be meaningless.
        columns.append(
            case(
                (
                    ProductChunk.embedding_model == embedder_name,
                    ProductChunk.embedding.cosine_distance(query_vector),
                ),
                else_=None,
            ).label("distance")
        )
    stmt = _joined(select(*columns), filters)
    stmt = (
        stmt.where(ProductChunk.search_tsv.op("@@")(tsquery), rank >= min_rank)
        .order_by(rank.desc(), ProductChunk.id)
        .limit(n)
    )
    candidates: list[_Candidate] = []
    for position, row in enumerate(db.execute(stmt), start=1):
        raw_distance = row._mapping.get("distance")
        candidates.append(
            _Candidate(
                chunk_id=row.id,
                product_id=row.product_id,
                distance=float(raw_distance) if raw_distance is not None else None,
                keyword_score=float(row.rank),
                keyword_rank=position,
            )
        )
    return candidates


def _merge(vector: list[_Candidate], keyword: list[_Candidate]) -> dict[int, _Candidate]:
    merged: dict[int, _Candidate] = {c.chunk_id: c for c in vector}
    for cand in keyword:
        existing = merged.get(cand.chunk_id)
        if existing is None:
            merged[cand.chunk_id] = cand
            continue
        existing.keyword_score = cand.keyword_score
        existing.keyword_rank = cand.keyword_rank
    return merged


def search_chunks(
    db: Session,
    query: str,
    *,
    limit: int = 10,
    filters: SearchFilters | None = None,
    mode: SearchMode = "hybrid",
    embedder: Embedder | None = None,
) -> list[SearchHit]:
    """Retrieve up to ``limit`` distinct products for ``query``, each with a citation.

    Every hit carries the product *and* supplier metadata needed to cite it, so a
    downstream answer can attribute each claim to a real listing.
    """
    settings = get_settings()
    filters = filters or SearchFilters()
    limit = max(1, min(limit, settings.max_page_size))
    # Over-fetch: several chunks of one product collapse into one result.
    n = min(settings.search_candidate_cap, limit * max(1, settings.search_overfetch))

    query_vector: list[float] | None = None
    embedder_name: str | None = None
    if mode != "keyword":
        embedder = embedder or build_embedder()
        embedder_name = embedder.name
        query_vector = embedder.embed_query(query)

    vector: list[_Candidate] = []
    if query_vector is not None and embedder_name is not None:
        # An HNSW scan yields at most ef_search rows; widen it to cover `n`.
        # `is_local=true` scopes the setting to this transaction.
        db.execute(
            select(func.set_config("hnsw.ef_search", str(max(settings.hnsw_ef_search, n)), True))
        )
        vector = _vector_candidates(db, query_vector, embedder_name, filters, n)
    keyword: list[_Candidate] = []
    if mode != "vector":
        # Keyword-only mode keeps every match; hybrid drops weak ones (see module doc).
        min_rank = settings.hybrid_keyword_min_rank if mode == "hybrid" else 0.0
        keyword = _keyword_candidates(
            db, query, query_vector, embedder_name, filters, n, min_rank=min_rank
        )

    candidates = _merge(vector, keyword)
    fused = reciprocal_rank_fusion(
        [[c.chunk_id for c in vector], [c.chunk_id for c in keyword]],
        k=settings.rrf_k,
        weights=[1.0, settings.hybrid_keyword_weight],
    )

    def sort_key(chunk_id: int) -> tuple[float, float, int]:
        distance = candidates[chunk_id].distance
        return (-fused[chunk_id], distance if distance is not None else 2.0, chunk_id)

    # Product-level dedupe: keep each product's best-ranked chunk.
    chosen: list[_Candidate] = []
    seen_products: set[int] = set()
    for chunk_id in sorted(fused, key=sort_key):
        cand = candidates[chunk_id]
        if cand.product_id in seen_products:
            continue
        seen_products.add(cand.product_id)
        chosen.append(cand)
        if len(chosen) == limit:
            break
    if not chosen:
        return []

    # Load content and citation metadata only for the final hits (not the
    # embeddings of every candidate).
    rows = db.execute(
        select(ProductChunk, Product, Supplier)
        .options(load_only(ProductChunk.id, ProductChunk.section, ProductChunk.content))
        .join(Product, ProductChunk.product_id == Product.id)
        .join(Supplier, Product.supplier_id == Supplier.id)
        .where(ProductChunk.id.in_([c.chunk_id for c in chosen]))
    ).all()
    by_id = {chunk.id: (chunk, product, supplier) for chunk, product, supplier in rows}

    hits: list[SearchHit] = []
    for cand in chosen:
        chunk, product, supplier = by_id[cand.chunk_id]
        hits.append(
            SearchHit(
                chunk_id=chunk.id,
                section=chunk.section,
                content=chunk.content,
                score=fused[cand.chunk_id],
                # pgvector cosine distance is 1 - cosine_similarity.
                similarity=1.0 - cand.distance if cand.distance is not None else None,
                distance=cand.distance,
                keyword_score=cand.keyword_score,
                vector_rank=cand.vector_rank,
                keyword_rank=cand.keyword_rank,
                citation=build_citation(product, supplier),
            )
        )
    return hits
