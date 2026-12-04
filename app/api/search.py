"""Hybrid product search, returning one citation-ready hit per product."""

from __future__ import annotations

from decimal import Decimal

from fastapi import APIRouter, Query

from app.config import get_settings
from app.deps import CurrentEmbedder, DbSession
from app.schemas import SearchMode, SearchResponse
from app.services.retrieval import SearchFilters, search_chunks

router = APIRouter(tags=["search"])

_MAX = get_settings().max_page_size


@router.get("/search", response_model=SearchResponse, summary="Hybrid product search")
def search(
    db: DbSession,
    embedder: CurrentEmbedder,
    q: str = Query(..., min_length=1, description="Natural-language buyer query."),
    limit: int = Query(10, ge=1, le=_MAX, description="Max products to return."),
    mode: SearchMode = Query(
        "hybrid", description="`hybrid` (vector + keyword, RRF-fused), `vector` or `keyword`."
    ),
    category: str | None = Query(None, description="Restrict to one category."),
    verified_only: bool = Query(False, description="Only verified suppliers."),
    min_price: Decimal | None = Query(None, ge=0, description="Minimum unit price (INR)."),
    max_price: Decimal | None = Query(None, ge=0, description="Maximum unit price (INR)."),
    city: str | None = Query(None, description="Supplier city, case-insensitive."),
    supplier_id: int | None = Query(None, description="Restrict to one supplier."),
) -> SearchResponse:
    """Vector and keyword retrieval over `product_chunk`, fused with reciprocal rank
    fusion and deduplicated to one hit (the best chunk) per product.

    Each hit carries the product and supplier metadata needed to cite it, which is
    what a downstream RAG answer uses to attribute its claims.
    """
    filters = SearchFilters(
        category=category,
        verified_only=verified_only,
        min_price=min_price,
        max_price=max_price,
        city=city,
        supplier_id=supplier_id,
    )
    hits = search_chunks(db, q, limit=limit, filters=filters, mode=mode, embedder=embedder)
    return SearchResponse(query=q, mode=mode, hits=hits)
