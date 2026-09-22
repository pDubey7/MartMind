"""Similarity search over product chunks, returning citation-ready hits."""

from __future__ import annotations

from fastapi import APIRouter, Query

from app.deps import CurrentEmbedder, DbSession
from app.schemas import SearchResponse
from app.services.retrieval import search_chunks

router = APIRouter(tags=["search"])


@router.get("/search", response_model=SearchResponse, summary="Semantic product search")
def search(
    db: DbSession,
    embedder: CurrentEmbedder,
    q: str = Query(..., min_length=1, description="Natural-language buyer query."),
    limit: int = Query(10, ge=1, le=100, description="Max chunks to return."),
    category: str | None = Query(None, description="Restrict to one category."),
    verified_only: bool = Query(False, description="Only verified suppliers."),
) -> SearchResponse:
    """Cosine-similarity search over `product_chunk`.

    Each hit carries the product and supplier metadata needed to cite it, which is
    what a downstream RAG answer uses to attribute its claims.
    """
    hits = search_chunks(
        db, q, limit=limit, category=category, verified_only=verified_only, embedder=embedder
    )
    return SearchResponse(query=q, hits=hits)
