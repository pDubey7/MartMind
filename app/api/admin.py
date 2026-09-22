"""Administrative endpoints: seeding and bulk re-indexing."""

from __future__ import annotations

from fastapi import APIRouter, Query

from app.deps import CurrentEmbedder, DbSession
from app.seed import seed_database
from app.services.ingest import reindex_all

router = APIRouter(tags=["admin"])


@router.post("/seed", summary="Populate the database with demo catalog data")
def seed(
    db: DbSession,
    embedder: CurrentEmbedder,
    reset: bool = Query(False, description="Delete existing catalog rows before seeding."),
) -> dict[str, int | bool]:
    """Load ~45 realistic Indian B2B products across 7 categories, fully embedded.

    Idempotent: a second call is a no-op unless `reset=true`.
    """
    result = seed_database(db, reset=reset, embedder=embedder)
    return {
        "suppliers": result.suppliers,
        "products": result.products,
        "chunks": result.chunks,
        "skipped": result.skipped,
    }


@router.post("/reindex", summary="Rebuild the chunk index for every product")
def reindex(db: DbSession, embedder: CurrentEmbedder) -> dict[str, int]:
    """Re-chunk and re-embed the whole catalog, e.g. after changing provider."""
    total = reindex_all(db, embedder=embedder)
    db.commit()
    return {"chunks_indexed": total}
