"""Liveness / readiness endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from sqlalchemy import func, select, text

from app.config import get_settings
from app.deps import DbSession
from app.models import Product, ProductChunk, Supplier
from app.services.embeddings import embedder_name

router = APIRouter(tags=["system"])


@router.get("/health", summary="Service and database health")
def health(db: DbSession) -> dict[str, Any]:
    """Report service status, database reachability and catalog size."""
    settings = get_settings()
    active_model = embedder_name(settings)
    status: dict[str, Any] = {
        "status": "ok",
        "service": settings.api_title,
        "embedding_provider": settings.embedding_provider,
        "embedding_dim": settings.embedding_dim,
        "embedding_model": active_model,
        "vision_provider": settings.vision_provider,
        "vision_model": (
            settings.gemini_vision_model
            if settings.vision_provider == "gemini"
            else settings.vision_model
        ),
        "llm_provider": settings.llm_provider,
        "llm_model": (
            settings.gemini_chat_model
            if settings.llm_provider == "gemini"
            else settings.anthropic_chat_model
        ),
    }
    try:
        db.execute(text("SELECT 1"))
        status["database"] = "ok"
        status["pgvector"] = bool(
            db.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            ).scalar()
        )
        status["counts"] = {
            "suppliers": db.scalar(select(func.count()).select_from(Supplier)) or 0,
            "products": db.scalar(select(func.count()).select_from(Product)) or 0,
            "chunks": db.scalar(select(func.count()).select_from(ProductChunk)) or 0,
        }
        # Chunks embedded by another model are invisible to vector search until
        # they are re-embedded with `POST /reindex`.
        indexed = {
            model: count
            for model, count in db.execute(
                select(ProductChunk.embedding_model, func.count()).group_by(
                    ProductChunk.embedding_model
                )
            ).tuples()
        }
        stale = sum(count for model, count in indexed.items() if model != active_model)
        status["index"] = {"models": indexed, "stale_chunks": stale, "stale": stale > 0}
    except Exception as exc:  # noqa: BLE001 - health must report, never raise
        status["status"] = "degraded"
        status["database"] = f"error: {type(exc).__name__}"
    return status
