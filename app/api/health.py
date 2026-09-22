"""Liveness / readiness endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from sqlalchemy import func, select, text

from app.config import get_settings
from app.deps import DbSession
from app.models import Product, ProductChunk, Supplier

router = APIRouter(tags=["system"])


@router.get("/health", summary="Service and database health")
def health(db: DbSession) -> dict[str, Any]:
    """Report service status, database reachability and catalog size."""
    settings = get_settings()
    status: dict[str, Any] = {
        "status": "ok",
        "service": settings.api_title,
        "embedding_provider": settings.embedding_provider,
        "embedding_dim": settings.embedding_dim,
        "vision_model": settings.vision_model,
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
    except Exception as exc:  # noqa: BLE001 - health must report, never raise
        status["status"] = "degraded"
        status["database"] = f"error: {type(exc).__name__}"
    return status
