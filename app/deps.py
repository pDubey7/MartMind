"""Shared FastAPI dependencies."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.services.embeddings import Embedder, build_embedder

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]


def get_embedder() -> Embedder:
    """Provide the configured embedder (cheap to build; providers are stateless)."""
    return build_embedder()


CurrentEmbedder = Annotated[Embedder, Depends(get_embedder)]


class Pagination:
    """`limit`/`offset` pagination bounded by settings."""

    def __init__(
        self,
        limit: Annotated[int, Query(ge=1, le=100, description="Max rows to return.")] = 20,
        offset: Annotated[int, Query(ge=0, description="Rows to skip.")] = 0,
    ) -> None:
        self.limit = limit
        self.offset = offset


PageParams = Annotated[Pagination, Depends(Pagination)]
