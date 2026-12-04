"""Shared FastAPI dependencies."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.services.embeddings import Embedder, LazyEmbedder

_settings = get_settings()

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]


def get_embedder() -> Embedder:
    """Provide the configured embedder, built lazily on its first ``embed`` call.

    Lazy so that requests which never embed (e.g. ``/search?mode=keyword``) do
    not fail when the embedding provider has no API key.
    """
    return LazyEmbedder()


CurrentEmbedder = Annotated[Embedder, Depends(get_embedder)]


class Pagination:
    """`limit`/`offset` pagination bounded by `MAX_PAGE_SIZE` / `DEFAULT_PAGE_SIZE`."""

    def __init__(
        self,
        limit: Annotated[
            int, Query(ge=1, le=_settings.max_page_size, description="Max rows to return.")
        ] = _settings.default_page_size,
        offset: Annotated[int, Query(ge=0, description="Rows to skip.")] = 0,
    ) -> None:
        self.limit = limit
        self.offset = offset


PageParams = Annotated[Pagination, Depends(Pagination)]
