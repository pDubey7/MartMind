"""Shared FastAPI dependencies."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Query
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.services.embeddings import Embedder, LazyEmbedder
from app.services.llm import build_chat_model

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


def get_chat_model_factory() -> Callable[[], BaseChatModel]:
    """Provide a builder for the configured chat model, called only when needed.

    A factory rather than a model so that answers which never reach the LLM (e.g.
    nothing relevant was retrieved) neither build a client nor need an API key.
    """
    return build_chat_model


ChatModelFactory = Annotated[Callable[[], BaseChatModel], Depends(get_chat_model_factory)]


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
