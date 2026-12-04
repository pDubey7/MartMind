"""Application settings, loaded from the environment (12-factor)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProvider = Literal["openai", "voyage", "hash"]


class Settings(BaseSettings):
    """Runtime configuration for the MartMind backend."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Database -------------------------------------------------------
    database_url: PostgresDsn = Field(
        default=PostgresDsn("postgresql+psycopg://martmind:martmind@localhost:5434/martmind"),
        description="SQLAlchemy URL for the pgvector-enabled Postgres instance.",
    )
    db_echo: bool = False

    # --- Vision LLM (Anthropic) ----------------------------------------
    anthropic_api_key: str | None = Field(
        default=None,
        description=(
            "Anthropic API key. If unset the SDK falls back to an "
            "`ant auth login` profile."
        ),
    )
    vision_model: str = "claude-opus-5"
    vision_max_tokens: int = 8000
    #: Server-side refusal fallbacks: on a policy decline the API retries the same
    #: request on a fallback model inside the same call. See README.
    vision_enable_fallbacks: bool = True

    # --- Embeddings -----------------------------------------------------
    #: Anthropic does not serve an embeddings endpoint, so the embedder is a
    #: separate, pluggable provider. See `app/services/embeddings.py`.
    #: `hash` is a deterministic offline embedder kept for tests only; it captures
    #: lexical overlap, not meaning. Production retrieval uses a real model.
    embedding_provider: EmbeddingProvider = "openai"
    embedding_dim: int = 1536
    embedding_model: str = "text-embedding-3-small"
    openai_api_key: str | None = None
    voyage_api_key: str | None = None
    embedding_batch_size: int = 64

    # --- Retrieval ------------------------------------------------------
    #: Reciprocal-rank-fusion constant. 60 is the value from the original RRF
    #: paper (Cormack et al., 2009); it damps the influence of top ranks.
    rrf_k: int = 60
    #: Candidates fetched per retriever = limit * search_overfetch (capped), so
    #: deduping several chunks of one product still leaves `limit` products.
    search_overfetch: int = 4
    search_candidate_cap: int = 200
    #: HNSW search breadth. An HNSW index scan returns at most ef_search rows, so
    #: it is raised per query to at least the candidate count.
    hnsw_ef_search: int = 100

    # --- Ingestion ------------------------------------------------------
    chunk_max_chars: int = 900
    chunk_overlap_chars: int = 120
    max_image_bytes: int = 10 * 1024 * 1024

    # --- API ------------------------------------------------------------
    api_title: str = "MartMind"
    default_page_size: int = 20
    max_page_size: int = 100

    @property
    def sync_database_url(self) -> str:
        """The database URL as a plain string for SQLAlchemy/Alembic."""
        return str(self.database_url)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
