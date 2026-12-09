"""Application settings, loaded from the environment (12-factor)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProvider = Literal["gemini", "openai", "voyage", "hash"]
VisionProvider = Literal["gemini", "anthropic"]
LLMProvider = Literal["gemini", "anthropic"]

#: Model used when ``EMBEDDING_MODEL`` is unset, per provider.
DEFAULT_EMBEDDING_MODELS: dict[str, str] = {
    "gemini": "gemini-embedding-001",
    "openai": "text-embedding-3-small",
    "voyage": "voyage-3.5",
    "hash": "v1",
}


class Settings(BaseSettings):
    """Runtime configuration for the MartMind backend."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True
    )

    # --- Database -------------------------------------------------------
    database_url: PostgresDsn = Field(
        default=PostgresDsn("postgresql+psycopg://martmind:martmind@localhost:5434/martmind"),
        description="SQLAlchemy URL for the pgvector-enabled Postgres instance.",
    )
    db_echo: bool = False

    # --- Providers ------------------------------------------------------
    #: Google AI Studio key; the default provider for embeddings, vision and chat.
    gemini_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )
    #: Client-side cap on Gemini embedding *texts* per minute (the free tier's
    #: ~100/min quota counts each text in a batch). Staying under it avoids 429s
    #: instead of reacting to them. 0 disables throttling.
    gemini_requests_per_minute: int = 90
    #: Client-side cap on Gemini *chat* calls per minute, shared by /ask and the
    #: agent. The free tier's per-minute chat quota is small: live sessions hit 429
    #: at ~6-8 calls/minute, even with this cap at 8 (quota reset within a
    #: minute), so the default stays under that. 0 disables.
    gemini_chat_requests_per_minute: int = 5

    # --- Vision LLM ------------------------------------------------------
    vision_provider: VisionProvider = "gemini"
    #: Measured on a free-tier key (Dec 2026): gemini-3.5-flash answers in ~2 s,
    #: gemini-3.8-flash in 20-70 s. Both support structured output and images.
    gemini_vision_model: str = "gemini-3.5-flash"

    # --- Chat LLM (RAG answers and the agent) ---------------------------
    llm_provider: LLMProvider = "gemini"
    #: Flash-Lite, not Flash: on the free tier gemini-3.5-flash allows only 20
    #: requests/day per model (GenerateRequestsPerDayPerProjectPerModel-FreeTier),
    #: i.e. ~5-10 agent turns a day. Quotas are per model, so chat and vision
    #: (gemini-3.5-flash) do not compete.
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    anthropic_chat_model: str = "claude-sonnet-5-5"
    #: Unset leaves the model's default sampling (Gemini 3 models ignore it anyway).
    llm_temperature: float | None = None
    #: Gemini 3 thinking depth (low/medium/high; 3.8 Flash rejects "minimal").
    #: Thinking is on by default and slows short replies down; grounded RAG over a
    #: handful of retrieved products rarely needs more than "low".
    gemini_thinking_level: Literal["low", "medium", "high"] = "low"
    llm_max_output_tokens: int = 2048
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2

    # --- Anthropic (optional alternative provider) ----------------------
    anthropic_api_key: str | None = Field(
        default=None,
        description=(
            "Anthropic API key. If unset the SDK falls back to an "
            "`ant auth login` profile."
        ),
    )
    #: Claude model used when ``VISION_PROVIDER=anthropic``.
    vision_model: str = "claude-opus-5"
    vision_max_tokens: int = 8000
    #: Server-side refusal fallbacks: on a policy decline the API retries the same
    #: request on a fallback model inside the same call. See README.
    vision_enable_fallbacks: bool = True

    # --- Embeddings -----------------------------------------------------
    #: The embedder is a pluggable provider. See `app/services/embeddings.py`.
    #: `hash` is a deterministic offline embedder kept for tests only; it captures
    #: lexical overlap, not meaning. Production retrieval uses a real model.
    embedding_provider: EmbeddingProvider = "gemini"
    embedding_dim: int = 1536
    #: Unset means the provider's default (see ``DEFAULT_EMBEDDING_MODELS``).
    embedding_model: str | None = None
    openai_api_key: str | None = None
    voyage_api_key: str | None = None
    #: Texts per embedding request (Gemini's batch endpoint accepts at most 100).
    embedding_batch_size: int = 64
    #: Attempts per embedding request, including the first; 429/5xx/transport
    #: errors are retried with exponential backoff.
    embedding_max_attempts: int = 6

    # --- Retrieval ------------------------------------------------------
    #: Reciprocal-rank-fusion constant. 60 is the value from the original RRF
    #: paper (Cormack et al., 2009); it damps the influence of top ranks.
    rrf_k: int = 60
    #: Hybrid only: RRF weight of the keyword list (the vector list has 1.0) and
    #: the ts_rank a keyword hit needs to take part. Tuned on eval/queries.json:
    #: MRR 0.85 -> 1.00 (`python -m eval.run_eval fusion` picks it; see METRICS.md).
    hybrid_keyword_weight: float = Field(default=0.75, ge=0.0, le=1.0)
    hybrid_keyword_min_rank: float = Field(default=0.03, ge=0.0)
    #: Candidates fetched per retriever = limit * search_overfetch (capped), so
    #: deduping several chunks of one product still leaves `limit` products.
    search_overfetch: int = 4
    search_candidate_cap: int = 200
    #: HNSW search breadth. An HNSW index scan returns at most ef_search rows, so
    #: it is raised per query to at least the candidate count.
    hnsw_ef_search: int = 100

    # --- RAG answers (/ask) ---------------------------------------------
    #: Hits below this cosine similarity are not given to the model; with none
    #: above it, /ask answers "not found" without calling the LLM. Calibrated for
    #: gemini-embedding-001 @ 1536-d on the seed catalog: on-topic queries scored a
    #: top-1 of 0.62-0.72, off-topic ones 0.51-0.54. Recalibrate per embedding model.
    ask_min_similarity: float = 0.58
    #: Max characters of a product description quoted into a source block.
    ask_source_max_chars: int = 1500

    # --- Agent (LangGraph) ----------------------------------------------
    #: Tool-calling rounds per question. Each round is one LLM call; at the cap the
    #: model must answer. Independent tool calls run in parallel within a round.
    agent_max_tool_steps: int = 3
    #: Validation-driven retries per question (each costs one more LLM call).
    agent_max_retries: int = 2
    agent_top_k: int = 5
    #: Messages of earlier turns (questions and final answers only) sent to the
    #: model; tool traffic from earlier turns is not resent.
    agent_history_messages: int = 12
    #: `postgres` (PostgresSaver, survives restarts) or `memory` (per process).
    agent_checkpointer: Literal["postgres", "memory"] = "postgres"

    # --- Ingestion ------------------------------------------------------
    chunk_max_chars: int = 900
    chunk_overlap_chars: int = 120
    #: Checked (with the file signature and the supplier) before any vision call.
    max_image_bytes: int = 10 * 1024 * 1024
    #: Image ingestions at or above this self-reported confidence, with a category
    #: that maps onto the taxonomy, are published and indexed; the rest are saved
    #: as drafts (not embedded, not searchable) for `POST /ingest/drafts/{id}/approve`.
    ingest_publish_min_confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    # --- API ------------------------------------------------------------
    api_title: str = "MartMind"
    #: Comma-separated browser origins allowed by CORS (the frontend). No wildcard:
    #: anything not listed gets no CORS headers, so browsers block its requests.
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    default_page_size: int = 20
    max_page_size: int = 100

    @property
    def resolved_embedding_model(self) -> str:
        """``EMBEDDING_MODEL`` if set, else the provider's default model."""
        return self.embedding_model or DEFAULT_EMBEDDING_MODELS[self.embedding_provider]

    @property
    def cors_origin_list(self) -> list[str]:
        origins = (origin.strip().rstrip("/") for origin in self.cors_origins.split(","))
        return [origin for origin in origins if origin]

    @property
    def sync_database_url(self) -> str:
        """The database URL as a plain string for SQLAlchemy/Alembic."""
        return str(self.database_url)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
