"""MartMind FastAPI application."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.agent.service import close_agent_resources
from app.api import admin, agent, ask, health, ingest, products, search, suppliers
from app.config import get_settings
from app.services.embeddings import (
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingRateLimitError,
)
from app.services.llm import LLMError

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

settings = get_settings()

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    close_agent_resources()  # the agent checkpointer's connection pool


app = FastAPI(
    lifespan=lifespan,
    title=settings.api_title,
    version="0.1.0",
    summary="An Agentic B2B Catalog Assistant",
    description=(
        "Catalog backend for a B2B marketplace: supplier/product CRUD, a RAG "
        "ingestion pipeline over `product_chunk`, hybrid (vector + keyword) search, "
        "grounded question answering with validated citations (`/ask`), a LangGraph "
        "tool-calling agent with claim-level validation and memory (`/agent/chat`), "
        "and multimodal ingestion that turns a listing image into a saved, embedded "
        "product via a vision LLM."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
    # Lets the frontend read Retry-After on 429s for its quota message.
    expose_headers=["Retry-After"],
)


@app.exception_handler(EmbeddingError)
def embedding_error_handler(request: Request, exc: EmbeddingError) -> JSONResponse:
    """Misconfiguration (missing/rejected key) is 503, exhausted quota 429, else 502."""
    headers: dict[str, str] = {}
    if isinstance(exc, EmbeddingConfigError):
        code = status.HTTP_503_SERVICE_UNAVAILABLE
    elif isinstance(exc, EmbeddingRateLimitError):
        code = status.HTTP_429_TOO_MANY_REQUESTS
        if exc.retry_after is not None:
            headers["Retry-After"] = str(max(1, round(exc.retry_after)))
    else:
        code = status.HTTP_502_BAD_GATEWAY
    return JSONResponse(status_code=code, content={"detail": str(exc)}, headers=headers)


@app.exception_handler(LLMError)
def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    """Chat-model failures carry their own status (503 config, 429 quota, 502 upstream)."""
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


app.include_router(health.router)
app.include_router(suppliers.router)
app.include_router(products.router)
app.include_router(ingest.router)
app.include_router(search.router)
app.include_router(ask.router)
app.include_router(agent.router)
app.include_router(admin.router)


@app.get("/", tags=["system"], summary="Service banner")
def root() -> dict[str, str]:
    """Point callers at the interactive docs."""
    return {"service": settings.api_title, "docs": "/docs", "health": "/health"}
