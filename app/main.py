"""MartMind FastAPI application."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, health, ingest, products, search, suppliers
from app.config import get_settings

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

settings = get_settings()

app = FastAPI(
    title=settings.api_title,
    version="0.1.0",
    summary="An Agentic B2B Catalog Assistant",
    description=(
        "Catalog backend for a B2B marketplace: supplier/product CRUD, a RAG "
        "ingestion pipeline over `product_chunk`, citation-ready similarity search, "
        "and multimodal ingestion that turns a listing image into a saved, embedded "
        "product via a vision LLM."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(suppliers.router)
app.include_router(products.router)
app.include_router(ingest.router)
app.include_router(search.router)
app.include_router(admin.router)


@app.get("/", tags=["system"], summary="Service banner")
def root() -> dict[str, str]:
    """Point callers at the interactive docs."""
    return {"service": settings.api_title, "docs": "/docs", "health": "/health"}
