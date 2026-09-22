"""Multimodal ingestion: a listing image becomes a saved, embedded product."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.config import get_settings
from app.deps import CurrentEmbedder, DbSession
from app.models import Product
from app.schemas import ImageIngestResponse, ProductWithSupplier
from app.services.ingest import create_product_from_extraction
from app.services.vision import (
    VisionExtractionError,
    extract_product_from_image,
    validate_image,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post(
    "/from-image",
    response_model=ImageIngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a product from a listing image (vision LLM)",
    responses={
        415: {"description": "Unsupported image media type"},
        422: {"description": "Image is unclear or not a catalogueable product listing"},
        502: {"description": "Vision model unavailable or returned no structured output"},
    },
)
def ingest_from_image(
    db: DbSession,
    embedder: CurrentEmbedder,
    file: UploadFile = File(..., description="Product listing image (JPEG/PNG/WebP/GIF)."),
    supplier_id: int = Form(..., description="Supplier that will own the created product."),
    hint: str | None = Form(None, description="Optional seller-supplied context for the model."),
    source_url: str | None = Form(None, description="Original listing URL, stored for citations."),
    image_url: str | None = Form(None, description="Public URL of this image, if hosted."),
) -> ImageIngestResponse:
    """Extract structured attributes from an image, then persist and embed them.

    The vision model is constrained by a Pydantic structured-output schema, so the
    response is validated attributes rather than free text. Unusable images are
    rejected with a clear 422 instead of a hallucinated product.
    """
    settings = get_settings()
    raw = file.file.read()

    try:
        media_type = validate_image(raw, file.content_type, settings)
        extraction, model_id = extract_product_from_image(raw, media_type, hint=hint)
    except VisionExtractionError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc

    try:
        product, chunk_count = create_product_from_extraction(
            db,
            extraction,
            supplier_id=supplier_id,
            image_url=image_url,
            source_url=source_url,
            embedder=embedder,
        )
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    db.commit()

    stored = db.scalars(
        select(Product).options(selectinload(Product.supplier)).where(Product.id == product.id)
    ).one()

    logger.info(
        "Ingested product %s from image (%d chunks, confidence=%.2f)",
        stored.id,
        chunk_count,
        extraction.confidence,
    )
    return ImageIngestResponse(
        product=ProductWithSupplier.model_validate(stored),
        extraction=extraction,
        chunks_indexed=chunk_count,
        model=model_id,
    )
