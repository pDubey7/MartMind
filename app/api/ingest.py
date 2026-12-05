"""Multimodal ingestion: a listing image becomes a catalog product (or a draft).

Pipeline (``app.services.ingest``): checks that need no model call (supplier,
size, real file type, duplicate image) -> one vision call with a taxonomy-
constrained schema -> category mapping, MOQ fill and a draft-vs-published
decision -> save. Published products are embedded immediately; drafts wait in
``GET /ingest/drafts`` for a reviewer.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.config import get_settings
from app.deps import CurrentEmbedder, DbSession, PageParams
from app.models import DRAFT, Product
from app.schemas import (
    CategoryMapping,
    DraftApproval,
    DraftApproved,
    ImageIngestResponse,
    Page,
    ProductWithSupplier,
)
from app.services.ingest import (
    IngestError,
    check_upload,
    extract_listing,
    publish_draft,
    save_listing,
)
from app.services.taxonomy import CATEGORIES, map_category

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["ingest"])


def _with_supplier(db: DbSession, product_id: int) -> Product:
    return db.scalars(
        select(Product).options(selectinload(Product.supplier)).where(Product.id == product_id)
    ).one()


@router.post(
    "/from-image",
    response_model=ImageIngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a product (or a draft for review) from a listing image",
    responses={
        404: {"description": "Supplier does not exist (checked before the vision call)"},
        409: {"description": "This supplier already ingested this exact image"},
        413: {"description": "Image is over MAX_IMAGE_BYTES"},
        415: {"description": "Not a JPEG/PNG/WebP/GIF by its file signature"},
        422: {"description": "Image is unclear or not a catalogueable product listing"},
        429: {"description": "Vision model rate limited"},
        502: {"description": "Vision model unavailable or returned no structured output"},
        503: {"description": "Vision provider credentials missing or rejected"},
    },
)
def ingest_from_image(
    db: DbSession,
    embedder: CurrentEmbedder,
    file: UploadFile = File(..., description="Product listing image (JPEG/PNG/WebP/GIF)."),
    supplier_id: int = Form(..., description="Supplier that will own the created product."),
    hint: str | None = Form(None, description="Optional seller-supplied context for the model."),
    moq: int | None = Form(
        None, ge=1, description="Seller's minimum order quantity; overrides the image."
    ),
    source_url: str | None = Form(None, description="Original listing URL, stored for citations."),
    image_url: str | None = Form(None, description="Public URL of this image, if hosted."),
) -> ImageIngestResponse:
    """Extract structured attributes from an image, then save them.

    Confident extractions whose category maps onto the taxonomy are published and
    indexed at once. Anything else is saved as a **draft** with ``review_reasons``:
    not embedded, invisible to search, ``/ask`` and the agent until approved.
    """
    settings = get_settings()
    # Read one byte past the limit: enough to reject an oversized upload without
    # loading all of it.
    raw = file.file.read(settings.max_image_bytes + 1)
    try:
        upload = check_upload(
            raw, file.content_type, settings=settings, db=db, supplier_id=supplier_id
        )
        listing = extract_listing(
            raw, file.content_type, settings=settings, hint=hint, moq_override=moq,
            upload=upload,
        )
        product, chunk_count = save_listing(
            db, listing, supplier_id=supplier_id, image_url=image_url, source_url=source_url,
            embedder=embedder,
        )
    except IngestError as exc:
        db.rollback()
        raise HTTPException(exc.status_code, str(exc)) from exc
    db.commit()

    plan = listing.plan
    logger.info(
        "Ingested product %s from image as %s (%d chunks, confidence=%.2f, category=%s/%s)",
        product.id, plan.status, chunk_count, listing.extraction.confidence,
        plan.category.category, plan.category.match,
    )
    return ImageIngestResponse(
        product=ProductWithSupplier.model_validate(_with_supplier(db, product.id)),
        extraction=listing.extraction,
        status=plan.status,
        review_reasons=plan.reasons,
        category_mapping=CategoryMapping(
            raw=plan.category.raw, category=plan.category.category, match=plan.category.match
        ),
        moq_source=plan.moq_source,
        chunks_indexed=chunk_count,
        model=listing.model,
    )


@router.get(
    "/categories", response_model=list[str], summary="The fixed catalog taxonomy"
)
def taxonomy() -> list[str]:
    """Categories a published product may have (for review UIs)."""
    return list(CATEGORIES)


@router.get(
    "/drafts",
    response_model=Page[ProductWithSupplier],
    summary="Image ingestions held for review",
)
def list_drafts(
    db: DbSession,
    page: PageParams,
    supplier_id: int | None = Query(None, description="Only this supplier's drafts."),
) -> Page[ProductWithSupplier]:
    """Drafts, newest first, each with its ``review_reasons`` and confidence."""
    filters = [Product.status == DRAFT]
    if supplier_id is not None:
        filters.append(Product.supplier_id == supplier_id)
    total = db.scalar(select(func.count()).select_from(Product).where(*filters)) or 0
    rows = db.scalars(
        select(Product)
        .options(selectinload(Product.supplier))
        .where(*filters)
        .order_by(Product.id.desc())
        .limit(page.limit)
        .offset(page.offset)
    ).all()
    return Page[ProductWithSupplier](
        items=[ProductWithSupplier.model_validate(row) for row in rows],
        total=total, limit=page.limit, offset=page.offset,
    )


def _draft_or_404(db: DbSession, product_id: int) -> Product:
    product = db.get(Product, product_id)
    if product is None or product.status != DRAFT:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No draft with id {product_id}")
    return product


@router.post(
    "/drafts/{product_id}/approve",
    response_model=DraftApproved,
    summary="Publish a draft, optionally with corrections",
    responses={
        404: {"description": "No such draft"},
        422: {"description": "Category is not in the taxonomy"},
    },
)
def approve_draft(
    product_id: int,
    db: DbSession,
    embedder: CurrentEmbedder,
    edits: DraftApproval | None = None,
) -> DraftApproved:
    """Apply the reviewer's edits, publish the draft and embed it for search."""
    product = _draft_or_404(db, product_id)
    changes = edits.model_dump(exclude_unset=True) if edits else {}
    if "category" in changes:
        mapped = map_category(changes["category"]).category
        if mapped is None:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"Category {changes['category']!r} is not in the catalog taxonomy; "
                f"choose one of: {', '.join(CATEGORIES)}.",
            )
        changes["category"] = mapped
    for field, value in changes.items():
        setattr(product, field, value)
    try:
        chunk_count = publish_draft(db, product, embedder=embedder)
    except IngestError as exc:
        db.rollback()
        raise HTTPException(exc.status_code, str(exc)) from exc
    db.commit()
    logger.info("Approved draft %s (%d chunks)", product_id, chunk_count)
    return DraftApproved(
        product=ProductWithSupplier.model_validate(_with_supplier(db, product_id)),
        chunks_indexed=chunk_count,
    )


@router.delete(
    "/drafts/{product_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Reject (delete) a draft",
)
def reject_draft(product_id: int, db: DbSession) -> Response:
    db.delete(_draft_or_404(db, product_id))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
