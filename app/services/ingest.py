"""Ingestion: product rows into the RAG index, and listing images into products.

Indexing: product row -> chunks -> embeddings -> product_chunk. Only published
products are indexed; drafts are embedded when approved.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Final, Literal

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import DRAFT, PUBLISHED, Product, ProductChunk, Supplier
from app.schemas import ExtractedProduct
from app.services.chunking import build_product_chunks
from app.services.embeddings import Embedder, build_embedder, embed_in_batches
from app.services.taxonomy import CATEGORIES, UNCATEGORIZED, CategoryMatch, map_category
from app.services.vision import (
    VisionExtractionError,
    extract_product_from_image,
    validate_image,
)

logger = logging.getLogger(__name__)


def index_product(db: Session, product: Product, *, embedder: Embedder | None = None) -> int:
    """(Re)build the chunk index for one product. Returns the chunk count.

    Existing chunks for the product are deleted first, so this is idempotent and
    safe to call after any product update.
    """
    settings = get_settings()
    embedder = embedder or build_embedder(settings)

    supplier = product.supplier or db.get(Supplier, product.supplier_id)
    if supplier is None:
        raise ValueError(f"Product {product.id} has no supplier to index against.")

    chunks = build_product_chunks(
        title=product.title,
        category=product.category,
        description=product.description,
        specs=product.specs,
        price=product.price,
        moq=product.moq,
        supplier_name=supplier.name,
        supplier_city=supplier.city,
    )
    if not chunks:
        return 0

    vectors = embed_in_batches(
        embedder, [chunk.content for chunk in chunks], settings.embedding_batch_size
    )

    db.execute(delete(ProductChunk).where(ProductChunk.product_id == product.id))
    db.flush()
    db.add_all(
        [
            ProductChunk(
                product_id=product.id,
                chunk_index=index,
                section=chunk.section,
                content=chunk.content,
                embedding=vector,
                embedding_model=embedder.name,
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
    )
    db.flush()
    logger.info("Indexed %d chunks for product %s", len(chunks), product.id)
    return len(chunks)


def reindex_all(db: Session, *, embedder: Embedder | None = None) -> int:
    """Rebuild the chunk index for every published product. Returns chunks written.

    Drafts are never indexed; any chunks a draft has are removed.
    """
    embedder = embedder or build_embedder()
    db.execute(
        delete(ProductChunk).where(
            ProductChunk.product_id.in_(select(Product.id).where(Product.status == DRAFT))
        )
    )
    total = 0
    for product in db.scalars(select(Product).where(Product.status == PUBLISHED)).all():
        total += index_product(db, product, embedder=embedder)
    return total


# --- Image ingestion pipeline ---------------------------------------------------
#
# check_upload (no model call) -> extract_listing (one vision call + a decision)
# -> save_listing (draft, or published + indexed). The API and
# scripts/ingest_samples.py run the same functions.

MoqSource = Literal["form", "image", "specs"]

_MOQ_KEY_RE: Final = re.compile(
    r"^(?:moq|min(?:imum)?_?order(?:_?(?:quantity|qty))?|min_?qty)$", re.IGNORECASE
)
_FIRST_INT_RE: Final = re.compile(r"\d{1,3}(?:,\d{2,3})+|\d+")


class IngestError(RuntimeError):
    """An upload rejected before or after extraction, with its HTTP status."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class CheckedUpload:
    media_type: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ListingPlan:
    """What will be saved for an extraction, and whether it is published."""

    status: Literal["published", "draft"]
    reasons: list[str]
    category: CategoryMatch
    stored_category: str
    moq: int | None
    moq_source: MoqSource | None
    specs: dict[str, str]


@dataclass(frozen=True, slots=True)
class ExtractedListing:
    extraction: ExtractedProduct
    model: str
    upload: CheckedUpload
    plan: ListingPlan


def find_duplicate(db: Session, supplier_id: int, sha256: str) -> Product | None:
    return db.scalars(
        select(Product).where(Product.supplier_id == supplier_id, Product.image_sha256 == sha256)
    ).first()


def check_upload(
    data: bytes,
    content_type: str | None,
    *,
    settings: Settings,
    db: Session | None = None,
    supplier_id: int | None = None,
) -> CheckedUpload:
    """Every check that needs no model call: supplier, size, real file type, duplicate.

    With ``db`` and ``supplier_id``, an unknown supplier is a 404 and an image this
    supplier already ingested is a 409 (re-extracting it would only spend quota).
    """
    if db is not None and supplier_id is not None and db.get(Supplier, supplier_id) is None:
        raise IngestError(f"Supplier {supplier_id} does not exist.", status_code=404)
    try:
        media_type = validate_image(data, content_type, settings)
    except VisionExtractionError as exc:
        raise IngestError(str(exc), status_code=exc.status_code) from exc
    sha256 = hashlib.sha256(data).hexdigest()
    if db is not None and supplier_id is not None:
        existing = find_duplicate(db, supplier_id, sha256)
        if existing is not None:
            raise IngestError(
                f"This image was already ingested for supplier {supplier_id} as product "
                f"{existing.id} ({existing.status}).",
                status_code=409,
            )
    return CheckedUpload(media_type=media_type, sha256=sha256)


def _parse_moq(value: object) -> int | None:
    match = _FIRST_INT_RE.search(str(value))
    if not match:
        return None
    moq = int(match.group(0).replace(",", ""))
    return moq if moq >= 1 else None


def plan_listing(
    extraction: ExtractedProduct, *, settings: Settings, moq_override: int | None = None
) -> ListingPlan:
    """Map the category, fill the MOQ and decide draft vs published (no I/O)."""
    reasons: list[str] = []
    threshold = settings.ingest_publish_min_confidence
    if extraction.confidence < threshold:
        reasons.append(
            f"model confidence {extraction.confidence:.2f} is below {threshold:.2f}"
        )

    match = map_category(extraction.category, title=extraction.title)
    if match.category is None:
        reasons.append(
            f"category {extraction.category or '(none)'!r} is not in the catalog taxonomy"
        )
    elif not match.confident:
        reasons.append(
            f"category {match.category!r} was guessed from the title "
            f"(the model said {extraction.category or '(none)'!r})"
        )

    specs = {key: value for key, value in extraction.specs.items() if key.strip()}
    moq_keys = [key for key in specs if _MOQ_KEY_RE.match(key.strip())]
    spec_moq = next((m for m in map(_parse_moq, (specs[k] for k in moq_keys)) if m), None)
    for key in moq_keys:  # MOQ is a column, not a spec
        specs.pop(key)

    moq: int | None
    source: MoqSource | None
    if moq_override is not None:
        moq, source = moq_override, "form"
    elif extraction.moq is not None and extraction.moq >= 1:
        moq, source = extraction.moq, "image"
    elif spec_moq is not None:
        moq, source = spec_moq, "specs"
    else:
        moq, source = None, None

    return ListingPlan(
        status="draft" if reasons else "published",
        reasons=reasons,
        category=match,
        stored_category=match.category or UNCATEGORIZED,
        moq=moq,
        moq_source=source,
        specs=specs,
    )


def extract_listing(
    data: bytes,
    content_type: str | None,
    *,
    settings: Settings,
    hint: str | None = None,
    moq_override: int | None = None,
    upload: CheckedUpload | None = None,
    extract: Callable[..., tuple[ExtractedProduct, str]] | None = None,
) -> ExtractedListing:
    """Validate (unless already checked), run the one vision call, plan the listing."""
    checked = upload or check_upload(data, content_type, settings=settings)
    run = extract or extract_product_from_image
    try:
        extraction, model = run(data, checked.media_type, hint=hint, settings=settings)
    except VisionExtractionError as exc:
        raise IngestError(str(exc), status_code=exc.status_code) from exc
    plan = plan_listing(extraction, settings=settings, moq_override=moq_override)
    return ExtractedListing(extraction=extraction, model=model, upload=checked, plan=plan)


def save_listing(
    db: Session,
    listing: ExtractedListing,
    *,
    supplier_id: int,
    image_url: str | None = None,
    source_url: str | None = None,
    embedder: Embedder | None = None,
) -> tuple[Product, int]:
    """Persist a planned listing; only published listings are embedded now."""
    if db.get(Supplier, supplier_id) is None:
        raise IngestError(f"Supplier {supplier_id} does not exist.", status_code=404)
    extraction, plan = listing.extraction, listing.plan
    price = (
        Decimal(str(round(extraction.suggested_price, 2)))
        if extraction.suggested_price is not None and extraction.suggested_price >= 0
        else None
    )
    product = Product(
        supplier_id=supplier_id,
        title=extraction.title.strip()[:500],
        category=plan.stored_category,
        description=extraction.description.strip() or None,
        specs=dict(plan.specs),
        price=price,
        moq=plan.moq,
        image_url=image_url,
        source_url=source_url,
        status=PUBLISHED if plan.status == "published" else DRAFT,
        review_reasons=list(plan.reasons),
        extraction_confidence=extraction.confidence,
        image_sha256=listing.upload.sha256,
    )
    db.add(product)
    db.flush()  # assign product.id before chunking
    db.refresh(product)
    chunks = index_product(db, product, embedder=embedder) if product.status == PUBLISHED else 0
    return product, chunks


def publish_draft(
    db: Session, product: Product, *, embedder: Embedder | None = None
) -> int:
    """Mark a reviewed draft published and index it. Returns the chunk count."""
    if map_category(product.category).category != product.category:
        raise IngestError(
            f"Category {product.category!r} is not in the catalog taxonomy; "
            f"choose one of: {', '.join(CATEGORIES)}.",
            status_code=422,
        )
    product.status = PUBLISHED
    product.review_reasons = []
    db.flush()
    db.refresh(product)
    return index_product(db, product, embedder=embedder)
