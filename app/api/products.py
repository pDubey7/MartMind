"""CRUD for products, with category filtering and pagination.

Writes that change retrievable text (title/description/specs/price/moq) trigger a
re-index so `product_chunk` never drifts from `product`.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import selectinload

from app.deps import CurrentEmbedder, DbSession, PageParams
from app.models import PUBLISHED, Product, Supplier
from app.schemas import Page, ProductCreate, ProductRead, ProductUpdate, ProductWithSupplier
from app.services.ingest import index_product

router = APIRouter(prefix="/products", tags=["products"])

#: Changing any of these changes the text we embed.
_INDEXED_FIELDS = frozenset({"title", "category", "description", "specs", "price", "moq"})


def _get_or_404(db: DbSession, product_id: int) -> Product:
    product = db.get(Product, product_id)
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Product {product_id} not found")
    return product


@router.get("", response_model=Page[ProductWithSupplier], summary="List products")
def list_products(
    db: DbSession,
    page: PageParams,
    category: str | None = Query(None, description="Exact category match, case-insensitive."),
    supplier_id: int | None = Query(None, description="Restrict to one supplier."),
    q: str | None = Query(None, description="Substring match on title."),
    min_price: Decimal | None = Query(None, ge=0),
    max_price: Decimal | None = Query(None, ge=0),
    verified_only: bool = Query(False, description="Only products from verified suppliers."),
    city: str | None = Query(None, description="Supplier city, case-insensitive."),
    product_status: Literal["published", "draft", "all"] = Query(
        "published", alias="status", description="Drafts are listed by /ingest/drafts too."
    ),
) -> Page[ProductWithSupplier]:
    """Paginated product list with category, supplier, price and text filters."""
    filters: list[ColumnElement[bool]] = []
    if product_status != "all":
        filters.append(Product.status == product_status)
    if category:
        filters.append(Product.category.ilike(category))
    if supplier_id is not None:
        filters.append(Product.supplier_id == supplier_id)
    if q:
        filters.append(Product.title.ilike(f"%{q}%"))
    if min_price is not None:
        filters.append(Product.price >= min_price)
    if max_price is not None:
        filters.append(Product.price <= max_price)

    if verified_only:
        filters.append(Supplier.verified.is_(True))
    if city:
        filters.append(Supplier.city.ilike(city))

    count_stmt = select(func.count()).select_from(Product)
    rows_stmt = select(Product).options(selectinload(Product.supplier))
    if verified_only or city:
        count_stmt = count_stmt.join(Supplier, Product.supplier_id == Supplier.id)
        rows_stmt = rows_stmt.join(Supplier, Product.supplier_id == Supplier.id)

    total = db.scalar(count_stmt.where(*filters)) or 0
    rows = db.scalars(
        rows_stmt.where(*filters).order_by(Product.id).limit(page.limit).offset(page.offset)
    ).all()
    return Page[ProductWithSupplier](
        items=[ProductWithSupplier.model_validate(row) for row in rows],
        total=total,
        limit=page.limit,
        offset=page.offset,
    )


@router.get("/categories", response_model=list[str], summary="List distinct categories")
def list_categories(db: DbSession) -> list[str]:
    """Distinct categories present in the catalog, for filter UIs."""
    return list(
        db.scalars(
            select(Product.category)
            .where(Product.status == PUBLISHED)
            .distinct()
            .order_by(Product.category)
        ).all()
    )


@router.post(
    "", response_model=ProductRead, status_code=status.HTTP_201_CREATED, summary="Create a product"
)
def create_product(payload: ProductCreate, db: DbSession, embedder: CurrentEmbedder) -> Product:
    """Create a product and immediately index it for retrieval."""
    if db.get(Supplier, payload.supplier_id) is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"Supplier {payload.supplier_id} does not exist"
        )
    product = Product(**payload.model_dump())
    db.add(product)
    db.flush()
    index_product(db, product, embedder=embedder)
    db.commit()
    db.refresh(product)
    return product


@router.get("/{product_id}", response_model=ProductWithSupplier, summary="Get a product")
def get_product(product_id: int, db: DbSession) -> Product:
    return _get_or_404(db, product_id)


@router.patch("/{product_id}", response_model=ProductRead, summary="Update a product")
def update_product(
    product_id: int, payload: ProductUpdate, db: DbSession, embedder: CurrentEmbedder
) -> Product:
    """Partial update; re-indexes when retrievable text changes."""
    product = _get_or_404(db, product_id)
    changes = payload.model_dump(exclude_unset=True)
    if "supplier_id" in changes and db.get(Supplier, changes["supplier_id"]) is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"Supplier {changes['supplier_id']} does not exist"
        )
    for field, value in changes.items():
        setattr(product, field, value)
    db.flush()
    # Supplier name/city appear in chunk text, so a supplier move also re-indexes.
    # Drafts are not indexed until approved (POST /ingest/drafts/{id}/approve).
    reindex = _INDEXED_FIELDS & changes.keys() or "supplier_id" in changes
    if reindex and product.status == PUBLISHED:
        db.refresh(product)
        index_product(db, product, embedder=embedder)
    db.commit()
    db.refresh(product)
    return product


@router.delete("/{product_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a product")
def delete_product(product_id: int, db: DbSession) -> None:
    """Deletes the product and cascades to its chunks."""
    product = _get_or_404(db, product_id)
    db.delete(product)
    db.commit()


@router.post("/{product_id}/reindex", summary="Rebuild a product's chunk index")
def reindex_product(
    product_id: int, db: DbSession, embedder: CurrentEmbedder
) -> dict[str, int]:
    """Force a re-chunk and re-embed of one product."""
    product = _get_or_404(db, product_id)
    if product.status != PUBLISHED:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Product {product_id} is a draft; approve it via /ingest/drafts/{product_id}/approve",
        )
    count = index_product(db, product, embedder=embedder)
    db.commit()
    return {"product_id": product_id, "chunks_indexed": count}
