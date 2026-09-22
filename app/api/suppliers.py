"""CRUD for suppliers."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.exc import IntegrityError

from app.deps import DbSession, PageParams
from app.models import Supplier
from app.schemas import Page, SupplierCreate, SupplierRead, SupplierUpdate

router = APIRouter(prefix="/suppliers", tags=["suppliers"])


def _get_or_404(db: DbSession, supplier_id: int) -> Supplier:
    supplier = db.get(Supplier, supplier_id)
    if supplier is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Supplier {supplier_id} not found")
    return supplier


@router.get("", response_model=Page[SupplierRead], summary="List suppliers")
def list_suppliers(
    db: DbSession,
    page: PageParams,
    city: str | None = Query(None, description="Exact city match, case-insensitive."),
    verified: bool | None = Query(None, description="Filter by verified status."),
    q: str | None = Query(None, description="Case-insensitive substring match on name."),
) -> Page[SupplierRead]:
    """Paginated supplier list with optional filters."""
    filters: list[ColumnElement[bool]] = []
    if city:
        filters.append(Supplier.city.ilike(city))
    if verified is not None:
        filters.append(Supplier.verified.is_(verified))
    if q:
        filters.append(Supplier.name.ilike(f"%{q}%"))

    total = db.scalar(select(func.count()).select_from(Supplier).where(*filters)) or 0
    rows = db.scalars(
        select(Supplier).where(*filters).order_by(Supplier.id).limit(page.limit).offset(page.offset)
    ).all()
    return Page[SupplierRead](
        items=[SupplierRead.model_validate(row) for row in rows],
        total=total,
        limit=page.limit,
        offset=page.offset,
    )


@router.post(
    "",
    response_model=SupplierRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a supplier",
)
def create_supplier(payload: SupplierCreate, db: DbSession) -> Supplier:
    supplier = Supplier(**payload.model_dump())
    db.add(supplier)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"GST number {payload.gst_no!r} already exists"
        ) from exc
    db.refresh(supplier)
    return supplier


@router.get("/{supplier_id}", response_model=SupplierRead, summary="Get a supplier")
def get_supplier(supplier_id: int, db: DbSession) -> Supplier:
    return _get_or_404(db, supplier_id)


@router.patch("/{supplier_id}", response_model=SupplierRead, summary="Update a supplier")
def update_supplier(supplier_id: int, payload: SupplierUpdate, db: DbSession) -> Supplier:
    supplier = _get_or_404(db, supplier_id)
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(supplier, field, value)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "GST number already exists") from exc
    db.refresh(supplier)
    return supplier


@router.delete(
    "/{supplier_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a supplier"
)
def delete_supplier(supplier_id: int, db: DbSession) -> None:
    """Deletes the supplier and cascades to its products and their chunks."""
    supplier = _get_or_404(db, supplier_id)
    db.delete(supplier)
    db.commit()
