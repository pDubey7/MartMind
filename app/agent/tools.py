"""The agent's catalog tools.

Each tool returns the same escaped ``<source id="...">`` blocks that ``/ask`` gives
its model (via :func:`app.services.rag.load_sources` / ``retrieve_sources``), and
records them in the graph state. The validator later checks the answer against
exactly the text the model was shown.

Tools are bound to the model as schemas only; the graph's ``tools`` node executes
them with the per-request :class:`AgentContext` (database session, embedder and
the request's hard filters), which never enters checkpointed state.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Final

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import Product, Supplier
from app.schemas import Citation
from app.services.embeddings import Embedder
from app.services.rag import load_sources, retrieve_sources
from app.services.retrieval import SearchFilters

#: Products a supplier lookup returns as sources.
SUPPLIER_PRODUCT_LIMIT: Final = 8


@dataclass(slots=True)
class AgentContext:
    """Per-request dependencies for tool execution (not checkpointed)."""

    db: Session
    embedder: Embedder
    settings: Settings
    #: Filters from the API request; tools enforce them whatever the model asks.
    hard_filters: SearchFilters = field(default_factory=SearchFilters)


@dataclass(slots=True)
class ToolResult:
    """Tool output for the model plus the sources it introduced."""

    text: str
    sources: dict[int, str] = field(default_factory=dict)
    citations: dict[int, Citation] = field(default_factory=dict)
    summary: str = ""


# --- Argument schemas (what the model sees) ----------------------------------------


class SearchCatalogArgs(BaseModel):
    query: str = Field(
        description="What the buyer needs, in plain words (product type, use, key specs)."
    )
    category: str | None = Field(
        default=None,
        description=(
            "Exact category if the buyer named one: Industrial Pumps, Safety Gear, "
            "Packaging, Textiles, LED Lighting, Machine Parts, Electrical."
        ),
    )
    min_price: float | None = Field(default=None, ge=0, description="Minimum unit price, INR.")
    max_price: float | None = Field(default=None, ge=0, description="Maximum unit price, INR.")
    city: str | None = Field(default=None, description="Supplier city, if the buyer asked.")
    verified_only: bool = Field(default=False, description="Only verified suppliers.")
    top_k: int = Field(default=5, ge=1, le=8, description="How many products to return.")


class GetProductArgs(BaseModel):
    product_id: int = Field(description="Catalog product id, e.g. from a search result.")


class GetSupplierArgs(BaseModel):
    supplier_id: int = Field(description="Supplier id, as shown in a product source.")


class CompareProductsArgs(BaseModel):
    product_ids: list[int] = Field(
        min_length=2, max_length=5, description="Two to five product ids to compare."
    )


# --- Implementations ---------------------------------------------------------------


def _decimal(value: float | None) -> Decimal | None:
    return Decimal(str(value)) if value is not None else None


def _tighter_min(a: Decimal | None, b: Decimal | None) -> Decimal | None:
    values = [value for value in (a, b) if value is not None]
    return max(values) if values else None


def _tighter_max(a: Decimal | None, b: Decimal | None) -> Decimal | None:
    values = [value for value in (a, b) if value is not None]
    return min(values) if values else None


def _merge_filters(args: SearchCatalogArgs, hard: SearchFilters) -> SearchFilters:
    """Model-chosen filters, tightened by the request's hard filters."""
    return SearchFilters(
        category=hard.category or args.category,
        verified_only=hard.verified_only or args.verified_only,
        min_price=_tighter_min(hard.min_price, _decimal(args.min_price)),
        max_price=_tighter_max(hard.max_price, _decimal(args.max_price)),
        city=hard.city or args.city,
        supplier_id=hard.supplier_id,
    )


def search_catalog(ctx: AgentContext, args: SearchCatalogArgs) -> ToolResult:
    filters = _merge_filters(args, ctx.hard_filters)
    found = retrieve_sources(
        ctx.db, args.query, embedder=ctx.embedder, filters=filters, top_k=args.top_k,
        settings=ctx.settings,
    )
    applied = {k: v for k, v in vars_of(filters).items() if v not in (None, False)}
    header = f"search_catalog({html.escape(args.query, quote=False)!r}, filters={applied})"
    if not found.sources:
        return ToolResult(
            text=(
                f"{header}: no catalog products matched above the relevance threshold. "
                "Try other wording or fewer filters, or answer NOT_FOUND."
            ),
            summary="0 products",
        )
    return ToolResult(
        text=f"{header}: {len(found.sources)} products\n" + "\n".join(found.sources.values()),
        sources=dict(found.sources),
        citations=dict(found.citations),
        summary=f"{len(found.sources)} products",
    )


def vars_of(filters: SearchFilters) -> dict[str, Any]:
    return {name: getattr(filters, name) for name in SearchFilters.__slots__}


def _allowed(citation: Citation, hard: SearchFilters) -> bool:
    """Whether a product passes the request's hard filters (for id-based lookups)."""
    if hard.verified_only and not citation.supplier_verified:
        return False
    if hard.category and citation.category.lower() != hard.category.lower():
        return False
    if hard.city and (citation.supplier_city or "").lower() != hard.city.lower():
        return False
    if hard.supplier_id is not None and citation.supplier_id != hard.supplier_id:
        return False
    price = citation.price
    if hard.min_price is not None and (price is None or price < hard.min_price):
        return False
    return not (hard.max_price is not None and (price is None or price > hard.max_price))


def _lookup(ctx: AgentContext, product_ids: list[int]) -> ToolResult:
    loaded = {
        product_id: pair
        for product_id, pair in load_sources(ctx.db, product_ids, settings=ctx.settings).items()
        if _allowed(pair[0], ctx.hard_filters)
    }
    return ToolResult(
        text="\n".join(source for _, source in loaded.values()),
        sources={product_id: source for product_id, (_, source) in loaded.items()},
        citations={product_id: citation for product_id, (citation, _) in loaded.items()},
        summary=f"{len(loaded)} products",
    )


def get_product(ctx: AgentContext, args: GetProductArgs) -> ToolResult:
    result = _lookup(ctx, [args.product_id])
    if not result.sources:
        return ToolResult(text=f"No product with id {args.product_id}.", summary="not found")
    return result


def get_supplier(ctx: AgentContext, args: GetSupplierArgs) -> ToolResult:
    supplier = ctx.db.get(Supplier, args.supplier_id)
    if supplier is None:
        return ToolResult(text=f"No supplier with id {args.supplier_id}.", summary="not found")
    product_ids = list(
        ctx.db.scalars(
            select(Product.id)
            .where(Product.supplier_id == supplier.id)
            .order_by(Product.id)
            .limit(SUPPLIER_PRODUCT_LIMIT)
        )
    )
    products = _lookup(ctx, product_ids)
    rating = f"{float(supplier.rating):.1f}/5" if supplier.rating is not None else "not listed"
    header = html.escape(
        f"Supplier {supplier.id}: {supplier.name}; city: {supplier.city or 'not listed'}; "
        f"verified: {'yes' if supplier.verified else 'no'}; rating: {rating}; "
        f"products shown: {len(products.sources)}",
        quote=False,
    )
    products.text = f"<supplier id=\"{supplier.id}\">{header}</supplier>\n{products.text}"
    products.summary = f"{supplier.name}, {len(products.sources)} products"
    return products


def _compare_row(label: str, citation: Citation) -> str:
    if label == "Price (INR/unit)":
        return f"{citation.price:,.2f}" if citation.price is not None else "not listed"
    if label == "MOQ":
        return str(citation.moq) if citation.moq is not None else "not listed"
    if label == "Supplier":
        return citation.supplier_name
    if label == "City":
        return citation.supplier_city or "not listed"
    if label == "Verified":
        return "yes" if citation.supplier_verified else "no"
    rating = citation.supplier_rating
    return f"{rating:.1f}/5" if rating is not None else "not listed"


_COMPARE_FIELDS: Final = ("Price (INR/unit)", "MOQ", "Supplier", "City", "Verified", "Rating")


def compare_products(ctx: AgentContext, args: CompareProductsArgs) -> ToolResult:
    result = _lookup(ctx, args.product_ids)
    missing = [pid for pid in args.product_ids if pid not in result.citations]
    if len(result.citations) < 2:
        return ToolResult(
            text=f"Need at least two existing products to compare; not found: {missing}.",
            summary="not enough products",
        )
    ids = list(result.citations)
    rows = [f"| Field | {' | '.join(f'[{pid}]' for pid in ids)} |",
            f"|---|{'---|' * len(ids)}"]
    for label in _COMPARE_FIELDS:
        cells = " | ".join(_compare_row(label, result.citations[pid]) for pid in ids)
        rows.append(f"| {label} | {html.escape(cells, quote=False)} |")
    table = "\n".join(rows)
    note = f"\nNot found: {missing}." if missing else ""
    result.text = f"{result.text}\nComparison of {ids} (from the sources above):\n{table}{note}"
    result.summary = f"compared {len(ids)} products"
    return result


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    run: Callable[[AgentContext, Any], ToolResult]
    #: Short progress label for the UI ("Searching catalog...").
    label: str


TOOL_SPECS: Final[dict[str, ToolSpec]] = {
    spec.name: spec
    for spec in (
        ToolSpec(
            "search_catalog",
            "Hybrid (semantic + keyword) search of the product catalog. Returns the most "
            "relevant products as <source> blocks with price, MOQ, specs and supplier. "
            "Use filters when the buyer states a category, price range, city or verified "
            "suppliers.",
            SearchCatalogArgs, search_catalog, "Searching catalog…",
        ),
        ToolSpec(
            "get_product",
            "Full details of one product by id.",
            GetProductArgs, get_product, "Fetching product details…",
        ),
        ToolSpec(
            "get_supplier",
            "A supplier's profile (city, verified, rating) and its products, by supplier id.",
            GetSupplierArgs, get_supplier, "Looking up supplier…",
        ),
        ToolSpec(
            "compare_products",
            "Side-by-side comparison table (price, MOQ, supplier, city, verified, rating) "
            "of 2-5 products by id, plus their full sources.",
            CompareProductsArgs, compare_products, "Comparing products…",
        ),
    )
}


def bindable_tools() -> list[StructuredTool]:
    """Schemas to bind to the chat model; execution happens in the graph."""

    def _not_called(**_: Any) -> str:
        raise RuntimeError("Agent tools are executed by the graph's tools node.")

    return [
        StructuredTool.from_function(
            func=_not_called, name=spec.name, description=spec.description,
            args_schema=spec.args_schema,
        )
        for spec in TOOL_SPECS.values()
    ]


def run_tool(ctx: AgentContext, name: str, raw_args: dict[str, Any]) -> ToolResult:
    """Validate the model's arguments and execute a tool; errors become tool text."""
    spec = TOOL_SPECS.get(name)
    if spec is None:
        return ToolResult(text=f"Unknown tool {name!r}.", summary="unknown tool")
    try:
        args = spec.args_schema.model_validate(raw_args)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
        )
        return ToolResult(text=f"Invalid arguments for {name}: {problems}", summary="bad args")
    return spec.run(ctx, args)
