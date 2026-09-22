"""Turn a product row into retrievable text chunks.

Chunks are built per *section* (overview / description / specs) rather than by
blindly sliding a window over one big string. Each chunk repeats the product
title and supplier name so a retrieved chunk is self-describing when it is handed
to an LLM as context, and so lexical matches on the product name still land.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.config import get_settings


@dataclass(frozen=True, slots=True)
class Chunk:
    """A single retrievable unit of a product."""

    section: str
    content: str


def _format_specs(specs: dict[str, Any]) -> list[str]:
    """Render a specs mapping as readable ``Key: value`` lines."""
    lines: list[str] = []
    for key, value in specs.items():
        label = key.replace("_", " ").strip().title()
        if isinstance(value, (list, tuple)):
            rendered = ", ".join(str(item) for item in value)
        elif isinstance(value, dict):
            rendered = "; ".join(f"{k}: {v}" for k, v in value.items())
        elif isinstance(value, bool):
            rendered = "yes" if value else "no"
        else:
            rendered = str(value)
        if rendered.strip():
            lines.append(f"{label}: {rendered}")
    return lines


def _split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split on paragraph/sentence boundaries, falling back to a hard cut."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    pieces: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= max_chars:
            pieces.append(remaining.strip())
            break
        window = remaining[:max_chars]
        # Prefer a paragraph break, then a sentence end, then a space.
        cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
        if cut < max_chars // 2:
            cut = window.rfind(" ")
        if cut <= 0:
            cut = max_chars
        pieces.append(remaining[:cut].strip())
        remaining = remaining[max(0, cut - overlap) :].strip()
    return [piece for piece in pieces if piece]


def build_product_chunks(
    *,
    title: str,
    category: str,
    description: str | None,
    specs: dict[str, Any] | None,
    price: Decimal | float | None,
    moq: int | None,
    supplier_name: str,
    supplier_city: str | None = None,
) -> list[Chunk]:
    """Build the ordered chunk list for one product."""
    settings = get_settings()
    max_chars = settings.chunk_max_chars
    overlap = settings.chunk_overlap_chars
    specs = specs or {}

    header = f"{title} ({category}) by {supplier_name}"
    if supplier_city:
        header += f", {supplier_city}"

    chunks: list[Chunk] = []

    # 1. Overview: the commercially decisive facts, always one chunk.
    overview_parts = [f"Product: {title}", f"Category: {category}", f"Supplier: {supplier_name}"]
    if supplier_city:
        overview_parts.append(f"Location: {supplier_city}")
    if price is not None:
        overview_parts.append(f"Price: INR {price}")
    if moq is not None:
        overview_parts.append(f"Minimum order quantity: {moq}")
    top_specs = _format_specs(specs)[:6]
    if top_specs:
        overview_parts.append("Key specifications - " + "; ".join(top_specs))
    chunks.append(Chunk(section="overview", content=". ".join(overview_parts)))

    # 2. Description, windowed if long.
    if description and description.strip():
        for piece in _split_text(description, max_chars, overlap):
            chunks.append(Chunk(section="description", content=f"{header}. {piece}"))

    # 3. Specs, packed into chunks so a wide spec sheet stays retrievable.
    spec_lines = _format_specs(specs)
    if spec_lines:
        buffer: list[str] = []
        length = len(header) + 2
        for line in spec_lines:
            if buffer and length + len(line) + 2 > max_chars:
                chunks.append(
                    Chunk(
                        section="specs",
                        content=f"{header}. Specifications: " + "; ".join(buffer),
                    )
                )
                buffer, length = [], len(header) + 2
            buffer.append(line)
            length += len(line) + 2
        if buffer:
            chunks.append(
                Chunk(section="specs", content=f"{header}. Specifications: " + "; ".join(buffer))
            )

    return chunks
