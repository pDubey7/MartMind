"""The fixed catalog taxonomy and the mapping of free-text categories onto it.

Vision extraction is constrained to these categories twice: Gemini gets them as an
``enum`` in its response schema, and every extracted category (from any provider,
or from a reviewer's edit) passes through :func:`map_category`, a deterministic
safety net of exact match, synonyms and a close-spelling match. A category that
cannot be mapped is never invented: the listing is held as a draft for review.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal


class CatalogCategory(StrEnum):
    """Top-level B2B categories. ``OTHER`` is the model's honest escape hatch."""

    INDUSTRIAL_PUMPS = "Industrial Pumps"
    SAFETY_GEAR = "Safety Gear"
    PACKAGING = "Packaging"
    TEXTILES = "Textiles"
    LED_LIGHTING = "LED Lighting"
    MACHINE_PARTS = "Machine Parts"
    MATERIAL_HANDLING = "Material Handling"
    ELECTRICAL = "Electrical"
    TOOLS_HARDWARE = "Tools & Hardware"
    OTHER = "Other"


#: Categories a published product may have.
CATEGORIES: Final[tuple[str, ...]] = tuple(c.value for c in CatalogCategory if c.value != "Other")

#: Stored on products whose category could not be mapped (always a draft).
UNCATEGORIZED: Final = "Uncategorized"

#: Lower-case words/phrases that identify a category. Matched as whole words,
#: longest phrase first, so "led flood light" maps by "led" not "light" (same here).
_SYNONYMS: Final[dict[str, str]] = {
    phrase: category.value
    for category, phrases in {
        CatalogCategory.INDUSTRIAL_PUMPS: (
            "pump", "pumps", "pumping", "submersible", "centrifugal", "monoblock", "motor pump",
        ),
        CatalogCategory.SAFETY_GEAR: (
            "safety", "ppe", "personal protective equipment", "glove", "gloves", "helmet",
            "helmets", "goggles", "safety shoes", "harness", "respirator", "mask", "masks",
            "protective",
        ),
        CatalogCategory.PACKAGING: (
            "packaging", "packing", "carton", "cartons", "corrugated", "box", "boxes",
            "stretch film", "bopp", "tape", "pouch", "pouches", "bubble wrap", "strapping",
        ),
        CatalogCategory.TEXTILES: (
            "textile", "textiles", "fabric", "fabrics", "yarn", "cotton", "denim", "polyester",
            "garment", "apparel", "cloth",
        ),
        CatalogCategory.LED_LIGHTING: (
            "led", "lighting", "light", "lights", "lamp", "luminaire", "flood light",
            "street light", "high bay", "bulb", "tube light",
        ),
        CatalogCategory.MACHINE_PARTS: (
            "machine parts", "machinery parts", "spare parts", "bearing", "bearings", "gear",
            "gears", "gearbox", "shaft", "coupling", "bushing", "sprocket", "pulley",
            "industrial machinery", "machinery", "mechanical",
        ),
        CatalogCategory.MATERIAL_HANDLING: (
            "material handling", "conveyor", "pallet", "pallets", "pallet truck", "trolley",
            "hoist", "forklift", "stacker", "crate", "crates",
        ),
        CatalogCategory.ELECTRICAL: (
            "electrical", "electricals", "cable", "cables", "wire", "wires", "switchgear",
            "switch", "mcb", "panel", "transformer", "electrical equipment",
        ),
        CatalogCategory.TOOLS_HARDWARE: (
            "tool", "tools", "hand tools", "power tools", "hardware", "fastener", "fasteners",
            "drill", "spanner", "wrench", "bolts", "screws",
        ),
    }.items()
    for phrase in phrases
}

_FOLDED: Final[dict[str, str]] = {c.lower(): c for c in CATEGORIES}

#: How a category was found: ``exact``/``fuzzy`` (spelling of a category name) and
#: ``synonym`` come from the category text; ``title`` is a guess from the product
#: title when the category text was empty, "Other" or unrecognised.
MatchKind = Literal["exact", "fuzzy", "synonym", "title"]


@dataclass(frozen=True, slots=True)
class CategoryMatch:
    """Where a raw category landed in the taxonomy (``category`` None = unmapped)."""

    raw: str
    category: str | None
    match: MatchKind | None

    @property
    def confident(self) -> bool:
        """Mapped from the category itself, not guessed from the title."""
        return self.match in ("exact", "fuzzy", "synonym")


def _fold(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9& ]+", " ", text.lower())).strip()


def map_category(raw: str | None, *, title: str = "") -> CategoryMatch:
    """Map a model- or human-supplied category onto :data:`CATEGORIES`.

    Tries, in order: exact (case-insensitive), a close spelling of a category
    name, synonyms in the category text, then synonyms in the product title.
    Anything still unmatched (or ambiguous) returns ``category=None``.
    """
    raw = (raw or "").strip()
    folded = _fold(raw)
    if folded in _FOLDED:
        return CategoryMatch(raw, _FOLDED[folded], "exact")
    close = difflib.get_close_matches(folded, list(_FOLDED), n=1, cutoff=0.85)
    if close:
        return CategoryMatch(raw, _FOLDED[close[0]], "fuzzy")
    found = _synonym_in(folded)
    if found:
        return CategoryMatch(raw, found, "synonym")
    found = _synonym_in(_fold(title))
    if found:
        return CategoryMatch(raw, found, "title")
    return CategoryMatch(raw, None, None)


def _synonym_in(text: str) -> str | None:
    if not text:
        return None
    padded = f" {text} "
    hits = {
        category
        for phrase, category in _SYNONYMS.items()
        if f" {phrase} " in padded
    }
    return hits.pop() if len(hits) == 1 else None  # ambiguous text maps to nothing
