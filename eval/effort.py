"""Input-effort proxies for listing a product: typing it by hand vs correcting a draft.

Pure functions, no I/O. ``score_listing`` compares the draft the image pipeline
produced with a gold sheet written from the text printed on the image, field by
field, and counts:

* **manual characters**: what a person types to enter the gold listing by hand
  (title, price and MOQ as digits, and every spec as key + value). Category is a
  dropdown, so it costs one *selection* and no characters;
* **correction characters**: Levenshtein edits needed to turn each draft value into
  an acceptable value (0 when the draft is already acceptable);
* **corrections**: fields a reviewer must touch before approving (wrong, missing,
  invented, or an unsupported extra spec row to delete).

Comparison is case- and whitespace-insensitive: a reviewer doesn't retype
"Single phase" as "single phase". A draft value is *acceptable* when it contains the
gold value and every extra word is also printed on the image ("Nitrile palm coating"
for a printed "nitrile palm coating"): it adds no fact the image doesn't show. A
``strict`` count, which demands the gold wording exactly, is reported as an upper bound.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

_TOKEN = re.compile(r"[a-z0-9]+")


def normalise(value: Any) -> str:
    """Lowercase, collapse whitespace; integral numbers lose their ``.0``."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return " ".join(str(value).lower().split())


def tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def levenshtein(a: str, b: str) -> int:
    """Insertions, deletions and substitutions to turn ``a`` into ``b``."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def acceptable(draft: str, gold: str, printed: set[str]) -> bool:
    """Draft equals gold, or contains it and adds only words printed on the image."""
    if not draft:
        return False
    return draft == gold or (gold in draft and tokens(draft) <= printed)


@dataclass(slots=True)
class FieldResult:
    field: str
    gold: Any
    draft: Any
    #: correct | acceptable | incorrect | missing | not_printed (blank, as it should be)
    #: | invented | extra_ok | extra_unsupported
    status: str
    manual_chars: int
    correction_chars: int
    strict_chars: int
    selections: int = 0

    @property
    def needs_correction(self) -> bool:
        return self.status in {"incorrect", "missing", "invented", "extra_unsupported"}


@dataclass(slots=True)
class ListingEffort:
    file: str
    fields: list[FieldResult] = field(default_factory=list)

    def totals(self) -> dict[str, int]:
        required = [f for f in self.fields
                    if f.status not in {"not_printed", "invented", "extra_ok",
                                        "extra_unsupported"}]
        return {
            "required_fields": len(required),
            "auto_correct": sum(f.status in {"correct", "acceptable"} for f in required),
            "auto_incorrect": sum(f.status == "incorrect" for f in required),
            "auto_missing": sum(f.status == "missing" for f in required),
            "invented_or_unsupported": sum(
                f.status in {"invented", "extra_unsupported"} for f in self.fields
            ),
            "manual_chars": sum(f.manual_chars for f in self.fields),
            "manual_selections": sum(f.selections for f in required),
            "correction_chars": sum(f.correction_chars for f in self.fields),
            "strict_correction_chars": sum(f.strict_chars for f in self.fields),
            "corrections": sum(f.needs_correction for f in self.fields),
        }

    def as_dict(self) -> dict[str, Any]:
        return {"file": self.file, "fields": [asdict(f) for f in self.fields],
                "totals": self.totals()}


def _text_field(name: str, gold: Any, draft: Any, printed: set[str]) -> FieldResult:
    g, d = normalise(gold), normalise(draft)
    typed = len(g)
    if gold is None:
        if draft is None:
            # Nothing printed and nothing invented: not a field to fill.
            return FieldResult(name, gold, draft, "not_printed", 0, 0, 0)
        return FieldResult(name, gold, draft, "invented", 0, len(d), len(d))
    if not d:
        return FieldResult(name, gold, draft, "missing", typed, typed, typed)
    strict = levenshtein(d, g)
    if d == g:
        return FieldResult(name, gold, draft, "correct", typed, 0, 0)
    if acceptable(d, g, printed):
        return FieldResult(name, gold, draft, "acceptable", typed, 0, strict)
    return FieldResult(name, gold, draft, "incorrect", typed, min(strict, typed), strict)


def score_listing(gold: dict[str, Any], draft: dict[str, Any]) -> ListingEffort:
    """Compare one draft (title, category, price, moq, specs) with its gold sheet."""
    printed = tokens(gold["printed_text"])
    result = ListingEffort(gold["file"])
    result.fields.append(_text_field("title", gold["title"], draft.get("title"), printed))

    category = draft.get("category")
    if category is None:
        status = "missing"
    elif category in gold["accepted_categories"]:
        status = "correct"
    else:
        status = "incorrect"
    # A dropdown: one selection by hand; a wrong or empty draft needs one re-selection.
    result.fields.append(FieldResult("category", gold["category"], category, status,
                                     0, 0, 0, selections=1))

    for name in ("price", "moq"):
        result.fields.append(_text_field(name, gold[name], draft.get(name), printed))

    raw_specs = {str(k): v for k, v in (draft.get("specs") or {}).items()}
    draft_specs = {k: normalise(v) for k, v in raw_specs.items()}
    used: set[str] = set()
    for key, value in gold["specs"].items():
        g = normalise(value)
        typed = len(normalise(key)) + len(g)
        covering = [k for k, d in draft_specs.items() if acceptable(d, g, printed)]
        strict = min((levenshtein(d, g) for d in draft_specs.values()), default=typed)
        name = f"spec: {key}"
        if covering:
            used.update(covering)
            exact = any(draft_specs[k] == g for k in covering)
            result.fields.append(FieldResult(
                name, value, raw_specs[covering[0]], "correct" if exact else "acceptable",
                typed, 0, 0 if exact else min(strict, typed)))
            continue
        unused = {k: d for k, d in draft_specs.items() if k not in used}
        best = min(unused, key=lambda k: levenshtein(unused[k], g), default=None)
        if best is not None and levenshtein(unused[best], g) < len(g):
            # Cheaper to edit the draft's value than to type the row from scratch.
            used.add(best)
            cost = levenshtein(unused[best], g)
            result.fields.append(FieldResult(name, value, raw_specs[best], "incorrect",
                                             typed, cost, cost))
        else:
            result.fields.append(FieldResult(name, value, None, "missing",
                                             typed, typed, typed))

    for key, d in draft_specs.items():
        if key in used:
            continue
        # A true but unlabelled fact can stay; a fact not on the image must be deleted.
        supported = tokens(d) <= printed
        result.fields.append(FieldResult(
            f"extra spec: {key}", None, raw_specs[key],
            "extra_ok" if supported else "extra_unsupported",
            0, 0, 0))
    return result
