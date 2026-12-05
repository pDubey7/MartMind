"""Claim-level support checking for agent answers -- no LLM calls.

``rag.validate_citations`` guarantees every cited id was *retrieved*. This module
checks the stronger property the agent's ``validate`` node needs: each sentence
is *supported* by the products it cites.

An answer is split into claims (lines, then sentences). For each claim:

* **Numbers must be in the cited sources.** Every factual number in the claim --
  price, MOQ, rating, wattage, pH range, model size -- must appear in the text of
  the products it cites (after normalising ``INR 68,000.00`` and ``68000`` to the
  same value). Numbers the buyer wrote in the question are allowed too. This
  catches the most damaging hallucinations: a wrong price, MOQ or spec, or a fact
  from product A cited to product B.
* **The claim must be about the cited product.** At least one content word of
  the claim (generic words like "price" or "supplier" excluded) must occur in the
  cited sources, so a sentence about gloves cannot cite a pump.
* **Factual numbers need a citation.** An uncited sentence may frame the answer
  ("Here are two options:") but may not state a priced or measured fact.

**Nested bullets inherit their parent's citation.** A list item with no citation
of its own, indented under a cited list item, is checked against the parent's
products -- so ``* Pump X [3]`` followed by ``  * Price: INR 68,000.00`` passes,
while a wrong number in the sub-bullet still fails against product 3. Siblings at
the same level and top-level lines never inherit, and an uncited parent passes
nothing down.

Small bare integers (<= 10, no unit) are treated as counting words ("two
options", list markers) rather than facts. The checks are deliberately
conservative: a false failure costs a retry, so they target concrete,
verifiable details rather than paraphrase.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Final

from app.services.rag import CITATION_RE

_NUMBER_RE: Final = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d+)?")
_UNIT_RE: Final = re.compile(
    r"\s?(?:hp|kw|w|v|a|kg|g|mm|cm|m|l|lpm|lm|k|gsm|oz|ply|bar|°c|c|%|inch|in|ft|"
    r"pairs?|units?|pcs|pieces|teeth|months?|years?)\b",
    re.IGNORECASE,
)
_CURRENCY_RE: Final = re.compile(r"(?:₹|\binr\b|\brs\.?)\s*$", re.IGNORECASE)
_LIST_MARKER_RE: Final = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
_SENTENCE_SPLIT_RE: Final = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"'(])")
_WORD_RE: Final = re.compile(r"[a-z][a-z0-9]+|\d+[a-z]+[a-z0-9]*")

#: Words that say nothing about *which* product a claim is about.
_GENERIC: Final = frozenset(
    """
    a an the and or but for with from into onto over under than then that this these
    those it its it's is are was were be been being has have had do does did not no
    yes can could should would will may might must also both each either neither all
    any some more most less least very only just per via about as at by in of on to
    up out off if so such which who whom whose what when where why how there here
    their they them you your we our us i me my he she his her product products item
    items option options supplier suppliers seller sellers price priced prices cost
    costs inr rs rupees unit units moq minimum order quantity listed listing available
    offers offer offered sells sell sold provides provide provided supplies supply
    from catalog catalogue source sources rating rated verified unverified best
    better good great suitable ideal recommend recommended choice compare compared
    comparison cheaper cheapest higher lower option alternative based located city
    """.split()
)


@dataclass(frozen=True, slots=True)
class Claim:
    text: str
    cited: list[int]
    #: True when ``cited`` comes from a parent bullet, not the claim itself.
    inherited: bool = False


@dataclass(frozen=True, slots=True)
class SupportFailure:
    """One claim that its citations do not support."""

    claim: str
    cited: list[int]
    reason: str


@dataclass(slots=True)
class SupportReport:
    claims: list[Claim] = field(default_factory=list)
    failures: list[SupportFailure] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def unsupported_claims(self) -> set[str]:
        return {failure.claim for failure in self.failures}


def _ids_in(text: str) -> list[int]:
    return list(
        dict.fromkeys(
            int(raw) for match in CITATION_RE.finditer(text) for raw in match.group(1).split(",")
        )
    )


def _indent(line: str) -> int:
    expanded = line.expandtabs(4)
    return len(expanded) - len(expanded.lstrip())


def split_claims(answer: str) -> list[Claim]:
    """Lines, then sentences; each claim keeps the ids cited inside it.

    An uncited list item nested under a cited one inherits the nearest cited
    ancestor's ids (see the module docstring).
    """
    claims: list[Claim] = []
    #: Open list items above the current line: (indent, ids they pass down).
    parents: list[tuple[int, list[int]]] = []
    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        is_item = bool(_LIST_MARKER_RE.match(line))
        if not is_item:
            parents.clear()  # a paragraph ends any list above it
        indent = _indent(raw_line)
        while parents and parents[-1][0] >= indent:
            parents.pop()
        own = _ids_in(line)
        inherit = is_item and not own and bool(parents) and bool(parents[-1][1])
        passed_down = own or (parents[-1][1] if inherit else [])
        if is_item:
            parents.append((indent, passed_down))
        for sentence in _SENTENCE_SPLIT_RE.split(line):
            sentence = sentence.strip()
            if not sentence:
                continue
            if inherit:
                claims.append(Claim(text=sentence, cited=passed_down, inherited=True))
            else:
                claims.append(Claim(text=sentence, cited=_ids_in(sentence)))
    return claims


def _normalise(integer: str, fraction: str | None) -> str:
    try:
        value = Decimal(integer.replace(",", "") + (fraction or ""))
    except InvalidOperation:
        return integer
    text = format(value.normalize(), "f")
    return text


def numbers_in(text: str) -> set[str]:
    """Every number in ``text``, normalised (``68,000.00`` -> ``68000``)."""
    return {_normalise(m.group(1), m.group(2)) for m in _NUMBER_RE.finditer(text)}


def factual_numbers(text: str) -> set[str]:
    """Numbers in a claim that state a fact (not counts or list markers)."""
    text = _LIST_MARKER_RE.sub("", CITATION_RE.sub(" ", text))
    found: set[str] = set()
    for match in _NUMBER_RE.finditer(text):
        value = _normalise(match.group(1), match.group(2))
        has_unit = bool(_UNIT_RE.match(text, match.end()))
        has_currency = bool(_CURRENCY_RE.search(text[: match.start()]))
        is_small_count = (
            match.group(2) is None and "," not in match.group(1) and int(match.group(1)) <= 10
        )
        if is_small_count and not (has_unit or has_currency):
            continue
        found.add(value)
    return found


def _stem(word: str) -> str:
    for suffix in ("ing", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> set[str]:
    return {
        _stem(word)
        for word in _WORD_RE.findall(text.lower())
        if word not in _GENERIC and len(word) > 2
    }


def check_support(
    answer: str,
    sources: Mapping[int, str],
    *,
    question: str = "",
) -> SupportReport:
    """Check every claim in ``answer`` against the sources it cites.

    ``sources`` maps product id to the exact source text the model was shown.
    Citations of ids missing from ``sources`` are reported as unsupported.
    """
    allowed_numbers = numbers_in(question)
    report = SupportReport(claims=split_claims(answer))
    for claim in report.claims:
        numbers = factual_numbers(claim.text) - allowed_numbers
        if not claim.cited:
            if numbers:
                report.failures.append(
                    SupportFailure(
                        claim.text, [], f"states {', '.join(sorted(numbers))} without a citation"
                    )
                )
            continue

        unknown = [product_id for product_id in claim.cited if product_id not in sources]
        if unknown:
            report.failures.append(
                SupportFailure(
                    claim.text, claim.cited,
                    f"cites {', '.join(map(str, unknown))}, which was not retrieved",
                )
            )
            continue

        cited_text = "\n".join(sources[product_id] for product_id in claim.cited)
        via = " (cited by the parent bullet)" if claim.inherited else ""
        missing = sorted(numbers - numbers_in(cited_text))
        if missing:
            report.failures.append(
                SupportFailure(
                    claim.text, claim.cited,
                    f"{', '.join(missing)} not stated in source(s) "
                    f"{', '.join(map(str, claim.cited))}{via}",
                )
            )
            continue

        words = content_words(CITATION_RE.sub(" ", claim.text))
        if words and not words & content_words(cited_text):
            report.failures.append(
                SupportFailure(
                    claim.text, claim.cited,
                    f"shares no terms with source(s) {', '.join(map(str, claim.cited))}{via}",
                )
            )
    return report


def drop_unsupported(answer: str, report: SupportReport) -> str:
    """The answer with every unsupported claim removed (used after retries run out)."""
    bad = report.unsupported_claims
    kept_lines: list[str] = []
    for line in answer.splitlines():
        if not line.strip():
            kept_lines.append(line)
            continue
        parts = [part for part in _SENTENCE_SPLIT_RE.split(line.strip()) if part.strip()]
        kept = [part for part in parts if part.strip() not in bad]
        if kept:
            marker = _LIST_MARKER_RE.match(line)
            text = " ".join(kept)
            if marker and not _LIST_MARKER_RE.match(text):
                text = marker.group(0) + text
            kept_lines.append(text)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()


def cited_ids(answer: str) -> list[int]:
    """Ids cited anywhere in ``answer``, in order of first citation."""
    return _ids_in(answer)


def describe(failures: Iterable[SupportFailure]) -> str:
    """Failures as bullet lines for the agent's correction prompt."""
    return "\n".join(f'- "{failure.claim}": {failure.reason}' for failure in failures)
