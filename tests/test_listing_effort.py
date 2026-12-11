"""The listing-effort proxies in eval/effort.py and the gold sheet they score against."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval.effort import acceptable, levenshtein, normalise, score_listing, tokens

GOLD: dict[str, Any] = {
    "file": "pump.png",
    "printed_text": "Steel Pump 2 HP | SS-304 body | 120 LPM | Rs 14,500 | MOQ: 5 units",
    "title": "Steel Pump 2 HP",
    "category": "Industrial Pumps",
    "accepted_categories": ["Industrial Pumps"],
    "price": 14500,
    "moq": 5,
    "specs": {"Material": "SS-304", "Flow rate": "120 LPM"},
}


def _draft(**overrides: Any) -> dict[str, Any]:
    draft: dict[str, Any] = {
        "title": "Steel Pump 2 HP",
        "category": "Industrial Pumps",
        "price": 14500.0,
        "moq": 5,
        "specs": {"material": "SS-304", "flow_rate": "120 LPM"},
    }
    draft.update(overrides)
    return draft


def _by_field(draft: dict[str, Any]) -> dict[str, Any]:
    return {f.field: f for f in score_listing(GOLD, draft).fields}


@pytest.mark.parametrize(
    ("a", "b", "distance"),
    [("", "", 0), ("abc", "", 3), ("kitten", "sitting", 3), ("120 lpm", "120 lpm", 0)],
)
def test_levenshtein(a: str, b: str, distance: int) -> None:
    assert levenshtein(a, b) == distance == levenshtein(b, a)


def test_normalise_ignores_case_space_and_float_zero() -> None:
    assert normalise("  Single   Phase ") == "single phase"
    assert normalise(14500.0) == "14500" and normalise(None) == ""


def test_acceptable_allows_only_printed_extra_words() -> None:
    printed = tokens("HPPE shell, nitrile palm coating")
    assert acceptable("nitrile palm coating", "nitrile palm", printed)
    assert not acceptable("nitrile palm coating, food safe", "nitrile palm", printed)
    assert not acceptable("", "nitrile palm", printed)


def test_perfect_draft_needs_no_corrections() -> None:
    totals = score_listing(GOLD, _draft()).totals()
    assert totals["required_fields"] == 6 and totals["auto_correct"] == 6
    assert totals["corrections"] == totals["correction_chars"] == 0
    # title 15 + price 5 + moq 1 + "material" 8 + "ss-304" 6 + "flow rate" 9 + "120 lpm" 7
    assert totals["manual_chars"] == 51 and totals["manual_selections"] == 1


def test_wrong_and_missing_fields_cost_edits() -> None:
    fields = _by_field(_draft(price=15400.0, moq=None, category="Safety Gear",
                              specs={"material": "SS-316"}))
    assert fields["price"].status == "incorrect" and fields["price"].correction_chars == 2
    assert fields["moq"].status == "missing" and fields["moq"].correction_chars == 1
    assert fields["category"].status == "incorrect" and fields["category"].selections == 1
    assert fields["spec: Material"].status == "incorrect"
    assert fields["spec: Material"].correction_chars == 2  # "316" -> "304": two substitutions
    assert fields["spec: Flow rate"].status == "missing"
    assert fields["spec: Flow rate"].correction_chars == len("flow rate") + len("120 lpm")


def test_invented_price_and_unsupported_spec_count_as_corrections() -> None:
    gold = {**GOLD, "price": None}
    result = score_listing(gold, _draft(specs={"material": "SS-304", "flow_rate": "120 LPM",
                                               "warranty": "2 years"}))
    fields = {f.field: f for f in result.fields}
    assert fields["price"].status == "invented"
    assert fields["extra spec: warranty"].status == "extra_unsupported"
    totals = result.totals()
    assert totals["invented_or_unsupported"] == 2 and totals["corrections"] == 2
    assert totals["required_fields"] == 5  # an unprinted price is not a required field


def test_true_extra_spec_needs_no_correction() -> None:
    fields = _by_field(_draft(specs={"material": "SS-304", "flow_rate": "120 LPM",
                                     "build": "steel"}))
    assert fields["extra spec: build"].status == "extra_ok"
    assert not fields["extra spec: build"].needs_correction


def test_gold_sheet_matches_labelled_listing_images() -> None:
    root = Path(__file__).resolve().parents[1]
    gold = json.loads((root / "eval" / "listing_gold.json").read_text())["listings"]
    labels = json.loads((root / "eval" / "vision_labels.json").read_text())["images"]
    listing_files = {i["file"] for i in labels if i["categories"]}
    assert {g["file"] for g in gold} == listing_files
    for sheet in gold:
        assert (root / "samples" / sheet["file"]).exists()
        printed = tokens(sheet["printed_text"])
        # Every gold value is printed on the card.
        for value in [sheet["title"], *sheet["specs"].values()]:
            assert tokens(value) <= printed, value
