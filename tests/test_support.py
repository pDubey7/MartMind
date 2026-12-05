"""Claim-level support checking used by the agent's validate node."""

from __future__ import annotations

from app.agent.support import (
    check_support,
    cited_ids,
    content_words,
    drop_unsupported,
    factual_numbers,
    numbers_in,
    split_claims,
)

PUMP = (
    '<source id="3">\nTitle: Chemical Process Pump PP Lined 7.5 HP\n'
    "Price: INR 68,000.00 per unit\nMOQ: 1\nSpecs: ph_range: 1-14; flow: 300 LPM; ip: IP55\n"
    "Supplier: Shakti Flow Systems Pvt Ltd (supplier id 1)\nSupplier city: Pithampur\n</source>"
)
GLOVES = (
    '<source id="8">\nTitle: Cut Resistant Kevlar Gloves Level 5\nPrice: INR 195.00 per unit\n'
    "MOQ: 200\nSpecs: standard: EN 388\nSupplier: SafeGuard Industrial (supplier id 2)\n</source>"
)
SOURCES = {3: PUMP, 8: GLOVES}


def test_numbers_are_normalised() -> None:
    assert numbers_in("INR 68,000.00 and 68000 and 1,00,000 and 7.50") == {
        "68000", "100000", "7.5"
    }


def test_small_bare_counts_are_not_facts() -> None:
    assert factual_numbers("Here are 2 options from 3 suppliers [3].") == set()
    assert factual_numbers("1. The pump [3]") == set()  # list marker
    assert factual_numbers("A 5 HP motor at Rs 9 per unit") == {"5", "9"}
    assert factual_numbers("It needs 12 pairs") == {"12"}


def test_supported_answer_passes() -> None:
    answer = (
        "Two options suit acid transfer:\n"
        "* The PP lined pump costs ₹68,000 per unit and handles pH 1-14 [3].\n"
        "* Shakti Flow Systems in Pithampur sells it with MOQ 1 [3].\n"
        "* For handling, the Kevlar gloves cost INR 195.00 with MOQ 200 [8]."
    )
    report = check_support(answer, SOURCES)
    assert report.ok, report.failures


def test_wrong_number_fails() -> None:
    report = check_support("The pump delivers 450 LPM [3].", SOURCES)
    assert [f.reason for f in report.failures] == ["450 not stated in source(s) 3"]


def test_fact_cited_to_the_wrong_product_fails() -> None:
    report = check_support("The gloves are EN 388 certified at INR 195 [3].", SOURCES)
    assert len(report.failures) == 1
    assert "not stated in source(s) 3" in report.failures[0].reason


def test_claim_about_a_different_product_fails_on_terms() -> None:
    report = check_support("These Kevlar gloves resist cuts [3].", SOURCES)
    assert report.failures and "shares no terms" in report.failures[0].reason


def test_uncited_factual_number_fails_but_framing_passes() -> None:
    report = check_support("Here are two options.\nBuying 250 units costs 48,750.", SOURCES)
    assert [f.claim for f in report.failures] == ["Buying 250 units costs 48,750."]


def test_numbers_from_the_question_are_allowed() -> None:
    report = check_support(
        "For your 250 units, the pump is INR 68,000.00 each [3].", SOURCES,
        question="I need 250 units of an acid pump",
    )
    assert report.ok


def test_citing_an_unknown_product_fails() -> None:
    report = check_support("A cheaper pump exists [99].", SOURCES)
    assert report.failures[0].reason == "cites 99, which was not retrieved"


def test_comparison_sentence_checks_union_of_cited_sources() -> None:
    report = check_support("The pump is INR 68,000.00 and the gloves INR 195.00 [3][8].", SOURCES)
    assert report.ok


def test_split_claims_keeps_decimals_and_citations() -> None:
    claims = split_claims("The 7.5 HP pump is PP lined [3]. It costs INR 68,000.00 [3][8].")
    assert [c.text for c in claims] == [
        "The 7.5 HP pump is PP lined [3].", "It costs INR 68,000.00 [3][8]."
    ]
    assert claims[1].cited == [3, 8]


def test_drop_unsupported_keeps_good_sentences_and_bullets() -> None:
    answer = "* The pump costs INR 68,000.00 [3]. It delivers 450 LPM [3].\n* Gloves: MOQ 200 [8]."
    report = check_support(answer, SOURCES)
    assert drop_unsupported(answer, report) == (
        "* The pump costs INR 68,000.00 [3].\n* Gloves: MOQ 200 [8]."
    )
    assert cited_ids(answer) == [3, 8]


def test_generic_words_do_not_count_as_overlap() -> None:
    assert content_words("The best supplier offers a good price") == set()


# --- Nested bullets inherit the parent bullet's citation -----------------------------

NESTED = (
    "Two options:\n"
    "* **Chemical Process Pump PP Lined 7.5 HP** [3]\n"
    "  * **Price:** INR 68,000.00 per unit\n"
    "  * **Specs:** 300 LPM, pH 1-14\n"
    "    * Rated IP55\n"
    "* **Kevlar Gloves Level 5** [8]\n"
    "  * **MOQ:** 200\n"
)


def test_sub_bullets_inherit_the_parent_citation() -> None:
    claims = {c.text: c for c in split_claims(NESTED)}
    assert claims["* **Price:** INR 68,000.00 per unit"].cited == [3]
    assert claims["* **Price:** INR 68,000.00 per unit"].inherited
    assert claims["* Rated IP55"].cited == [3]  # grandchild, via the child
    assert claims["* **MOQ:** 200"].cited == [8]  # next parent, not the previous one
    assert check_support(NESTED, SOURCES).ok


def test_inherited_numbers_are_still_checked_against_the_parent_product() -> None:
    answer = "* **PP Lined Pump** [3]\n  * **Price:** INR 72,000.00 per unit\n  * MOQ 200"
    reasons = [f.reason for f in check_support(answer, SOURCES).failures]
    assert reasons == [
        "72000 not stated in source(s) 3 (cited by the parent bullet)",
        "200 not stated in source(s) 3 (cited by the parent bullet)",  # gloves' MOQ
    ]


def test_siblings_top_level_lines_and_uncited_parents_do_not_pass_citations() -> None:
    sibling = "* The pump [3]\n* Costs INR 68,000.00"
    assert [f.claim for f in check_support(sibling, SOURCES).failures] == ["* Costs INR 68,000.00"]
    paragraph = "* The pump [3]\nIt costs INR 68,000.00"
    assert [f.claim for f in check_support(paragraph, SOURCES).failures] == [
        "It costs INR 68,000.00"
    ]
    uncited_parent = "* The pump\n  * Costs INR 68,000.00"
    assert len(check_support(uncited_parent, SOURCES).failures) == 1


def test_a_child_with_its_own_citation_uses_it() -> None:
    answer = "* Pumps [3]\n  * Gloves need MOQ 200 [8]"
    claims = split_claims(answer)
    assert claims[1].cited == [8] and not claims[1].inherited
    assert check_support(answer, SOURCES).ok
