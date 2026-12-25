"""Regression tests for offline keyword search."""
from services.keyword_search import search_keyword_assets


def _registry():
    return {
        "text": {
            "text-1": {
                "content": "The UHF antenna operates across the specified frequency band.",
                "metadata": {"source": "radio_manual.pdf", "page": 4},
            },
            "text-2": {
                "content": "The power supply provides regulated 28 V DC to the avionics unit.",
                "metadata": {"source": "power_manual.docx", "paragraph_index": 8},
            },
        },
        "tables": {
            "table-1": {
                "content": "Parameter | Value\nNominal voltage | 28 V DC",
                "metadata": {"source": "power_manual.pdf", "page": 12, "caption": "Power supply specifications"},
            },
        },
        "images": {},
    }


def test_keyword_search_finds_text_and_table_assets():
    results = search_keyword_assets(_registry(), "28 V DC")
    assert results
    assert {result["unit_type"] for result in results} == {"text", "table"}
    assert results[0]["metadata"]["source"] in {"power_manual.docx", "power_manual.pdf"}


def test_exact_phrase_ranks_above_partial_term_match():
    results = search_keyword_assets(_registry(), "UHF antenna")
    assert results[0]["metadata"]["source"] == "radio_manual.pdf"
    assert results[0]["matched_terms"] == ["antenna", "uhf"]


def test_search_is_case_insensitive_and_returns_source_metadata():
    results = search_keyword_assets(_registry(), "FREQUENCY")
    assert len(results) == 1
    assert results[0]["metadata"]["page"] == 4
    assert "frequency" in results[0]["snippet"].casefold()


def test_empty_or_punctuation_only_query_returns_no_results():
    assert search_keyword_assets(_registry(), "") == []
    assert search_keyword_assets(_registry(), "!!!") == []


def test_limit_is_respected_and_invalid_limit_rejected():
    assert len(search_keyword_assets(_registry(), "28", limit=1)) == 1
    try:
        search_keyword_assets(_registry(), "28", limit=0)
    except ValueError as exc:
        assert "limit" in str(exc)
    else:
        raise AssertionError("Expected ValueError for limit=0")
