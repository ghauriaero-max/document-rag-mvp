"""Regression tests for technical-manual BM25 search."""
from services.keyword_search import search_keyword_assets, _tokens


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
            "text-3": {
                "content": (
                    "The general system overview describes the aircraft electrical "
                    "architecture and contains background information. " * 8
                ),
                "metadata": {"source": "overview.pdf", "page": 1},
            },
        },
        "tables": {
            "table-1": {
                "content": "Parameter | Value\nNominal voltage | 28 V DC",
                "table_data": [
                    ["Parameter", "Value"],
                    ["Nominal voltage", "28 V DC"],
                    ["Maximum voltage", "32 V DC"],
                ],
                "metadata": {
                    "source": "power_manual.pdf",
                    "page": 12,
                    "caption": "Power supply specifications",
                },
            },
        },
        "images": {},
    }


def test_bm25_finds_text_and_table_assets_for_voltage_query():
    results = search_keyword_assets(_registry(), "28 V DC")
    assert {result["unit_type"] for result in results} == {"text", "table"}
    assert results[0]["score"] > 0
    assert results[0]["metadata"]["source"] in {
        "power_manual.docx", "power_manual.pdf"
    }


def test_voltage_notation_is_normalized():
    registry = _registry()
    for query in ("28VDC", "28 VDC", "28V DC", "28-volt"):
        assert search_keyword_assets(registry, query)


def test_compact_voltage_tokens_are_split_consistently():
    assert _tokens("28VDC") == ["28", "v", "dc"]
    assert _tokens("28 V DC") == ["28", "v", "dc"]


def test_communications_synonyms_expand_query():
    results = search_keyword_assets(_registry(), "ultra high frequency aerial")
    assert results
    assert results[0]["metadata"]["source"] == "radio_manual.pdf"


def test_table_results_preserve_header_and_matching_row_context():
    results = search_keyword_assets(_registry(), "maximum voltage 32 V DC")
    table_result = next(result for result in results if result["unit_type"] == "table")
    assert "Maximum voltage" in table_result["matched_row"]
    assert "32 V DC" in table_result["matched_row"]
    assert table_result["metadata"]["page"] == 12


def test_bm25_ranks_specific_match_above_long_background_text():
    results = search_keyword_assets(_registry(), "UHF antenna")
    assert results[0]["metadata"]["source"] == "radio_manual.pdf"
    assert results[0]["matched_terms"]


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


def test_search_returns_one_best_result_per_table_asset():
    results = search_keyword_assets(_registry(), "voltage")
    assert sum(result["unit_type"] == "table" for result in results) == 1
