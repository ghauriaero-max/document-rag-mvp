"""Tests for independent and unified multimodal retrieval."""
from services.multimodal_retrieval import (
    retrieve_all,
    retrieve_images,
    retrieve_tables,
    retrieve_text,
)


def _registry():
    return {
        "text": {
            "t1": {
                "content": "The UHF antenna connects to the radio frequency receiver.",
                "metadata": {"source": "radio_manual.pdf", "page": 4},
            }
        },
        "tables": {
            "tb1": {
                "content": "Parameter | Value\nInput voltage | 28 V DC",
                "table_data": [["Parameter", "Value"], ["Input voltage", "28 V DC"]],
                "metadata": {"source": "power_manual.pdf", "page": 12, "caption": "Power input specifications"},
            }
        },
        "images": {
            "im1": {
                "content": b"original-image-bytes",
                "image_format": "png",
                "metadata": {
                    "source": "radio_manual.pdf",
                    "pages": [6],
                    "caption": "UHF antenna connection block diagram",
                    "extractor": "pymupdf_vector_region",
                    "sha256": "abc123",
                },
            },
            "im2": {
                "content": b"standalone-image",
                "image_format": "jpeg",
                "metadata": {
                    "source": "panel.jpg",
                    "source_type": "standalone_upload",
                    "pages": [],
                },
            },
        },
    }


def test_text_pipeline_returns_document_and_page_reference():
    results = retrieve_text(_registry(), "UHF antenna")
    assert len(results) == 1
    assert results[0]["source_reference"]["citation"] == "radio_manual.pdf · Page 4"
    assert results[0]["modality"] == "text"


def test_table_pipeline_returns_structured_matching_row_and_page():
    results = retrieve_tables(_registry(), "input voltage 28 V DC")
    assert len(results) == 1
    assert "Input voltage" in results[0]["matched_row"]
    assert "28 V DC" in results[0]["matched_row"]
    assert results[0]["source_reference"]["location"] == 12


def test_image_pipeline_ranks_original_figure_metadata_and_preserves_bytes():
    results = retrieve_images(_registry(), "UHF antenna block diagram")
    assert len(results) == 1
    assert results[0]["content"] == b"original-image-bytes"
    assert results[0]["image_kind"] == "Vector diagram candidate"
    assert results[0]["source_reference"]["location"] == [6]


def test_unified_pipeline_returns_three_independent_collections_and_combined_list():
    results = retrieve_all(_registry(), "UHF antenna 28 VDC block diagram")
    assert results["text"]
    assert results["tables"]
    assert results["images"]
    assert {item["modality"] for item in results["combined"]} == {"text", "table", "image"}
    assert all(0 <= item["normalized_score"] <= 1 for item in results["combined"])


def test_unified_pipeline_empty_query_returns_empty_results():
    results = retrieve_all(_registry(), "  ")
    assert results == {"text": [], "tables": [], "images": [], "combined": []}


def test_invalid_limit_is_rejected():
    for function in (retrieve_text, retrieve_tables, retrieve_images):
        try:
            function(_registry(), "antenna", limit=0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{function.__name__} should reject a zero limit")
