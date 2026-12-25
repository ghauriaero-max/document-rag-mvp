"""Regression tests for natural-language technical image retrieval."""

from services.image_retrieval import LexicalImageRetriever


def _asset(source, page, description="", caption="", nearby_text="", keywords=None):
    return {
        "content": f"original-bytes:{source}:{page}".encode(),
        "image_format": "png",
        "metadata": {
            "source": source,
            "pages": [page],
            "description": description,
            "caption": caption,
            "nearby_text": nearby_text,
            "keywords": keywords or [],
            "extractor": "pymupdf",
        },
    }


def test_connector_interface_query_finds_pinout_and_mating_face_terminology():
    images = {
        "connector-face": _asset(
            "avionics_manual.pdf",
            14,
            description=(
                "Subject: circular electrical connector interface. Visual details: "
                "front mating face of a receptacle with a numbered contact arrangement "
                "and pin configuration. Search terms: connector face, pinout, "
                "contact layout, plug and receptacle."
            ),
            caption="Figure 8 — Connector front view",
        ),
        "antenna": _asset(
            "avionics_manual.pdf",
            22,
            description="UHF antenna installation and receiver feeder block diagram.",
            caption="Figure 12 — Antenna installation",
        ),
    }

    results = LexicalImageRetriever().retrieve(
        images, "Show me the connector interface", limit=2
    )

    assert results
    assert results[0]["asset_id"] == "connector-face"
    assert results[0]["content"] == b"original-bytes:avionics_manual.pdf:14"
    assert results[0]["source_reference"]["citation"] == (
        "avionics_manual.pdf · Pages 14"
    )
    assert "pin configuration" in results[0]["snippet"]


def test_connector_interface_query_can_match_extracted_nearby_page_text():
    images = {
        "image-with-context": _asset(
            "radio_manual.pdf",
            6,
            description="Circular multipole electrical component viewed from the front.",
            caption="Figure 3",
            nearby_text=(
                "Connector J4 interface. Mating face and contact layout. "
                "Refer to the connector pin assignment table."
            ),
        ),
        "unrelated": _asset(
            "radio_manual.pdf",
            9,
            description="Power supply block diagram showing regulator stages.",
            caption="Figure 5 — Power supply",
        ),
    }

    results = LexicalImageRetriever().retrieve(
        images, "Show me the connector interface", limit=2
    )

    assert results
    assert results[0]["asset_id"] == "image-with-context"
    assert "Connector J4 interface" in results[0]["snippet"]
    assert results[0]["source_reference"]["location"] == [6]


def test_image_search_ignores_conversational_filler_and_preserves_original_bytes():
    images = {
        "connector": _asset(
            "connector_manual.pdf",
            3,
            description="Electrical connector plug and socket pin arrangement.",
        )
    }

    retriever = LexicalImageRetriever()
    plain = retriever.retrieve(images, "connector interface")
    conversational = retriever.retrieve(images, "Please show me the connector interface")

    assert plain and conversational
    assert plain[0]["asset_id"] == conversational[0]["asset_id"] == "connector"
    assert conversational[0]["content"] == images["connector"]["content"]
