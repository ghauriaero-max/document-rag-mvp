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


def test_nearby_page_text_alone_cannot_promote_an_unrelated_image():
    images = {
        "unrelated-image": _asset(
            "radio_manual.pdf",
            6,
            description="Power supply block diagram showing regulator stages.",
            caption="Figure 3 — Power supply",
            nearby_text=(
                "Connector J4 interface. Mating face and contact layout. "
                "Refer to the connector pin assignment table."
            ),
        ),
    }

    results = LexicalImageRetriever().retrieve(
        images, "Show me the connector interface", limit=2
    )

    assert results == []


def test_aux_pinout_query_requires_aux_and_pinout_evidence_on_the_figure():
    images = {
        "correct-aux-pinout": _asset(
            "radio_manual.pdf",
            11,
            description=(
                "AUX connector pinout diagram showing the auxiliary audio port "
                "and its numbered pin assignment."
            ),
            caption="Figure 7 — AUX connector pin assignment",
        ),
        "wrong-connector": _asset(
            "radio_manual.pdf",
            12,
            description="Main power connector pinout with numbered contacts.",
            caption="Figure 8 — Power connector",
            nearby_text="AUX pinout is discussed in the adjacent paragraph.",
        ),
        "wrong-context": _asset(
            "radio_manual.pdf",
            13,
            description="Audio amplifier block diagram and signal flow.",
            caption="Figure 9 — Audio stages",
            nearby_text="AUX connector pinout and wiring details.",
        ),
    }

    results = LexicalImageRetriever().retrieve(
        images, "Show me the AUX pinout", limit=5
    )

    assert [result["asset_id"] for result in results] == ["correct-aux-pinout"]
    assert results[0]["content"] == b"original-bytes:radio_manual.pdf:11"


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
