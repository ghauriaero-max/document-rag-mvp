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



def test_streamcaster_manual_aux_pinout_returns_two_model_specific_figures():
    images = {
        "sc4400-aux": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf",
            25,
            caption="Figure 8 SC4400 AUX Pinout Diagram (Cable Side)",
            nearby_text="Table 4 SC4400 USB/GPIO Connector Pinout.",
        ),
        "sc4200-aux": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf",
            28,
            caption="Figure 11 SC4200 AUX Pinout Diagram (Cable Side)",
            nearby_text="Table 8 SC4200 USB/GPIO Connector Pinout.",
        ),
        "sc3822-usb-gpio": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf",
            32,
            caption="Figure 14 SC3822 USB/GPIO Pinout Diagram (Cable Side)",
            nearby_text="AUX connector is discussed in this section.",
        ),
        "power-diagram": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf",
            25,
            caption="Figure 7 SC4400 Power Serial Ethernet Pinout Diagram (Cable Side)",
            nearby_text="Figure 8 SC4400 AUX Pinout Diagram.",
        ),
    }

    retriever = LexicalImageRetriever()
    generic = retriever.retrieve(images, "Show me the AUX pinout", limit=5)
    model_specific = retriever.retrieve(images, "Show me the SC4400 AUX pinout", limit=5)

    assert {item["asset_id"] for item in generic} == {"sc4400-aux", "sc4200-aux"}
    assert [item["asset_id"] for item in model_specific] == ["sc4400-aux"]
    assert all(item["content"] for item in generic)


def test_streamcaster_manual_retrieves_other_figure_categories_by_caption():
    images = {
        "sc4400-enclosure": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf", 15,
            caption="Figure 2 StreamCaster 4400 Ruggedized Enclosure",
        ),
        "sc4200-mechanical": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf", 42,
            caption="Figure 19 SC4200 Mechanical Drawing and Mounting Pattern",
        ),
        "network-routing": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf", 91,
            caption="Figure 51 Routing Path",
        ),
        "spectrum-scan": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf", 82,
            caption="Figure 41 Spectrum Scan Results",
        ),
        "map-overlay": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf", 101,
            caption="Figure 61 Map Overlay",
        ),
        "wrong-aux": _asset(
            "StreamCaster V3.16.1.3 User Manual.pdf", 24,
            caption="Figure 8 SC4400 AUX Pinout Diagram (Cable Side)",
        ),
    }

    retriever = LexicalImageRetriever()
    cases = (
        ("SC4400 enclosure", "sc4400-enclosure"),
        ("SC4200 mechanical dimensions", "sc4200-mechanical"),
        ("network routing", "network-routing"),
        ("spectrum scan", "spectrum-scan"),
        ("map overlay", "map-overlay"),
    )
    for query, expected_id in cases:
        results = retriever.retrieve(images, query, limit=2)
        assert results, query
        assert results[0]["asset_id"] == expected_id, query
        assert results[0]["content"] == images[expected_id]["content"]
