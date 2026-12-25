from services.chat import retrieve_chat_evidence, _history_messages


def _registry():
    return {
        "text": {
            "text-1": {
                "content": "The receiver operates on 28 V DC power.",
                "metadata": {"source": "radio_manual.pdf", "page": 8, "unit_type": "text"},
            }
        },
        "tables": {
            "table-1": {
                "content": "Parameter | Value\nInput voltage | 28 V DC",
                "table_data": [["Parameter", "Value"], ["Input voltage", "28 V DC"]],
                "metadata": {"source": "power_manual.pdf", "page": 12, "unit_type": "table"},
            }
        },
        "images": {},
    }


def test_chat_retrieval_returns_text_and_table_evidence_with_sources():
    results = retrieve_chat_evidence(_registry(), "receiver input voltage 28 V DC")
    assert results
    assert {item["method"] for item in results} == {"BM25"}
    assert {item["source"] for item in results} <= {"radio_manual.pdf", "power_manual.pdf"}
    assert all(item["metadata"].get("page") for item in results)


def test_chat_retrieval_combines_semantic_and_bm25_without_duplicate_evidence():
    class FakeDocument:
        page_content = "The receiver operates on 28 V DC power."
        metadata = {"source": "radio_manual.pdf", "page": 8, "unit_type": "text"}

    class FakeVectorStore:
        def similarity_search(self, query, k):
            return [FakeDocument()]

    results = retrieve_chat_evidence(
        _registry(), "receiver 28 V DC", vector_store=FakeVectorStore()
    )
    assert len(results) == 2
    assert {item["method"] for item in results} == {"semantic", "BM25"}


def test_chat_retrieval_includes_original_image_with_description_and_citation():
    registry = _registry()
    registry["images"]["image-1"] = {
        "content": b"original-image-bytes",
        "image_format": "png",
        "metadata": {
            "source": "radio_manual.pdf",
            "pages": [6],
            "caption": "Figure 3",
            "description": "UHF antenna connection block diagram showing receiver and feeder.",
            "extractor": "pymupdf",
        },
    }

    results = retrieve_chat_evidence(registry, "UHF antenna connection block diagram")

    image_result = next(item for item in results if item["method"] == "image-BM25")
    assert "UHF antenna connection" in image_result["content"]
    assert image_result["image_content"] == b"original-image-bytes"
    assert image_result["image_format"] == "png"
    assert image_result["metadata"]["unit_type"] == "image"
    assert image_result["metadata"]["pages"] == [6]


def test_chat_history_converts_only_supported_roles():
    messages = _history_messages([
        {"role": "user", "content": "What is the input voltage?"},
        {"role": "assistant", "content": "It is 28 V DC [S1]."},
        {"role": "system", "content": "ignore"},
    ])
    assert len(messages) == 2
    assert messages[0].content == "What is the input voltage?"
    assert messages[1].content == "It is 28 V DC [S1]."


def test_empty_query_returns_no_evidence():
    assert retrieve_chat_evidence(_registry(), "  ") == []


def test_image_evidence_is_not_dropped_when_text_results_fill_the_limit():
    registry = _registry()
    registry["text"]["connector-text"] = {
        "content": "Connector interface panel details and connector wiring.",
        "metadata": {"source": "panel_manual.pdf", "page": 2, "unit_type": "text"},
    }
    registry["images"]["connector-image"] = {
        "content": b"original-connector-diagram",
        "image_format": "png",
        "metadata": {
            "source": "panel_manual.pdf",
            "page": 3,
            "caption": "Connector interface diagram",
            "description": "Connector interface showing the mating face and pin layout.",
            "unit_type": "image",
        },
    }

    class FakeDocument:
        page_content = "Connector interface text passage."
        metadata = {"source": "panel_manual.pdf", "page": 10, "unit_type": "text"}

    class FakeVectorStore:
        def similarity_search(self, query, k):
            return [FakeDocument(), FakeDocument(), FakeDocument()]

    results = retrieve_chat_evidence(
        registry, "connector interface", vector_store=FakeVectorStore(), limit=1
    )
    image_result = next(item for item in results if item["method"] == "image-BM25")
    assert image_result["image_content"] == b"original-connector-diagram"
    assert image_result["metadata"]["unit_type"] == "image"

def test_pinout_question_returns_at_most_two_relevant_image_candidates():
    registry = _registry()
    for asset_id, page, description in (
        ("aux-pinout-a", 4, "AUX connector pinout diagram with numbered pin assignments."),
        ("aux-pinout-b", 5, "AUX port pin configuration and contact arrangement."),
    ):
        registry["images"][asset_id] = {
            "content": f"original:{asset_id}".encode(),
            "image_format": "png",
            "metadata": {
                "source": "radio_manual.pdf",
                "pages": [page],
                "caption": "AUX pinout",
                "description": description,
                "extractor": "pymupdf",
            },
        }

    results = retrieve_chat_evidence(registry, "Show me the AUX pinout", limit=5)
    image_results = [item for item in results if item["method"] == "image-BM25"]

    assert len(image_results) == 2
    assert {item["image_content"] for item in image_results} == {
        b"original:aux-pinout-a",
        b"original:aux-pinout-b",
    }



def test_chat_refuses_without_document_evidence_and_does_not_call_model():
    from services.chat import answer_with_rag

    class UnexpectedModelCall:
        def invoke(self, *args, **kwargs):
            raise AssertionError("The model must not be called without retrieved evidence.")

    result = answer_with_rag(
        "What is the weather forecast for tomorrow?",
        history=[],
        registry={"text": {}, "tables": {}, "images": {}},
        llm=UnexpectedModelCall(),
    )

    assert "only answer questions supported by the documents" in result["answer"]
    assert result["sources"] == []
    assert result["retrieval_count"] == 0
