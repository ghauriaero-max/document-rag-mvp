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
