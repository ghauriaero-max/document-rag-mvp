"""Contract tests for swappable image retrieval backends."""
from services.image_retrieval import (
    ImageMatch,
    LexicalImageRetriever,
    SemanticImageRetriever,
    get_image_retriever,
)
from services.multimodal_retrieval import retrieve_all


class FakeMultimodalEncoder:
    def __init__(self):
        self.image_calls = []
        self.text_calls = []

    def embed_image(self, image_bytes, image_format):
        self.image_calls.append((image_bytes, image_format))
        return [1.0, 0.0, 0.0]

    def embed_text(self, text):
        self.text_calls.append(text)
        return [1.0, 0.0, 0.0]


class FakeVectorIndex:
    def __init__(self):
        self.items = {}
        self.search_calls = []

    def upsert(self, asset_id, vector, metadata):
        self.items[asset_id] = (list(vector), dict(metadata))

    def search(self, vector, limit):
        self.search_calls.append((list(vector), limit))
        return [ImageMatch("diagram-1", 0.91)]


def _images():
    return {
        "diagram-1": {
            "content": b"unchanged-original-image",
            "image_format": "png",
            "metadata": {
                "source": "avionics_manual.pdf",
                "pages": [7],
                "caption": "Radio communication architecture",
                "extractor": "pymupdf_vector_region",
            },
        }
    }


def test_default_backend_is_lexical_and_requires_no_model_or_api():
    backend = get_image_retriever()
    assert isinstance(backend, LexicalImageRetriever)
    results = backend.retrieve(_images(), "radio communication")
    assert results[0]["content"] == b"unchanged-original-image"
    assert results[0]["retrieval_backend"] == "lexical_bm25"


def test_semantic_adapter_indexes_image_bytes_and_returns_original_asset():
    encoder = FakeMultimodalEncoder()
    index = FakeVectorIndex()
    backend = SemanticImageRetriever(encoder, index)

    assert backend.index_assets(_images()) == 1
    results = backend.retrieve(_images(), "radio network topology", limit=3)

    assert encoder.image_calls == [(b"unchanged-original-image", "png")]
    assert encoder.text_calls == ["radio network topology"]
    assert index.search_calls == [([1.0, 0.0, 0.0], 3)]
    assert results[0]["content"] == b"unchanged-original-image"
    assert results[0]["source_reference"]["location"] == [7]
    assert results[0]["retrieval_backend"] == "semantic_vector"


def test_semantic_backend_is_injected_without_changing_unified_result_contract():
    encoder = FakeMultimodalEncoder()
    index = FakeVectorIndex()
    backend = get_image_retriever("semantic", encoder=encoder, index=index)
    backend.index_assets(_images())

    registry = {"text": {}, "tables": {}, "images": _images()}
    results = retrieve_all(
        registry, "radio architecture", image_retriever=backend
    )

    assert results["images"][0]["retrieval_backend"] == "semantic_vector"
    assert results["combined"][0]["modality"] == "image"


def test_semantic_backend_requires_explicit_dependencies():
    try:
        get_image_retriever("semantic")
    except ValueError as exc:
        assert "encoder and vector index" in str(exc)
    else:
        raise AssertionError("Semantic mode must not silently fall back to lexical search")
