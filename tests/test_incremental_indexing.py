"""Tests for fingerprint-based incremental vector indexing."""

from types import SimpleNamespace

from services.extraction import ExtractedUnit
from services import indexing


class FakeVectorStore:
    def __init__(self, documents=None):
        self.docstore = SimpleNamespace(_dict={})
        for index, document in enumerate(documents or []):
            self.docstore._dict[str(index)] = document
        self.added = []

    def add_documents(self, documents, ids):
        self.added.extend(zip(ids, documents))
        for identifier, document in zip(ids, documents):
            self.docstore._dict[identifier] = document


def test_incremental_index_skips_chunks_already_in_faiss(monkeypatch):
    unit = ExtractedUnit(
        unit_type="text",
        content="The communication system operates at 225 MHz.",
        metadata={"source": "manual.pdf", "page": 4},
    )
    existing_docs = indexing.build_langchain_documents([unit])
    store = FakeVectorStore(existing_docs)

    def embeddings_must_not_be_created(*args, **kwargs):
        raise AssertionError("Unchanged content must not trigger an embedding API client.")

    monkeypatch.setattr(indexing, "OpenAIEmbeddings", embeddings_must_not_be_created)
    updated, stats = indexing.update_faiss_vector_store([unit], vector_store=store)

    assert updated is store
    assert stats["new_chunks"] == 0
    assert stats["skipped_chunks"] == 1
    assert store.added == []


def test_incremental_index_embeds_only_new_chunks(monkeypatch):
    original = ExtractedUnit(
        unit_type="text",
        content="The communication system operates at 225 MHz.",
        metadata={"source": "manual.pdf", "page": 4},
    )
    additional = ExtractedUnit(
        unit_type="text",
        content="The backup channel operates at 243 MHz.",
        metadata={"source": "manual.pdf", "page": 5},
    )
    store = FakeVectorStore(indexing.build_langchain_documents([original]))

    class FakeEmbeddings:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(indexing, "OpenAIEmbeddings", FakeEmbeddings)
    updated, stats = indexing.update_faiss_vector_store(
        [original, additional], vector_store=store, api_key="test-key"
    )

    assert updated is store
    assert stats["new_chunks"] == 1
    assert stats["skipped_chunks"] == 1
    assert len(store.added) == 1
    assert len(store.docstore._dict) == 2


def test_chunk_fingerprint_is_stable():
    unit = ExtractedUnit(
        unit_type="text",
        content="A stable technical passage.",
        metadata={"source": "manual.pdf", "page": 2},
    )
    first = indexing.build_langchain_documents([unit])[0]
    second = indexing.build_langchain_documents([unit])[0]

    assert indexing._chunk_fingerprint(first) == indexing._chunk_fingerprint(second)
