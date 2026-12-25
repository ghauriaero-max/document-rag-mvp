"""LangChain document preparation and FAISS indexing services."""

from __future__ import annotations

from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from services.extraction import ExtractedUnit


def build_langchain_documents(
    units: list[ExtractedUnit],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Convert extracted units into traceable LangChain Documents.

    Text units are split into overlapping chunks. Tables remain intact as
    individual documents so their row/column relationships are not broken.
    """
    size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    if size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    documents: list[Document] = []
    for unit in units:
        text = unit.content.strip()
        if not text:
            continue

        metadata: dict[str, Any] = {
            **unit.metadata,
            "unit_type": unit.unit_type,
        }

        if unit.unit_type == "table":
            # Keep the complete table together; table_data preserves its grid.
            if unit.table_data is not None:
                metadata["table_data"] = unit.table_data
            documents.append(Document(page_content=text, metadata=metadata))
            continue

        source_document = Document(page_content=text, metadata=metadata)
        chunks = splitter.split_documents([source_document])
        for chunk_index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = chunk_index
            documents.append(chunk)

    return documents


def create_faiss_vector_store(
    units: list[ExtractedUnit],
    api_key: str | None = None,
    embedding_model: str | None = None,
) -> FAISS:
    """Embed prepared LangChain Documents and create an in-memory FAISS store."""
    documents = build_langchain_documents(units)
    if not documents:
        raise ValueError("No non-empty text or table units are available to index.")

    resolved_key = api_key or settings.openai_api_key
    if not resolved_key:
        raise ValueError("OpenAI API key is not configured.")

    resolved_key = api_key or settings.openai_api_key
    if not resolved_key:
        raise ValueError("OpenAI API key is not configured.")

    embeddings = OpenAIEmbeddings(
        model=embedding_model or settings.embedding_model,
        api_key=resolved_key,
    )
    return FAISS.from_documents(documents, embeddings)


def retrieve_similar_documents(
    vector_store: FAISS,
    question: str,
    k: int | None = None,
) -> list[Document]:
    """Retrieve the most similar indexed chunks for a user question."""
    query = question.strip()
    if not query:
        raise ValueError("Question must not be empty.")
    return vector_store.similarity_search(
        query,
        k=k or settings.retrieval_top_k,
    )


def save_faiss_index(vector_store: FAISS, index_name: str = "default") -> dict[str, Any]:
    """Package a LangChain FAISS index and persist it in PostgreSQL."""
    import tempfile
    import zipfile
    from pathlib import Path
    from services.persistence import save_vector_index_blob

    with tempfile.TemporaryDirectory() as temp_dir:
        index_dir = Path(temp_dir) / "faiss"
        vector_store.save_local(str(index_dir))
        archive_path = Path(temp_dir) / "index.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for file_path in index_dir.iterdir():
                archive.write(file_path, arcname=file_path.name)
        payload = archive_path.read_bytes()

    metadata = {
        "index_name": index_name,
        "embedding_model": settings.embedding_model,
        "format": "langchain-faiss-local-v1",
        "size_bytes": len(payload),
    }
    save_vector_index_blob(index_name, payload, metadata)
    return metadata


def load_faiss_index(index_name: str = "default") -> FAISS | None:
    """Restore an application-generated FAISS index from trusted PostgreSQL storage."""
    import tempfile
    import zipfile
    from pathlib import Path
    from services.persistence import load_vector_index_blob

    saved = load_vector_index_blob(index_name)
    if saved is None:
        return None
    metadata = saved["metadata"]
    if metadata.get("format") != "langchain-faiss-local-v1":
        raise ValueError("The stored vector index format is not supported.")
    if metadata.get("embedding_model") != settings.embedding_model:
        raise ValueError("The stored index uses a different embedding model; rebuild it.")
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required to restore the FAISS embedding configuration.")

    embeddings = OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
    with tempfile.TemporaryDirectory() as temp_dir:
        archive_path = Path(temp_dir) / "index.zip"
        archive_path.write_bytes(saved["content"])
        index_dir = Path(temp_dir) / "faiss"
        index_dir.mkdir()
        with zipfile.ZipFile(archive_path, "r") as archive:
            if set(archive.namelist()) != {"index.faiss", "index.pkl"}:
                raise ValueError("The stored FAISS archive contains unexpected files.")
            archive.extractall(index_dir)
        return FAISS.load_local(
            str(index_dir), embeddings, allow_dangerous_deserialization=True
        )


def _chunk_fingerprint(document: Document) -> str:
    """Stable identity for one embedded chunk, independent of runtime session."""
    import hashlib
    import json

    identity = {
        "content": document.page_content,
        "unit_type": document.metadata.get("unit_type", "text"),
        "source": document.metadata.get("source", document.metadata.get("filename", "")),
        "page": document.metadata.get("page"),
        "paragraph_index": document.metadata.get("paragraph_index"),
        "table_index": document.metadata.get("table_index"),
        "chunk_index": document.metadata.get("chunk_index"),
        "start_index": document.metadata.get("start_index"),
    }
    payload = json.dumps(identity, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def update_faiss_vector_store(
    units: list[ExtractedUnit],
    vector_store: FAISS | None = None,
    api_key: str | None = None,
    embedding_model: str | None = None,
) -> tuple[FAISS, dict[str, int]]:
    """Add only unseen chunks to an existing FAISS index.

    Existing indexes created before fingerprint metadata was introduced are
    inspected and fingerprinted in memory, avoiding re-embedding their content.
    """
    documents = build_langchain_documents(units)
    if not documents:
        raise ValueError("No non-empty text or table units are available to index.")

    existing_fingerprints: set[str] = set()
    if vector_store is not None:
        for stored in vector_store.docstore._dict.values():
            existing_fingerprints.add(_chunk_fingerprint(stored))

    new_documents: list[Document] = []
    new_ids: list[str] = []
    seen_this_batch: set[str] = set()
    for document in documents:
        fingerprint = _chunk_fingerprint(document)
        if fingerprint in existing_fingerprints or fingerprint in seen_this_batch:
            continue
        document.metadata["chunk_fingerprint"] = fingerprint
        new_documents.append(document)
        new_ids.append(fingerprint)
        seen_this_batch.add(fingerprint)

    if not new_documents:
        if vector_store is None:
            raise ValueError("No new chunks were found and no existing vector index is available.")
        return vector_store, {
            "total_chunks": len(documents),
            "new_chunks": 0,
            "skipped_chunks": len(documents),
        }

    embeddings = OpenAIEmbeddings(
        model=embedding_model or settings.embedding_model,
        api_key=resolved_key,
    )
    if vector_store is None:
        vector_store = FAISS.from_documents(new_documents, embeddings, ids=new_ids)
    else:
        vector_store.add_documents(new_documents, ids=new_ids)

    return vector_store, {
        "total_chunks": len(documents),
        "new_chunks": len(new_documents),
        "skipped_chunks": len(documents) - len(new_documents),
    }
