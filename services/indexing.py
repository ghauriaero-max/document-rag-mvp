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
    resolved_key = api_key or settings.openai_api_key
    if not resolved_key:
        raise ValueError("OpenAI API key is not configured.")

    documents = build_langchain_documents(units)
    if not documents:
        raise ValueError("No non-empty text or table units are available to index.")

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
