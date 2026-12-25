"""Independent text, structured-table, and original-image retrieval.

Text and table ranking use technical BM25. Image ranking is delegated to a
pluggable backend: lexical BM25 today, with a semantic vector adapter available
for a future multimodal encoder and vector index.
"""
from __future__ import annotations

from typing import Any

from services.image_retrieval import (
    ImageRetriever,
    LexicalImageRetriever,
)
from services.keyword_search import search_keyword_assets


def _source_reference(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return a consistent, human-readable source and location reference."""
    source = metadata.get("source") or metadata.get("filename") or "Unknown source"
    if metadata.get("page") is not None:
        location: str | int | list[int] = metadata["page"]
        location_label = f"Page {metadata['page']}"
    elif metadata.get("pages"):
        location = sorted({int(page) for page in metadata["pages"]})
        location_label = "Pages " + ", ".join(str(page) for page in location)
    elif metadata.get("paragraph_index") is not None:
        location = metadata["paragraph_index"]
        location_label = f"Paragraph {location}"
    elif metadata.get("image_indices"):
        location = metadata["image_indices"]
        location_label = "Image index " + ", ".join(str(index) for index in location)
    elif metadata.get("diagram_index") is not None:
        location = metadata["diagram_index"]
        location_label = f"Diagram candidate {location}"
    else:
        location = None
        location_label = "Location not available"
    return {
        "source": str(source),
        "location": location,
        "location_label": location_label,
        "citation": f"{source} · {location_label}",
    }


def retrieve_text(
    registry: dict[str, dict[str, dict[str, Any]]],
    query: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve text chunks independently with BM25."""
    text_only = {"text": registry.get("text", {}), "tables": {}, "images": {}}
    results = search_keyword_assets(text_only, query, limit=limit)
    for result in results:
        result["modality"] = "text"
        result["source_reference"] = _source_reference(result["metadata"])
    return results


def retrieve_tables(
    registry: dict[str, dict[str, dict[str, Any]]],
    query: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve structured table assets independently, preserving matching rows."""
    tables_only = {"text": {}, "tables": registry.get("tables", {}), "images": {}}
    results = search_keyword_assets(tables_only, query, limit=limit)
    for result in results:
        result["modality"] = "table"
        result["source_reference"] = _source_reference(result["metadata"])
    return results


def retrieve_images(
    registry: dict[str, dict[str, dict[str, Any]]],
    query: str,
    limit: int = 5,
    image_retriever: ImageRetriever | None = None,
) -> list[dict[str, Any]]:
    """Retrieve original images through the selected, replaceable backend."""
    retriever = image_retriever or LexicalImageRetriever()
    # Image results are a visual aid, not a gallery: keep only the top two.
    return retriever.retrieve(registry.get("images", {}), query, limit=min(2, limit))


def retrieve_all(
    registry: dict[str, dict[str, dict[str, Any]]],
    query: str,
    limit_per_type: int = 5,
    image_retriever: ImageRetriever | None = None,
) -> dict[str, Any]:
    """Run all three independent pipelines and return a unified ranked view.

    Scores are normalized within each modality before cross-modality sorting;
    raw backend scores remain available in each result for auditability.
    The image backend is dependency-injected, so semantic retrieval can be
    enabled later without changing the UI or unified result contract.
    """
    if limit_per_type < 1:
        raise ValueError("limit_per_type must be at least 1.")
    if not query.strip():
        return {"text": [], "tables": [], "images": [], "combined": []}

    text_results = retrieve_text(registry, query, limit_per_type)
    table_results = retrieve_tables(registry, query, limit_per_type)
    image_results = retrieve_images(
        registry, query, limit_per_type, image_retriever=image_retriever
    )
    groups = {
        "text": text_results,
        "tables": table_results,
        "images": image_results,
    }
    combined: list[dict[str, Any]] = []
    for modality, results in groups.items():
        max_score = max((item["score"] for item in results), default=0.0)
        for result in results:
            item = dict(result)
            item["normalized_score"] = (
                item["score"] / max_score if max_score > 0 else 0.0
            )
            combined.append(item)
    combined.sort(
        key=lambda item: (
            -item["normalized_score"],
            -item["score"],
            item["modality"],
            item["source_reference"]["source"].casefold(),
        )
    )
    return {
        "text": text_results,
        "tables": table_results,
        "images": image_results,
        "combined": combined,
    }
