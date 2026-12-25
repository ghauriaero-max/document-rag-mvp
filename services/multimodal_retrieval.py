"""Independent text, structured-table, and original-image retrieval.

All pipelines are local and API-free. Text and table ranking use the same
Okapi BM25 implementation as technical keyword search; image ranking uses
BM25 over available figure metadata and never alters the stored image bytes.
"""
from __future__ import annotations

from typing import Any

from services.keyword_search import _bm25_scores, _query_terms, _tokens, search_keyword_assets


def _source_reference(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return a consistent, human-readable source and location reference."""
    source = metadata.get("source") or metadata.get("filename") or "Unknown source"
    if metadata.get("page") is not None:
        location: str | int | list[int] = metadata["page"]
        location_label = f"Page {metadata['page']}"
    elif metadata.get("pages"):
        pages = sorted({int(page) for page in metadata["pages"]})
        location = pages
        location_label = "Pages " + ", ".join(str(page) for page in pages)
    elif metadata.get("paragraph_index") is not None:
        location = metadata["paragraph_index"]
        location_label = f"Paragraph {location}"
    elif metadata.get("image_indices"):
        indices = metadata["image_indices"]
        location = indices
        location_label = "Image index " + ", ".join(str(index) for index in indices)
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
) -> list[dict[str, Any]]:
    """Retrieve original raster images and rendered vector figures by metadata."""
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    terms = _query_terms(query)
    if not terms:
        return []

    candidates: list[dict[str, Any]] = []
    corpus: list[list[str]] = []
    for asset_id, item in registry.get("images", {}).items():
        metadata = dict(item.get("metadata") or {})
        searchable_fields = [
            str(metadata.get(key, ""))
            for key in (
                "source", "caption", "description", "figure_label", "title",
                "alt_text", "extractor", "source_type",
            )
            if metadata.get(key)
        ]
        searchable_fields.extend(
            str(metadata.get(key, ""))
            for key in ("diagram_index", "image_indices")
            if metadata.get(key) is not None
        )
        searchable_fields.append(\n            "vector diagram candidate"\n            if metadata.get("extractor") == "pymupdf_vector_region"\n            else "original raster image"\n        )\n        passage = " ".join(searchable_fields).strip()
        if not passage:
            continue
        candidates.append({
            "asset_id": asset_id,
            "content": item.get("content", b""),
            "image_format": item.get("image_format", "png"),
            "metadata": metadata,
            "passage": passage,
        })
        corpus.append(_tokens(passage))

    scores = _bm25_scores(corpus, terms)
    results: list[dict[str, Any]] = []
    for item, tokens, score in zip(candidates, corpus, scores):
        matched = terms.intersection(tokens)
        if score <= 0 or not matched:
            continue
        metadata = item["metadata"]
        reference = _source_reference(metadata)
        results.append({
            "asset_id": item["asset_id"],
            "modality": "image",
            "content": item["content"],  # exact original/extracted image bytes
            "image_format": item["image_format"],
            "metadata": metadata,
            "snippet": item["passage"],
            "matched_terms": sorted(matched),
            "score": round(score, 6),
            "source_reference": reference,
            "image_kind": (
                "Vector diagram candidate"
                if metadata.get("extractor") == "pymupdf_vector_region"
                else "Original raster image"
            ),
        })
    results.sort(
        key=lambda result: (
            -result["score"],
            result["source_reference"]["source"].casefold(),
            str(result["asset_id"]),
        )
    )
    return results[:limit]


def retrieve_all(
    registry: dict[str, dict[str, dict[str, Any]]],
    query: str,
    limit_per_type: int = 5,
) -> dict[str, Any]:
    """Run all three independent pipelines and return a unified ranked view.

    Scores are normalized within each modality before cross-modality sorting;
    raw BM25 scores remain available in each result for auditability.
    """
    if limit_per_type < 1:
        raise ValueError("limit_per_type must be at least 1.")
    if not query.strip():
        return {"text": [], "tables": [], "images": [], "combined": []}

    text_results = retrieve_text(registry, query, limit_per_type)
    table_results = retrieve_tables(registry, query, limit_per_type)
    image_results = retrieve_images(registry, query, limit_per_type)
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
