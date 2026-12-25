"""Offline technical-manual retrieval using normalized Okapi BM25.

This module has no Streamlit, database, embedding, or model dependency. It
ranks the text and structured-table assets already loaded in the asset registry.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable


_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?", re.IGNORECASE)
_VOLTAGE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:-\s*)?(?:v\s*dc|vdc)\b",
    re.IGNORECASE,
)
_VOLT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*[- ]?volts?\b", re.IGNORECASE)

# Conservative avionics/communications vocabulary. Expansion is query-time
# only: original stored content and returned evidence are never rewritten.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "uhf": ("ultra high frequency",),
    "ultra high frequency": ("uhf",),
    "vhf": ("very high frequency",),
    "very high frequency": ("vhf",),
    "rf": ("radio frequency",),
    "radio frequency": ("rf",),
    "antenna": ("aerial",),
    "aerial": ("antenna",),
    "dc": ("direct current",),
    "direct current": ("dc",),
    "ac": ("alternating current",),
    "alternating current": ("ac",),
    "power supply": ("power source",),
    "power source": ("power supply",),
}


def _normalize_text(value: str) -> str:
    """Normalize common electrical-unit spellings before tokenization."""
    value = _VOLTAGE_RE.sub(r"\1 v dc", value)
    value = _VOLT_RE.sub(r"\1 v", value)
    # Also normalize compact forms such as 28VDC and 28V.
    value = re.sub(r"\b(\d+(?:\.\d+)?)vdc\b", r"\1 v dc", value, flags=re.IGNORECASE)
    value = re.sub(r"\b(\d+(?:\.\d+)?)v\b", r"\1 v", value, flags=re.IGNORECASE)
    return value.casefold()


def _tokens(value: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_RE.findall(_normalize_text(value))]


def _query_terms(query: str) -> set[str]:
    normalized = _normalize_text(query)
    terms = set(_tokens(query))
    for phrase, expansions in _SYNONYMS.items():
        if phrase in normalized:
            for expansion in expansions:
                terms.update(_tokens(expansion))
    return terms


def _make_snippet(content: str, terms: set[str], width: int = 220) -> str:
    """Return a compact context window around the earliest matching term."""
    lowered = content.casefold()
    positions = [
        lowered.find(term)
        for term in terms
        if term and lowered.find(term) >= 0
    ]
    if not positions:
        return content[:width] + ("…" if len(content) > width else "")
    start = max(0, min(positions) - width // 3)
    end = min(len(content), start + width)
    snippet = content[start:end].strip()
    if start:
        snippet = "…" + snippet
    if end < len(content):
        snippet += "…"
    return snippet


def _table_passages(item: dict[str, Any], content: str, metadata: dict[str, Any]) -> list[str]:
    """Create row-level searchable passages while retaining table headers."""
    table_data = item.get("table_data") or metadata.get("table_data")
    caption = str(metadata.get("caption", "")).strip()
    if isinstance(table_data, list) and table_data:
        headers = [str(cell).strip() for cell in table_data[0]]
        passages: list[str] = []
        for row in table_data[1:] or table_data[:1]:
            values = [str(cell).strip() for cell in row]
            labelled = [
                f"{headers[index]}: {value}"
                if index < len(headers) and headers[index]
                else value
                for index, value in enumerate(values)
                if value
            ]
            passage = " | ".join(part for part in (caption, " | ".join(labelled)) if part)
            if passage:
                passages.append(passage)
        if passages:
            return passages

    # Backward-compatible fallback for older persisted tables without table_data.
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return [content]
    header = lines[0]
    return [
        " | ".join(part for part in (caption, header, line) if part)
        for line in (lines[1:] or lines[:1])
    ]


def _bm25_scores(
    corpus_tokens: list[list[str]],
    query_terms: set[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Calculate Okapi BM25 scores for a tokenized corpus."""
    if not corpus_tokens or not query_terms:
        return [0.0] * len(corpus_tokens)

    document_count = len(corpus_tokens)
    lengths = [len(document) for document in corpus_tokens]
    average_length = sum(lengths) / document_count or 1.0
    document_frequency: dict[str, int] = {}
    for document in corpus_tokens:
        for term in set(document):
            document_frequency[term] = document_frequency.get(term, 0) + 1

    scores: list[float] = []
    for document, document_length in zip(corpus_tokens, lengths):
        frequencies: dict[str, int] = {}
        for term in document:
            frequencies[term] = frequencies.get(term, 0) + 1

        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequency.get(term, 0)
            inverse_document_frequency = math.log(
                1.0 + (document_count - df + 0.5) / (df + 0.5)
            )
            length_normalizer = k1 * (
                1.0 - b + b * document_length / average_length
            )
            score += inverse_document_frequency * (
                frequency * (k1 + 1.0) / (frequency + length_normalizer)
            )
        scores.append(score)
    return scores


def _iter_search_passages(
    registry: dict[str, dict[str, dict[str, Any]]],
) -> Iterable[dict[str, Any]]:
    """Yield text units and table rows as independently ranked passages."""
    for collection, unit_type in (("text", "text"), ("tables", "table")):
        for asset_id, item in registry.get(collection, {}).items():
            content = str(item.get("content", ""))
            if not content.strip():
                continue
            metadata = dict(item.get("metadata") or {})
            if unit_type == "table":
                passages = _table_passages(item, content, metadata)
            else:
                context_fields = [
                    str(metadata.get(key, "")).strip()
                    for key in ("title", "heading", "section", "caption")
                    if metadata.get(key)
                ]
                passages = [" ".join(context_fields + [content])]
            for passage_index, passage in enumerate(passages):
                if passage.strip():
                    yield {
                        "asset_id": asset_id,
                        "unit_type": unit_type,
                        "content": content,
                        "passage": passage,
                        "passage_index": passage_index,
                        "metadata": metadata,
                    }


def search_keyword_assets(
    registry: dict[str, dict[str, dict[str, Any]]],
    query: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Rank matching text assets and table rows with Okapi BM25.

    Query preprocessing normalizes common voltage notation and adds a small,
    curated set of communications/electrical synonyms. Tables are ranked by
    individual rows with their header and caption carried into each passage.
    Results retain the original asset, source metadata, and row-level evidence.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    query_terms = _query_terms(query)
    if not query_terms:
        return []

    passages = list(_iter_search_passages(registry))
    corpus_tokens = [_tokens(item["passage"]) for item in passages]
    scores = _bm25_scores(corpus_tokens, query_terms)

    # Multiple matching rows from one table are consolidated to one result;
    # the best-scoring row supplies the displayed evidence excerpt.
    best_by_asset: dict[tuple[str, str], dict[str, Any]] = {}
    for passage, tokens, score in zip(passages, corpus_tokens, scores):
        matched_terms = query_terms.intersection(tokens)
        if not matched_terms or score <= 0:
            continue
        result = {
            "asset_id": passage["asset_id"],
            "unit_type": passage["unit_type"],
            "content": passage["content"],
            "snippet": _make_snippet(passage["passage"], matched_terms),
            "metadata": dict(passage["metadata"]),
            "matched_terms": sorted(matched_terms),
            "score": round(score, 6),
        }
        if passage["unit_type"] == "table":
            result["table_row_index"] = passage["passage_index"]
            result["matched_row"] = passage["passage"]
        key = (passage["unit_type"], passage["asset_id"])
        previous = best_by_asset.get(key)
        if previous is None or (
            result["score"], len(result["matched_terms"])
        ) > (
            previous["score"], len(previous["matched_terms"])
        ):
            best_by_asset[key] = result

    results = list(best_by_asset.values())
    results.sort(
        key=lambda result: (
            -result["score"],
            -len(result["matched_terms"]),
            str(result["metadata"].get("source", "")).casefold(),
            str(result["asset_id"]),
        )
    )
    return results[:limit]
