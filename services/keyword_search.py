"""Offline lexical search over extracted text and structured table assets.

This module has no Streamlit, database, or model dependency. It searches the
already-loaded asset registry, so it works without OpenAI billing or FAISS.
"""
from __future__ import annotations

import re
from typing import Any


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*")


def _tokens(value: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_RE.findall(value)]


def _make_snippet(content: str, terms: set[str], width: int = 220) -> str:
    """Return a compact context window around the earliest matching term."""
    lowered = content.casefold()
    positions = [lowered.find(term) for term in terms if term and lowered.find(term) >= 0]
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


def search_keyword_assets(
    registry: dict[str, dict[str, dict[str, Any]]],
    query: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Rank matching text and table assets using local lexical relevance.

    Results include original source metadata and a short matching excerpt.
    No embeddings, API calls, or database writes are performed.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    query_terms = _tokens(query)
    if not query_terms:
        return []

    unique_terms = set(query_terms)
    phrase = " ".join(query.casefold().split())
    results: list[dict[str, Any]] = []

    for collection, unit_type in (("text", "text"), ("tables", "table")):
        for asset_id, item in registry.get(collection, {}).items():
            content = str(item.get("content", ""))
            metadata = item.get("metadata") or {}
            searchable = " ".join(
                [content, str(metadata.get("caption", "")), str(metadata.get("source", ""))]
            )
            searchable_lower = searchable.casefold()
            tokens = _tokens(searchable)
            token_counts: dict[str, int] = {}
            for token in tokens:
                token_counts[token] = token_counts.get(token, 0) + 1

            matched = unique_terms.intersection(token_counts)
            if not matched:
                continue

            coverage = len(matched) / len(unique_terms)
            phrase_match = bool(phrase and phrase in searchable_lower)
            frequency = sum(token_counts[term] for term in matched)
            # Coverage dominates; phrase and frequency break ties.
            score = (coverage * 100.0) + (25.0 if phrase_match else 0.0) + min(frequency, 20) * 0.5
            results.append(
                {
                    "asset_id": asset_id,
                    "unit_type": unit_type,
                    "content": content,
                    "snippet": _make_snippet(content, matched),
                    "metadata": dict(metadata),
                    "matched_terms": sorted(matched),
                    "score": round(score, 2),
                }
            )

    results.sort(
        key=lambda result: (
            -result["score"],
            str(result["metadata"].get("source", "")).casefold(),
            str(result["asset_id"]),
        )
    )
    return results[:limit]
