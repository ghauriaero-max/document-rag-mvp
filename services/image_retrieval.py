"""Pluggable image retrieval backends.

The default implementation is local lexical retrieval. The protocols and
semantic adapter define the integration seam for a future image/text encoder
and vector index. No external API, credentials, or model downloads are needed
for the current lexical backend.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

from services.keyword_search import _bm25_scores, _query_terms, _tokens


@dataclass(frozen=True)
class ImageMatch:
    asset_id: str
    score: float
    matched_terms: tuple[str, ...] = ()


@runtime_checkable
class ImageEmbeddingProvider(Protocol):
    """Multimodal encoder: text queries and image bytes share one vector space."""

    def embed_text(self, text: str) -> Sequence[float]: ...

    def embed_image(self, image_bytes: bytes, image_format: str) -> Sequence[float]: ...


@runtime_checkable
class ImageVectorIndex(Protocol):
    """Vector index contract; implementations may be in-memory, FAISS, or Neon-backed."""

    def upsert(self, asset_id: str, vector: Sequence[float], metadata: dict[str, Any]) -> None: ...

    def search(self, vector: Sequence[float], limit: int) -> list[ImageMatch]: ...


class ImageRetriever(Protocol):
    """Stable interface consumed by the unified multimodal retrieval pipeline."""

    backend_name: str

    def retrieve(
        self,
        image_assets: dict[str, dict[str, Any]],
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]: ...


# Conversational words should not dominate a technical image search. These
# stopwords are image-query-only and do not change text/table retrieval.
_IMAGE_QUERY_STOPWORDS = {
    "a", "an", "and", "can", "could", "display", "find", "for", "from",
    "give", "is", "me", "of", "please", "show", "the", "this", "to", "what",
    "where", "which", "with",
}

# Conservative expansions for common engineering-manual figure terminology.
# Expansion is applied only to image search, not to stored metadata or answers.
_IMAGE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "connector": ("plug", "socket", "receptacle", "connector assembly"),
    "interface": ("pinout", "pin configuration", "contact arrangement"),
    "connector interface": (
        "connector face", "mating face", "connector layout",
        "pin configuration", "contact arrangement", "connector pinout",
    ),
    "pinout": ("pin assignment", "contact arrangement", "pin configuration"),
    "wiring": ("interconnection", "cable connection", "electrical connection"),
}


def _image_query_terms(query: str) -> tuple[set[str], set[str]]:
    """Return core query terms and a small set of domain-specific expansions."""
    # Keep literal user concepts separate from synonym expansion. These
    # core terms are the relevance gate; synonyms only broaden BM25 ranking.
    core_terms = {
        term for term in _tokens(query)
        if term not in _IMAGE_QUERY_STOPWORDS and term.strip()
    }
    normalized = " ".join(_tokens(query))
    expanded = set(core_terms)
    for phrase, synonyms in _IMAGE_SYNONYMS.items():
        phrase_tokens = " ".join(_tokens(phrase))
        if phrase_tokens and re.search(
            rf"(?<![a-z0-9]){re.escape(phrase_tokens)}(?![a-z0-9])",
            normalized,
        ):
            for synonym in synonyms:
                expanded.update(_tokens(synonym))
    # A connector query often uses "interface" while a manual labels the
    # drawing as a pinout or mating-face view.
    if "connector" in core_terms and "interface" in core_terms:
        expanded.update(_tokens("connector front view mating face connector pinout"))
    return core_terms, expanded


def _metadata_text(value: Any) -> str:
    """Flatten searchable metadata values without exposing binary fields."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return " ".join(_metadata_text(item) for item in value)
    if isinstance(value, dict):
        return " ".join(_metadata_text(item) for item in value.values())
    return str(value)


_SEARCHABLE_IMAGE_FIELDS = (
    "source", "caption", "description", "visual_summary", "figure_label",
    "figure_title", "figure_caption", "title", "alt_text", "keywords",
    "labels", "ocr_text", "nearby_text", "surrounding_text", "context_text",
    "section", "heading", "document_title", "extractor", "source_type",
)


def _image_search_text(metadata: dict[str, Any]) -> str:
    """Build searchable text from image descriptions and document context."""
    parts = [
        _metadata_text(metadata.get(key, ""))
        for key in _SEARCHABLE_IMAGE_FIELDS
        if metadata.get(key) is not None
    ]
    parts.extend(
        _metadata_text(metadata.get(key, ""))
        for key in ("diagram_index", "image_indices")
        if metadata.get(key) is not None
    )
    parts.append(
        "vector diagram candidate"
        if metadata.get("extractor") == "pymupdf_vector_region"
        else "original raster image"
    )
    return " ".join(part for part in parts if part).strip()


def _primary_image_text(metadata: dict[str, Any]) -> str:
    """High-signal fields that describe the figure itself, not nearby page prose."""
    return " ".join(
        _metadata_text(metadata.get(key, ""))
        for key in (
            "description", "visual_summary", "caption", "figure_label",
            "figure_title", "figure_caption", "title", "alt_text",
            "keywords", "labels", "ocr_text",
        )
        if metadata.get(key) is not None
    )


# A specific query must be supported by the figure's own description/caption/OCR.
# Nearby page prose is deliberately excluded: it often describes adjacent text,
# tables, or other figures and was the source of false-positive image matches.
_IMAGE_INTENT_ALIASES: dict[str, tuple[tuple[str, ...], ...]] = {
    "connector": (("connector",), ("plug",), ("socket",), ("receptacle",)),
    "interface": (
        ("interface",), ("mating", "face"), ("connector", "face"),
        ("pinout",), ("pin", "configuration"), ("pin", "arrangement"),
        ("contact", "arrangement"), ("contact", "layout"),
    ),
    "pinout": (
        ("pinout",), ("pin", "assignment"), ("pin", "configuration"),
        ("pin", "layout"), ("contact", "arrangement"),
        ("contact", "layout"), ("terminal", "assignment"),
    ),
    "sc4400": (("sc4400",), ("streamcaster", "4400")),
    "sc4200": (("sc4200",), ("streamcaster", "4200")),
    "sc3822": (("sc3822",), ("streamcaster", "3822")),
    "sc3500": (("sc3500",), ("streamcaster", "3500")),
    "sc3800": (("sc3800",), ("streamcaster", "3800")),
    "enclosure": (("enclosure",), ("ruggedized", "enclosure"), ("radio", "front", "panel")),
    "mechanical": (("mechanical",), ("mounting", "pattern"), ("enclosure", "drawing")),
    "dimensions": (("dimensions",), ("mechanical", "drawing"), ("mounting", "pattern")),
    "network": (("network",), ("networking",), ("network", "topology"), ("routing", "path"), ("node", "link")),
    "topology": (("topology",), ("network", "topology")),
    "routing": (("routing",), ("routing", "path"), ("network", "path")),
    "spectrum": (("spectrum",), ("spectrum", "scan")),
    "diagnostics": (("diagnostics",), ("node", "diagnostics")),
    "map": (("map",), ("map", "overlay")),
    "backbone": (("backbone",), ("lan", "backbone"), ("wan", "backbone")),
}


def _query_requirements_met(core_terms: set[str], primary_text: str) -> bool:
    """Apply strict gates to pinouts/interfaces and a coverage threshold otherwise."""
    primary_tokens = set(_tokens(primary_text))
    if not core_terms or not primary_tokens:
        return False

    def has_alias(term: str) -> bool:
        aliases = _IMAGE_INTENT_ALIASES.get(term, ())
        return term in primary_tokens or any(
            set(alias).issubset(primary_tokens) for alias in aliases
        )

    # Pinout requests are high precision: the figure itself must identify the
    # pin arrangement, and every requested model/port qualifier must be present.
    pinout_request = bool(
        core_terms.intersection({"pinout", "pinouts"})
        or {"pin", "assignment"}.issubset(core_terms)
        or {"terminal", "assignment"}.issubset(core_terms)
    )
    if pinout_request:
        required_terms = core_terms - {
            "pinout", "pinouts", "pin", "assignment", "terminal"
        }
        if not all(
            term in primary_tokens or has_alias(term)
            for term in required_terms
        ):
            return False
        return has_alias("pinout")

    # Connector-interface wording is also a specific visual intent.
    if {"connector", "interface"}.issubset(core_terms):
        return has_alias("connector") and has_alias("interface")

    # For other image questions, require meaningful coverage from the figure's
    # own caption/description. Numeric values and secondary qualifiers may be
    # present in nearby text or a table, so requiring every query token would
    # incorrectly suppress an otherwise clearly matching figure.
    matched = {
        term for term in core_terms
        if term in primary_tokens or has_alias(term)
    }
    minimum_matches = min(2, len(core_terms))
    return len(matched) >= minimum_matches


def is_pinout_query(query: str) -> bool:
    """Identify pinout/terminal-assignment requests that should return one best figure."""
    tokens = set(_tokens(query))
    return bool(
        tokens.intersection({"pinout", "pinouts"})
        or {"pin", "assignment"}.issubset(tokens)
        or {"terminal", "assignment"}.issubset(tokens)
    )


def _source_reference(metadata: dict[str, Any]) -> dict[str, Any]:
    source = metadata.get("source") or metadata.get("filename") or "Unknown source"
    if metadata.get("page") is not None:
        location: Any = metadata["page"]
        label = f"Page {location}"
    elif metadata.get("pages"):
        location = sorted({int(page) for page in metadata["pages"]})
        label = "Pages " + ", ".join(str(page) for page in location)
    elif metadata.get("image_indices"):
        location = metadata["image_indices"]
        label = "Image index " + ", ".join(str(index) for index in location)
    elif metadata.get("diagram_index") is not None:
        location = metadata["diagram_index"]
        label = f"Diagram candidate {location}"
    else:
        location = None
        label = "Location not available"
    return {
        "source": str(source),
        "location": location,
        "location_label": label,
        "citation": f"{source} · {label}",
    }


def _image_result(
    asset_id: str,
    item: dict[str, Any],
    score: float,
    backend: str,
    matched_terms: Sequence[str] = (),
) -> dict[str, Any]:
    metadata = dict(item.get("metadata") or {})
    snippet = " ".join(
        _metadata_text(metadata.get(key, ""))
        for key in (
            "caption", "description", "visual_summary", "figure_label",
            "figure_title", "figure_caption", "title", "keywords",
            "nearby_text", "surrounding_text", "context_text",
        )
        if metadata.get(key) is not None
    ).strip()
    return {
        "asset_id": asset_id,
        "modality": "image",
        "content": item.get("content", b""),
        "image_format": item.get("image_format", "png"),
        "metadata": metadata,
        "snippet": snippet[:1800],
        "matched_terms": sorted(set(matched_terms)),
        "score": round(float(score), 6),
        "source_reference": _source_reference(metadata),
        "image_kind": (
            "Vector diagram candidate"
            if metadata.get("extractor") == "pymupdf_vector_region"
            else "Original raster image"
        ),
        "retrieval_backend": backend,
    }


class LexicalImageRetriever:
    """BM25 search over figure-level descriptions, captions, labels, and OCR."""

    backend_name = "lexical_bm25"

    def retrieve(
        self,
        image_assets: dict[str, dict[str, Any]],
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        if not query.strip():
            return []

        core_terms, query_terms = _image_query_terms(query)
        if not query_terms:
            return []

        candidates: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        corpus: list[list[str]] = []
        for asset_id, item in image_assets.items():
            metadata = dict(item.get("metadata") or {})
            # Rank against text that identifies the image itself. Do not allow
            # nearby page prose, section headings, or source names to make an
            # unrelated image look relevant to a specific pinout request.
            primary_text = _primary_image_text(metadata)
            if not primary_text or not _query_requirements_met(core_terms, primary_text):
                continue
            candidates.append((asset_id, item, metadata))
            corpus.append(_tokens(primary_text))

        scores = _bm25_scores(corpus, query_terms)
        ranked: list[dict[str, Any]] = []
        for (asset_id, item, metadata), tokens, score in zip(candidates, corpus, scores):
            matched = query_terms.intersection(tokens)
            if not matched or score <= 0:
                continue

            result = _image_result(
                asset_id, item, score, self.backend_name, sorted(matched)
            )
            ranked.append(result)

        ranked.sort(
            key=lambda result: (
                -result["score"],
                result["source_reference"]["source"].casefold(),
                str(result["asset_id"]),
            )
        )
        return ranked[:limit]


class SemanticImageRetriever:
    """Semantic retrieval adapter, activated only when encoder and vector index exist.

    Image vectors are created with index_assets() during ingestion/reindexing.
    Query text is embedded into the same multimodal vector space. The returned
    records keep the original image bytes from the asset registry.
    """

    backend_name = "semantic_vector"

    def __init__(self, encoder: ImageEmbeddingProvider, index: ImageVectorIndex):
        self.encoder = encoder
        self.index = index

    def index_assets(self, image_assets: dict[str, dict[str, Any]]) -> int:
        indexed = 0
        for asset_id, item in image_assets.items():
            content = item.get("content", b"")
            if not content:
                continue
            vector = self.encoder.embed_image(
                content, str(item.get("image_format", "png"))
            )
            self.index.upsert(
                asset_id,
                vector,
                dict(item.get("metadata") or {}),
            )
            indexed += 1
        return indexed

    def retrieve(
        self,
        image_assets: dict[str, dict[str, Any]],
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        if not query.strip():
            return []
        query_vector = self.encoder.embed_text(query)
        matches = self.index.search(query_vector, limit)
        results: list[dict[str, Any]] = []
        for match in matches:
            item = image_assets.get(match.asset_id)
            if item is None:
                continue
            results.append(
                _image_result(
                    match.asset_id,
                    item,
                    match.score,
                    self.backend_name,
                    match.matched_terms,
                )
            )
        return results


def get_image_retriever(
    backend: str = "lexical",
    *,
    encoder: ImageEmbeddingProvider | None = None,
    index: ImageVectorIndex | None = None,
) -> ImageRetriever:
    """Construct a configured backend; lexical remains the safe default."""
    normalized = backend.strip().lower()
    if normalized in {"lexical", "bm25", "lexical_bm25"}:
        return LexicalImageRetriever()
    if normalized in {"semantic", "vector", "semantic_vector"}:
        if encoder is None or index is None:
            raise ValueError(
                "Semantic image retrieval requires an image/text encoder and vector index. "
                "Configure these after model billing and provider selection are resolved."
            )
        return SemanticImageRetriever(encoder, index)
    raise ValueError(f"Unsupported image retrieval backend: {backend}")
