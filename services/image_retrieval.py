"""Pluggable image retrieval backends.

The default implementation is local lexical retrieval. The protocols and
semantic adapter define the integration seam for a future image/text encoder
and vector index. No external API, credentials, or model downloads are needed
for the current lexical backend.
"""
from __future__ import annotations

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
    return {
        "asset_id": asset_id,
        "modality": "image",
        "content": item.get("content", b""),
        "image_format": item.get("image_format", "png"),
        "metadata": metadata,
        "snippet": " ".join(
            str(metadata.get(key, ""))
            for key in ("caption", "description", "figure_label", "title", "alt_text")
            if metadata.get(key)
        ),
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
    """API-free BM25 search over captions, labels, and source metadata."""

    backend_name = "lexical_bm25"

    def retrieve(
        self,
        image_assets: dict[str, dict[str, Any]],
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        terms = _query_terms(query)
        if not terms:
            return []

        candidates: list[tuple[str, dict[str, Any]]] = []
        corpus: list[list[str]] = []
        for asset_id, item in image_assets.items():
            metadata = dict(item.get("metadata") or {})
            fields = [
                str(metadata.get(key, ""))
                for key in (
                    "source", "caption", "description", "figure_label", "title",
                    "alt_text", "extractor", "source_type",
                )
                if metadata.get(key)
            ]
            fields.extend(
                str(metadata.get(key, ""))
                for key in ("diagram_index", "image_indices")
                if metadata.get(key) is not None
            )
            fields.append(
                "vector diagram candidate"
                if metadata.get("extractor") == "pymupdf_vector_region"
                else "original raster image"
            )
            text = " ".join(fields).strip()
            if text:
                candidates.append((asset_id, item))
                corpus.append(_tokens(text))

        scores = _bm25_scores(corpus, terms)
        ranked: list[dict[str, Any]] = []
        for (asset_id, item), tokens, score in zip(candidates, corpus, scores):
            matched = terms.intersection(tokens)
            if score > 0 and matched:
                result = _image_result(
                    asset_id, item, score, self.backend_name, sorted(matched)
                )
                result["snippet"] = " ".join(
                    str((item.get("metadata") or {}).get(key, ""))
                    for key in ("source", "caption", "description", "figure_label", "title")
                    if (item.get("metadata") or {}).get(key)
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
