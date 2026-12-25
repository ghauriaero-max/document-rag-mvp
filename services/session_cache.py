"""Per-session caches for expensive workspace restoration operations.

The cache is deliberately scoped to Streamlit's session state rather than shared
across users. Durable PostgreSQL data remains the source of truth and is refreshed
periodically, while successful writes update the session cache immediately.
"""
from __future__ import annotations

from time import monotonic
from typing import Any

from config import settings
from services.asset_store import get_registry
from services import persistence

ASSET_CACHE_TTL_SECONDS = 90
SOURCE_CACHE_TTL_SECONDS = 90
HEALTH_CACHE_TTL_SECONDS = 30
FAISS_RETRY_SECONDS = 60


def _is_fresh(state: Any, timestamp_key: str, ttl_seconds: int) -> bool:
    checked_at = state.get(timestamp_key)
    return checked_at is not None and monotonic() - checked_at < ttl_seconds


def get_storage_health(state: Any, *, force_refresh: bool = False) -> tuple[bool, str]:
    """Reuse a recent connection check instead of pinging PostgreSQL on each rerun."""
    if not persistence.storage_configured():
        return False, "Persistent storage is not configured."

    if not force_refresh and _is_fresh(
        state, "rag_storage_health_checked_at", HEALTH_CACHE_TTL_SECONDS
    ):
        cached = state.get("rag_storage_health")
        if cached is not None:
            return cached

    result = persistence.storage_health()
    state["rag_storage_health"] = result
    state["rag_storage_health_checked_at"] = monotonic()
    return result


def restore_workspace(
    state: Any,
    *,
    include_source_documents: bool = False,
    force_refresh: bool = False,
) -> dict[str, int | bool]:
    """Restore durable assets once per session and optionally restore source files.

    The asset registry is shared by Chat, Keyword Search, Multimodal Retrieval,
    and Document Workspace. A single successful load therefore serves all four
    sections. Source-file bytes are fetched only by Document Workspace.
    """
    summary: dict[str, int | bool] = {
        "assets_restored": False,
        "source_documents_restored": False,
        "asset_count": 0,
        "source_document_count": 0,
    }
    if not persistence.storage_configured():
        return summary

    registry = get_registry(state)
    if force_refresh or not _is_fresh(
        state, "rag_assets_restored_at", ASSET_CACHE_TTL_SECONDS
    ):
        durable = persistence.load_registry_items()
        for collection in ("text", "tables", "images"):
            # Durable values refresh existing records; session-only records are
            # retained if a prior persistence attempt failed.
            registry[collection].update(durable.get(collection, {}))

        from services.image_extraction import ExtractedImage

        image_assets = state.setdefault("rag_image_assets", {})
        for asset_id, item in durable.get("images", {}).items():
            image_assets[asset_id] = ExtractedImage(
                content=item.get("content", b""),
                image_format=item.get("image_format", "png"),
                metadata=item.get("metadata", {}),
            )

        state["rag_assets_restored"] = True
        state["rag_assets_restored_at"] = monotonic()
        summary["assets_restored"] = True

    summary["asset_count"] = sum(len(registry[name]) for name in ("text", "tables", "images"))

    if include_source_documents:
        if force_refresh or not _is_fresh(
            state, "rag_source_documents_restored_at", SOURCE_CACHE_TTL_SECONDS
        ):
            durable_documents = persistence.load_source_documents()
            source_documents = state.setdefault("rag_source_documents", {})
            source_documents.update(durable_documents)
            state["rag_source_documents_restored_at"] = monotonic()
            summary["source_documents_restored"] = True

        summary["source_document_count"] = len(
            state.get("rag_source_documents", {})
        )

    return summary


def restore_faiss_index(state: Any, *, force_refresh: bool = False) -> bool:
    """Restore FAISS at most once per retry window and reuse it across sections."""
    if state.get("rag_vector_store") is not None:
        return True
    if not persistence.storage_configured() or not settings.openai_api_key:
        return False

    now = monotonic()
    attempted_at = state.get("rag_faiss_restore_attempted_at")
    if (
        not force_refresh
        and attempted_at is not None
        and now - attempted_at < FAISS_RETRY_SECONDS
    ):
        return False

    state["rag_faiss_restore_attempted_at"] = now
    try:
        from services.indexing import load_faiss_index

        restored = load_faiss_index()
        if restored is None:
            state.pop("rag_faiss_restore_error", None)
            return False

        state["rag_vector_store"] = restored
        state["rag_index_persisted"] = True
        state["rag_indexed_chunk_count"] = len(restored.docstore._dict)
        state.pop("rag_faiss_restore_error", None)
        return True
    except Exception as exc:
        state["rag_faiss_restore_error"] = f"{type(exc).__name__}: {exc}"
        return False


def mark_workspace_cache_fresh(
    state: Any,
    *,
    assets: bool = False,
    source_documents: bool = False,
    index: bool = False,
) -> None:
    """Mark in-session data as current immediately after a successful write."""
    now = monotonic()
    if assets:
        state["rag_assets_restored"] = True
        state["rag_assets_restored_at"] = now
    if source_documents:
        state["rag_source_documents_restored_at"] = now
    if index:
        state["rag_faiss_restore_attempted_at"] = now
        state.pop("rag_faiss_restore_error", None)
