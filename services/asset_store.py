"""Independent session registries for text, table, and original image assets.

The registry API deliberately separates asset types so a durable database/object-store
adapter can replace the current Streamlit-session backend without changing ingestion.
"""
from __future__ import annotations

from hashlib import sha256
from typing import Any

from services.extraction import ExtractedUnit
from services.image_extraction import ExtractedImage

REGISTRY_KEY = "rag_asset_registry"


def empty_registry() -> dict[str, dict[str, dict[str, Any]]]:
    return {"text": {}, "tables": {}, "images": {}}


def get_registry(state: Any) -> dict[str, dict[str, dict[str, Any]]]:
    """Return the three independent asset collections from a session-like mapping."""
    registry = state.setdefault(REGISTRY_KEY, empty_registry())
    for collection in ("text", "tables", "images"):
        registry.setdefault(collection, {})
    return registry


def _unit_key(unit: ExtractedUnit) -> str:
    source = str(unit.metadata.get("source", "unknown"))
    location = unit.metadata.get("page", unit.metadata.get("paragraph_index", "na"))
    index = unit.metadata.get("table_index", unit.metadata.get("chunk_index", "na"))
    digest = sha256(unit.content.encode("utf-8")).hexdigest()
    return sha256(f"{source}|{unit.unit_type}|{location}|{index}|{digest}".encode()).hexdigest()


def register_units(state: Any, units: list[ExtractedUnit]) -> dict[str, int]:
    """Register text and structured tables independently, skipping duplicate records."""
    registry = get_registry(state)
    added = {"text": 0, "tables": 0}
    for unit in units:
        if unit.unit_type not in {"text", "table"} or not unit.content.strip():
            continue
        collection = "tables" if unit.unit_type == "table" else "text"
        key = _unit_key(unit)
        if key in registry[collection]:
            continue
        registry[collection][key] = {
            "asset_id": key,
            "content": unit.content,
            "table_data": unit.table_data if collection == "tables" else None,
            "metadata": dict(unit.metadata),
        }
        added[collection] += 1
    return added


def register_images(state: Any, images: list[ExtractedImage]) -> int:
    """Register original image bytes and source metadata in their own collection."""
    registry = get_registry(state)
    added = 0
    for asset in images:
        digest = asset.metadata.get("sha256") or sha256(asset.content).hexdigest()
        if digest in registry["images"]:
            continue
        registry["images"][digest] = {
            "asset_id": digest,
            "content": asset.content,
            "image_format": asset.image_format,
            "metadata": dict(asset.metadata),
        }
        added += 1
    return added


def registry_counts(state: Any) -> dict[str, int]:
    """Return counts without exposing asset contents."""
    registry = get_registry(state)
    return {name: len(registry[name]) for name in ("text", "tables", "images")}
