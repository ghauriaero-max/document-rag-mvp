"""Durable SQL storage for extracted text, tables, and original image assets.

Configure DATABASE_URL with a managed PostgreSQL connection string. No local-disk
fallback is used because Streamlit Cloud filesystems are ephemeral.
"""
from __future__ import annotations

import json
from typing import Any

from sqlalchemy import LargeBinary, String, Text, create_engine, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from config import settings


class Base(DeclarativeBase):
    pass


class StoredAsset(Base):
    __tablename__ = "m2ai_assets"

    asset_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    collection: Mapped[str] = mapped_column(String(16), primary_key=True)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False)
    text_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    binary_content: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    image_format: Mapped[str | None] = mapped_column(String(16), nullable=True)


_engine = None
_session_factory = None


def storage_configured() -> bool:
    return bool(settings.database_url)


def _sessions():
    global _engine, _session_factory
    if not settings.database_url:
        raise RuntimeError(
            "Persistent storage is not configured. Add DATABASE_URL for a managed PostgreSQL database."
        )
    if _session_factory is None:
        _engine = create_engine(settings.database_url, pool_pre_ping=True, pool_recycle=1800)
        _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)
        Base.metadata.create_all(_engine)
    return _session_factory


def save_asset(
    collection: str,
    asset_id: str,
    metadata: dict[str, Any],
    *,
    text_content: str | None = None,
    binary_content: bytes | None = None,
    image_format: str | None = None,
) -> None:
    """Insert or update one asset record; safe to retry for the same asset ID."""
    if collection not in {"text", "tables", "images", "documents", "indexes", "processing"}:
        raise ValueError("Unknown asset collection.")
    factory = _sessions()
    record = StoredAsset(
        asset_id=asset_id,
        collection=collection,
        metadata_json=json.dumps(metadata, ensure_ascii=False, default=str),
        text_content=text_content,
        binary_content=binary_content,
        image_format=image_format,
    )
    with factory() as session:
        session.merge(record)
        session.commit()


def save_registry_items(collection: str, items: list[dict[str, Any]]) -> None:
    """Persist a collection of extracted assets in one database transaction."""
    if collection not in {"text", "tables", "images"}:
        raise ValueError("Unknown registry collection.")
    if not items:
        return
    values = []
    for item in items:
        metadata = dict(item.get("metadata", {}))
        if collection == "tables" and item.get("table_data") is not None:
            metadata["table_data"] = item["table_data"]
        values.append({
            "asset_id": item["asset_id"],
            "collection": collection,
            "metadata_json": json.dumps(metadata, ensure_ascii=False, default=str),
            "text_content": item.get("content") if collection in {"text", "tables"} else None,
            "binary_content": item.get("content") if collection == "images" else None,
            "image_format": item.get("image_format"),
        })
    factory = _sessions()
    with factory() as session:
        # Keep each multi-row statement comfortably below PostgreSQL's bind limit.
        for offset in range(0, len(values), 250):
            statement = pg_insert(StoredAsset).values(values[offset:offset + 250])
            statement = statement.on_conflict_do_update(
                index_elements=[StoredAsset.asset_id, StoredAsset.collection],
                set_={
                    "metadata_json": statement.excluded.metadata_json,
                    "text_content": statement.excluded.text_content,
                    "binary_content": statement.excluded.binary_content,
                    "image_format": statement.excluded.image_format,
                },
            )
            session.execute(statement)
        session.commit()


def save_registry_item(collection: str, item: dict[str, Any]) -> None:
    """Backward-compatible single-item persistence wrapper."""
    save_registry_items(collection, [item])


def mark_document_processed(document_id: str, metadata: dict[str, Any]) -> None:
    """Persist a completion marker only after all extracted assets are committed."""
    save_asset("processing", document_id, {**metadata, "status": "complete"})


def is_document_processed(document_id: str) -> bool:
    """Return whether this exact document content hash has completed ingestion."""
    factory = _sessions()
    with factory() as session:
        row = session.get(StoredAsset, {"asset_id": document_id, "collection": "processing"})
    if row is None:
        return False
    return json.loads(row.metadata_json or "{}").get("status") == "complete"


def count_assets() -> dict[str, int]:
    """Return durable record counts for the three collections."""
    factory = _sessions()
    from sqlalchemy import func
    with factory() as session:
        rows = session.query(StoredAsset.collection, func.count()).group_by(StoredAsset.collection).all()
    counts = {"text": 0, "tables": 0, "images": 0}
    counts.update({name: int(count) for name, count in rows})
    return counts


def storage_health() -> tuple[bool, str]:
    """Check database connectivity and ensure the asset table exists."""
    try:
        factory = _sessions()
        with factory() as session:
            session.execute(select(StoredAsset.asset_id).limit(1))
        return True, "Connected to persistent PostgreSQL storage."
    except Exception as exc:
        return False, f"Persistent storage unavailable: {exc}"


def load_registry_items() -> dict[str, dict[str, dict[str, Any]]]:
    """Load durable text, table, and original image assets from PostgreSQL."""
    factory = _sessions()
    restored = {"text": {}, "tables": {}, "images": {}}
    with factory() as session:
        rows = session.scalars(select(StoredAsset)).all()

    for row in rows:
        if row.collection not in restored:
            continue
        metadata = json.loads(row.metadata_json or "{}")
        item: dict[str, Any] = {
            "asset_id": row.asset_id,
            "metadata": metadata,
        }
        if row.collection in {"text", "tables"}:
            item["content"] = row.text_content or ""
        if row.collection == "tables":
            item["table_data"] = metadata.get("table_data")
        if row.collection == "images":
            item["content"] = row.binary_content or b""
            item["image_format"] = row.image_format or "png"
        restored[row.collection][row.asset_id] = item
    return restored



def save_source_document(filename: str, content: bytes) -> str:
    """Persist the exact uploaded PDF/DOCX bytes with a stable content hash."""
    from hashlib import sha256

    asset_id = sha256(content).hexdigest()
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    save_asset(
        "documents",
        asset_id,
        {
            "source": filename,
            "filename": filename,
            "file_type": suffix,
            "size_bytes": len(content),
            "sha256": asset_id,
        },
        binary_content=content,
        image_format=suffix,
    )
    return asset_id


def load_source_documents() -> dict[str, dict[str, Any]]:
    """Load original uploaded PDF/DOCX files for listing and download."""
    factory = _sessions()
    with factory() as session:
        rows = session.scalars(
            select(StoredAsset).where(StoredAsset.collection == "documents")
        ).all()

    documents: dict[str, dict[str, Any]] = {}
    for row in rows:
        metadata = json.loads(row.metadata_json or "{}")
        documents[row.asset_id] = {
            "asset_id": row.asset_id,
            "metadata": metadata,
            "content": row.binary_content or b"",
        }
    return documents


def save_vector_index_blob(index_name: str, content: bytes, metadata: dict[str, Any]) -> None:
    """Persist a serialized FAISS index as a PostgreSQL binary asset."""
    save_asset("indexes", index_name, metadata, binary_content=content, image_format="zip")


def load_vector_index_blob(index_name: str = "default") -> dict[str, Any] | None:
    """Retrieve a persisted FAISS index and its metadata."""
    factory = _sessions()
    with factory() as session:
        row = session.get(StoredAsset, {"asset_id": index_name, "collection": "indexes"})
    if row is None or row.binary_content is None:
        return None
    return {"content": row.binary_content, "metadata": json.loads(row.metadata_json or "{}")}
