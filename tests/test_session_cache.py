"""Tests for session-scoped workspace restoration and navigation caches."""
from types import SimpleNamespace

from services import persistence
from services import session_cache


def test_registry_and_source_documents_are_loaded_once_per_session(monkeypatch):
    calls = {"assets": 0, "documents": 0}
    monkeypatch.setattr(persistence, "storage_configured", lambda: True)

    def load_assets():
        calls["assets"] += 1
        return {
            "text": {"text-1": {"asset_id": "text-1", "content": "manual", "metadata": {}}},
            "tables": {},
            "images": {},
        }

    def load_documents():
        calls["documents"] += 1
        return {"doc-1": {"asset_id": "doc-1", "content": b"pdf", "metadata": {}}}

    monkeypatch.setattr(persistence, "load_registry_items", load_assets)
    monkeypatch.setattr(persistence, "load_source_documents", load_documents)
    state = {}

    first = session_cache.restore_workspace(state)
    second = session_cache.restore_workspace(state, include_source_documents=True)
    third = session_cache.restore_workspace(state, include_source_documents=True)

    assert first["assets_restored"] is True
    assert second["assets_restored"] is False
    assert second["source_documents_restored"] is True
    assert third["source_documents_restored"] is False
    assert calls == {"assets": 1, "documents": 1}
    assert state["rag_asset_registry"]["text"]["text-1"]["content"] == "manual"
    assert state["rag_source_documents"]["doc-1"]["content"] == b"pdf"


def test_force_refresh_reloads_durable_assets(monkeypatch):
    calls = {"count": 0}
    monkeypatch.setattr(persistence, "storage_configured", lambda: True)

    def load_assets():
        calls["count"] += 1
        return {"text": {f"text-{calls['count']}": {"content": str(calls["count"])}},
                "tables": {}, "images": {}}

    monkeypatch.setattr(persistence, "load_registry_items", load_assets)
    state = {}

    session_cache.restore_workspace(state)
    session_cache.restore_workspace(state)
    session_cache.restore_workspace(state, force_refresh=True)

    assert calls["count"] == 2
    assert "text-2" in state["rag_asset_registry"]["text"]


def test_storage_health_is_cached_for_the_session(monkeypatch):
    calls = {"count": 0}
    monkeypatch.setattr(persistence, "storage_configured", lambda: True)

    def health():
        calls["count"] += 1
        return True, "connected"

    monkeypatch.setattr(persistence, "storage_health", health)
    state = {}

    assert session_cache.get_storage_health(state) == (True, "connected")
    assert session_cache.get_storage_health(state) == (True, "connected")
    assert calls["count"] == 1


def test_missing_faiss_index_is_not_reloaded_on_every_rerun(monkeypatch):
    calls = {"count": 0}
    monkeypatch.setattr(persistence, "storage_configured", lambda: True)
    monkeypatch.setattr(
        session_cache, "settings", SimpleNamespace(openai_api_key="test-key")
    )

    from services import indexing

    def no_index():
        calls["count"] += 1
        return None

    monkeypatch.setattr(indexing, "load_faiss_index", no_index)
    state = {}

    assert session_cache.restore_faiss_index(state) is False
    assert session_cache.restore_faiss_index(state) is False
    assert calls["count"] == 1
