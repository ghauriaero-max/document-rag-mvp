"""Tests for durable-storage configuration behavior."""
from services.persistence import storage_configured


def test_storage_is_not_claimed_without_database_url(monkeypatch):
    from services import persistence
    monkeypatch.setattr(persistence.settings, "database_url", "")
    assert storage_configured() is False
