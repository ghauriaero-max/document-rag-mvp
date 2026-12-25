"""Tests for durable-storage configuration behavior."""
from types import SimpleNamespace

from services.persistence import storage_configured


def test_storage_is_not_claimed_without_database_url(monkeypatch):
    from services import persistence

    # Settings is intentionally frozen; replace the module-level settings
    # reference instead of mutating one of its fields.
    monkeypatch.setattr(persistence, "settings", SimpleNamespace(database_url=""))
    assert storage_configured() is False
