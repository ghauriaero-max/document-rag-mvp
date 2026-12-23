"""Demo authentication backed by Streamlit Secrets."""
from __future__ import annotations
import hmac
from typing import Any
import streamlit as st

def authenticate(username: str, password: str) -> bool:
    """Validate a username/password pair from the configured secrets."""
    try:
        users: Any = st.secrets["auth"]["users"]
        expected = str(users[username.strip().lower()])
    except (KeyError, TypeError):
        return False
    if not username.strip() or not password:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), password.encode("utf-8"))

def configured_users() -> list[str]:
    """Return configured usernames without exposing passwords."""
    try:
        return sorted(str(name) for name in st.secrets["auth"]["users"].keys())
    except (KeyError, TypeError, AttributeError):
        return []
