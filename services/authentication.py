"""Authentication helpers for the M2AI workspace."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

import streamlit as st

REMEMBER_COOKIE = "m2ai_remember"


def authenticate(username: str, password: str) -> bool:
    """Validate a username/password pair from Streamlit Secrets."""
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


def _remember_secret() -> bytes:
    """Read the dedicated signing key; never reuse a user's password."""
    try:
        value = str(st.secrets["auth"]["remember_secret"])
    except (KeyError, TypeError):
        value = ""
    return value.encode("utf-8") if len(value) >= 32 else b""


def create_remember_token(username: str, max_age_seconds: int = 30 * 24 * 60 * 60) -> str | None:
    """Create a tamper-evident, time-limited token (no password is stored)."""
    secret = _remember_secret()
    normalized = username.strip().lower()
    if not secret or normalized not in configured_users():
        return None
    payload = json.dumps(
        {"u": normalized, "exp": int(time.time()) + max_age_seconds},
        separators=(",", ":"),
    ).encode("utf-8")
    body = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    signature = hmac.new(secret, body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def verify_remember_token(token: str) -> str | None:
    """Validate signature, expiry and current account configuration."""
    secret = _remember_secret()
    if not secret or not token or "." not in token:
        return None
    body, supplied_signature = token.rsplit(".", 1)
    expected_signature = hmac.new(
        secret, body.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(expected_signature, supplied_signature):
        return None
    try:
        padded = body + "=" * (-len(body) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
        username = str(payload["u"]).strip().lower()
        expires_at = int(payload["exp"])
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None
    if expires_at <= int(time.time()) or username not in configured_users():
        return None
    return username


def remember_me_available() -> bool:
    """Whether a sufficiently strong dedicated signing secret is configured."""
    return bool(_remember_secret())
