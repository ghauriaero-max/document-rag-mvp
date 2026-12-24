"""Central configuration for the Document RAG MVP."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _read_secret(name: str, default: str = "") -> str:
    """Read a deployment secret first, then fall back to environment variables."""
    try:
        import streamlit as st
        value = st.secrets.get(name, default)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from Streamlit Secrets or environment."""

    app_name: str = "Document RAG MVP"
    openai_api_key: str = _read_secret("OPENAI_API_KEY")
    chat_model: str = _read_secret("OPENAI_CHAT_MODEL")
    embedding_model: str = _read_secret(
        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
    )
    chunk_size: int = int(_read_secret("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(_read_secret("CHUNK_OVERLAP", "150"))
    retrieval_top_k: int = int(_read_secret("RETRIEVAL_TOP_K", "5"))
    max_upload_size_mb: int = int(_read_secret("MAX_UPLOAD_SIZE_MB", "50"))
    database_url: str = _read_secret("DATABASE_URL")


settings = Settings()
