"""Entry point for the Document RAG MVP Streamlit application."""

import streamlit as st

from config import settings

st.set_page_config(
    page_title=settings.app_name,
    page_icon="📚",
    layout="wide",
)

st.title("📚 Document RAG MVP")
st.caption("A document question-answering workspace for PDF and DOCX files.")

st.info(
    "Foundation phase: this application shell is in place. "
    "Document extraction, table processing, indexing, and question answering "
    "will be implemented in subsequent phases."
)

dashboard_tab, documents_tab, settings_tab = st.tabs(
    ["Dashboard", "Document Manager", "Configuration"]
)

with dashboard_tab:
    st.subheader("Workspace overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Documents", "0")
    col2.metric("Indexed chunks", "0")
    col3.metric("Questions asked", "0")
    st.caption("Metrics will become live when document storage and indexing are implemented.")

with documents_tab:
    st.subheader("Document Manager")
    st.write("PDF and DOCX upload and validation will be added in the next milestone.")
    st.file_uploader(
        "Select PDF or DOCX documents",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        disabled=True,
        help="Uploads are disabled until secure storage and validation are implemented.",
    )

with settings_tab:
    st.subheader("Configuration")
    st.write("Embedding model:", settings.embedding_model)
    st.write("Chat model:", settings.chat_model or "Not configured")
    st.write("Chunk size:", settings.chunk_size)
    st.write("Chunk overlap:", settings.chunk_overlap)
    st.write("Retrieval top-k:", settings.retrieval_top_k)

    if not settings.openai_api_key:
        st.warning("OPENAI_API_KEY is not configured. Add it securely in your deployment environment.")
    else:
        st.success("An OpenAI API key is configured.")
