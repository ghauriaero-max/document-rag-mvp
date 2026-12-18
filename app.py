"""Entry point for the Document RAG MVP Streamlit application."""

import streamlit as st

from config import settings
from ui.upload import render_upload_section

st.set_page_config(
    page_title=settings.app_name,
    page_icon="📚",
    layout="wide",
)

st.title("📚 Document RAG MVP")
st.caption("A document question-answering workspace for PDF and DOCX files.")

st.info(
    "Document intake milestone: PDF and DOCX files can now be selected and "
    "checked. Persistent storage, extraction, indexing, and question answering "
    "will be implemented in subsequent milestones."
)

dashboard_tab, documents_tab, settings_tab = st.tabs(
    ["Dashboard", "Document Manager", "Configuration"]
)

with dashboard_tab:
    st.subheader("Workspace overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Documents stored", "0")
    col2.metric("Indexed chunks", "0")
    col3.metric("Questions asked", "0")
    st.caption(
        "These metrics remain at zero until persistent storage and indexing "
        "are implemented."
    )

with documents_tab:
    render_upload_section()

with settings_tab:
    st.subheader("Configuration")
    st.write("Embedding model:", settings.embedding_model)
    st.write("Chat model:", settings.chat_model or "Not configured")
    st.write("Chunk size:", settings.chunk_size)
    st.write("Chunk overlap:", settings.chunk_overlap)
    st.write("Retrieval top-k:", settings.retrieval_top_k)

    if not settings.openai_api_key:
        st.warning(
            "OPENAI_API_KEY is not configured. Add it securely in your "
            "deployment environment when we implement embedding and generation."
        )
    else:
        st.success("An OpenAI API key is configured.")
