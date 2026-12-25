"""Functional technical-manual chat workspace."""
import streamlit as st

from config import settings
from services.asset_store import get_registry
from services.chat import answer_with_rag
from services.persistence import load_registry_items, storage_configured


def _restore_chat_assets() -> None:
    if storage_configured() and not st.session_state.get("rag_assets_restored"):
        durable = load_registry_items()
        registry = get_registry(st.session_state)
        for collection in ("text", "tables", "images"):
            for asset_id, item in durable[collection].items():
                registry[collection].setdefault(asset_id, item)
        st.session_state["rag_assets_restored"] = True

    if (
        storage_configured()
        and settings.openai_api_key
        and "rag_vector_store" not in st.session_state
    ):
        try:
            from services.indexing import load_faiss_index
            restored = load_faiss_index()
            if restored is not None:
                st.session_state["rag_vector_store"] = restored
                st.session_state["rag_indexed_chunk_count"] = len(restored.docstore._dict)
        except Exception as exc:
            st.session_state["rag_chat_index_warning"] = str(exc)


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        st.caption("No document sources were retrieved for this answer.")
        return
    with st.expander(f"Sources and evidence · {len(sources)}", expanded=False):
        for source in sources:
            st.markdown(f"**[{source['id']}] {source['citation']}**")
            st.caption(f"Retrieval: {source['method']} · Type: {source['metadata'].get('unit_type', 'document content')}")


def render_chat() -> None:
    st.markdown('<div class="section-kicker">M2AI ASSISTANT</div>', unsafe_allow_html=True)
    st.subheader("Chat with your technical knowledge")
    st.markdown(
        '<div class="section-intro">Ask questions across indexed manuals and extracted tables. '
        'Answers use retrieved evidence and include source references.</div>',
        unsafe_allow_html=True,
    )

    try:
        _restore_chat_assets()
    except Exception as exc:
        st.error(f"Could not restore the saved knowledge base: {exc}")
        return

    registry = get_registry(st.session_state)
    asset_count = len(registry["text"]) + len(registry["tables"])
    vector_store = st.session_state.get("rag_vector_store")
    if not settings.openai_api_key:
        st.error("Chat requires OPENAI_API_KEY. Add it in Streamlit Secrets.")
        st.chat_input("Ask your technical manuals…", disabled=True)
        return
    if asset_count == 0 and vector_store is None:
        st.warning("No text or table knowledge has been ingested yet. Upload a PDF/DOCX manual in Document Workspace first.")
        st.chat_input("Ask your technical manuals…", disabled=True)
        return

    messages = st.session_state.setdefault("rag_chat_messages", [])
    left, right = st.columns([1, 3], gap="large")
    with left:
        st.markdown('<div class="surface chat-history-panel"><div class="chat-panel-title">Conversation</div></div>', unsafe_allow_html=True)
        st.caption(f"{len(messages) // 2} message pair(s) in this session")
        if st.button("＋ New conversation", use_container_width=True):
            st.session_state["rag_chat_messages"] = []
            st.rerun()
        st.caption("Conversation history is session-scoped. It is not yet saved as a durable chat record.")
        st.markdown("**Knowledge base**")
        st.metric("Text + table assets", asset_count)
        st.metric("Semantic index", "Ready" if vector_store is not None else "BM25 fallback")
        if st.session_state.get("rag_chat_index_warning"):
            st.caption("Semantic index restore issue; lexical retrieval remains available.")

    with right:
        if not messages:
            st.markdown(
                '<div class="chat-welcome"><div class="chat-orb">◈</div>'
                '<div class="chat-welcome-title">How can I help you today?</div>'
                '<div class="chat-welcome-copy">Ask about a specification, procedure, table value, '
                'or technical concept in your uploaded manuals.</div>'
                '<div class="chat-prompt-grid">'
                '<div class="chat-prompt"><b>Find a specification</b><span>Locate a value and its source page.</span></div>'
                '<div class="chat-prompt"><b>Explain a procedure</b><span>Summarize steps found in the manual.</span></div>'
                '<div class="chat-prompt"><b>Compare values</b><span>Compare extracted table entries.</span></div>'
                '<div class="chat-prompt"><b>Ask a follow-up</b><span>Continue naturally using chat history.</span></div>'
                '</div></div>',
                unsafe_allow_html=True,
            )
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    _render_sources(message.get("sources", []))

    question = st.chat_input("Ask your technical manuals…", key="rag_chat_input")
    if question:
        history = list(st.session_state.get("rag_chat_messages", []))
        st.session_state["rag_chat_messages"].append({"role": "user", "content": question})
        with st.spinner("Searching your manuals and preparing an evidence-grounded answer…"):
            try:
                result = answer_with_rag(
                    question,
                    history,
                    registry,
                    vector_store=vector_store,
                )
                assistant_message = {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
                st.session_state["rag_chat_messages"].append(assistant_message)
                st.rerun()
            except Exception as exc:
                st.session_state["rag_chat_messages"].append({
                    "role": "assistant",
                    "content": f"I could not complete this response. {type(exc).__name__}: {exc}",
                    "sources": [],
                })
                st.rerun()
