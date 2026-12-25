"""Premium M2AI conversational workspace for technical-manual RAG."""
import streamlit as st

from config import settings
from services.asset_store import get_registry
from services.chat import answer_with_rag
from services.session_cache import restore_workspace, restore_faiss_index


def _restore_chat_assets() -> None:
    # Shared session caches keep Chat, Workspace, and retrieval sections from
    # independently reloading the same PostgreSQL assets or FAISS index.
    restore_workspace(st.session_state)
    restore_faiss_index(st.session_state)


def _chat_styles() -> None:
    st.markdown(
        """
        <style>
        .m2ai-chat-shell {max-width:980px;margin:0 auto;}
        .m2ai-chat-header {display:flex;align-items:center;gap:14px;padding:4px 0 18px;border-bottom:1px solid #e3eaf0;margin-bottom:18px;}
        .m2ai-chat-mark {width:44px;height:44px;display:flex;align-items:center;justify-content:center;border-radius:14px;background:linear-gradient(145deg,#0b8790,#12344d);color:white;font-size:22px;font-weight:800;box-shadow:0 7px 18px #0b879022;}
        .m2ai-chat-name {font-family:Manrope, sans-serif;font-size:1.08rem;font-weight:800;color:#132d45;letter-spacing:-.02em;}
        .m2ai-chat-subtitle {font-size:.75rem;color:#788b9b;margin-top:2px;}
        .m2ai-chat-status {margin-left:auto;padding:6px 10px;border:1px solid #d6e9e6;background:#eff8f6;color:#087b76;border-radius:999px;font-size:.68rem;font-weight:800;white-space:nowrap;}
        .m2ai-chat-welcome {text-align:center;padding:42px 20px 24px;margin:18px auto 18px;max-width:780px;}
        .m2ai-chat-orb {width:62px;height:62px;margin:0 auto 18px;border-radius:20px;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#e5f5f2,#eaf1f7);border:1px solid #d7e9e7;color:#087f83;font-size:29px;box-shadow:0 9px 22px #153c4d0d;}
        .m2ai-chat-welcome h2 {font-size:1.72rem!important;margin:0 0 8px!important;color:#142f47!important;}
        .m2ai-chat-welcome p {color:#788b9b;font-size:.88rem;max-width:570px;margin:0 auto;line-height:1.65;}
        .m2ai-chat-hint {text-align:center;color:#8a9aa8;font-size:.72rem;margin:8px 0 16px;}
        div[data-testid="stChatMessage"] {padding:1.05rem 1.15rem;border:1px solid #e5ebf0;border-radius:17px;background:#fff;box-shadow:0 5px 18px rgba(20,45,65,.035);margin-bottom:14px;gap:12px;}
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {background:#f1f6f8;border-color:#e1e9ed;}
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {line-height:1.72;color:#25394b;}
        div[data-testid="stChatInput"] {max-width:980px;margin-left:auto;margin-right:auto;}
        div[data-testid="stChatInput"] textarea {border-radius:16px!important;border:1px solid #d9e3e9!important;background:#fff!important;box-shadow:0 9px 28px rgba(18,45,65,.08)!important;padding:14px 16px!important;}
        div[data-testid="stChatInput"] textarea:focus {border-color:#159b9a!important;box-shadow:0 0 0 3px #159b9a18,0 9px 28px rgba(18,45,65,.08)!important;}
        div[data-testid="stExpander"] {border:1px solid #e3eaf0;border-radius:12px;background:#fbfcfd;}
        .m2ai-chat-footnote {text-align:center;color:#98a5b0;font-size:.68rem;margin:12px 0 0;}
        @media(max-width:800px) {
          .m2ai-chat-header {gap:10px;padding-bottom:14px;}
          .m2ai-chat-status {font-size:.61rem;padding:5px 7px;}
          .m2ai-chat-welcome {padding:25px 8px 14px;}
          .m2ai-chat-welcome h2 {font-size:1.4rem!important;}
          div[data-testid="stChatMessage"] {padding:.85rem;border-radius:14px;}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        st.caption("No document sources were retrieved for this answer.")
        return
    image_sources = [source for source in sources if source.get("image_content")]
    if image_sources:
        # Keep retrieved figures out of the main answer flow until the user
        # explicitly opens the gallery. This is especially useful when a
        # manual query returns several large original diagrams.
        with st.expander(
            f"View retrieved original diagram(s) · {len(image_sources)}",
            expanded=False,
        ):
            for source in image_sources:
                st.image(
                    source["image_content"],
                    caption=f"[{source['id']}] Original image · {source['citation']}",
                    use_container_width=True,
                )

    with st.expander(f"Sources & evidence · {len(sources)}", expanded=False):
        for source in sources:
            st.markdown(f"**[{source['id']}] {source['citation']}**")
            metadata = source.get("metadata", {})
            st.caption(
                f"Retrieval: {source.get('method', '—')} · "
                f"Content: {metadata.get('unit_type', 'document content')}"
            )


def _submit_question(question: str, registry: dict, vector_store) -> None:
    history = list(st.session_state.get("rag_chat_messages", []))
    st.session_state.setdefault("rag_chat_messages", []).append(
        {"role": "user", "content": question}
    )

    # Render the current turn in place; do not rerun after generation, so the
    # streamed answer remains at its natural reading position.
    with st.chat_message("user", avatar="🧑‍🔧"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="assets/M2AI_logo.webp"):
        response_placeholder = st.empty()
        streamed_parts: list[str] = []

        def render_token(token: str) -> None:
            streamed_parts.append(token)
            response_placeholder.markdown("".join(streamed_parts) + " ▌")

        try:
            with st.spinner("Searching your manuals…"):
                result = answer_with_rag(
                    question,
                    history,
                    registry,
                    vector_store=vector_store,
                    on_token=render_token,
                )
            final_answer = result["answer"]
            response_placeholder.markdown(final_answer)
            _render_sources(result["sources"])
            st.session_state["rag_chat_messages"].append(
                {
                    "role": "assistant",
                    "content": final_answer,
                    "sources": result["sources"],
                }
            )
        except Exception as exc:
            error_text = (
                "I couldn't complete this response. "
                f"{type(exc).__name__}: {exc}"
            )
            response_placeholder.error(error_text)
            st.session_state["rag_chat_messages"].append(
                {"role": "assistant", "content": error_text, "sources": []}
            )


def render_chat() -> None:
    _chat_styles()
    st.markdown(
        '<div class="m2ai-chat-shell">'
        '<div class="m2ai-chat-header">'
        '<div class="m2ai-chat-mark">◈</div>'
        '<div><div class="m2ai-chat-name">M2AI Assistant</div>'
        '<div class="m2ai-chat-subtitle">Technical knowledge · Evidence-grounded answers</div></div>'
        '<div class="m2ai-chat-status">● KNOWLEDGE CONNECTED</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    try:
        _restore_chat_assets()
    except Exception as exc:
        st.error(f"Could not restore the saved knowledge base: {exc}")
        return

    registry = get_registry(st.session_state)
    asset_count = (
        len(registry["text"]) + len(registry["tables"]) + len(registry["images"])
    )
    vector_store = st.session_state.get("rag_vector_store")
    messages = st.session_state.setdefault("rag_chat_messages", [])

    # Compact workspace controls keep the conversation as the visual focus.
    control_left, control_mid, control_right = st.columns([1.2, 2.2, 1.2])
    with control_left:
        if st.button("＋ New chat", use_container_width=True):
            st.session_state["rag_chat_messages"] = []
            st.rerun()
    with control_mid:
        st.caption(
            f"▤  {asset_count:,} text/table assets  ·  "
            f"{'Semantic retrieval ready' if vector_store is not None else 'Keyword retrieval available'}"
        )
    with control_right:
        st.caption(f"{len(messages) // 2} exchanges")

    if not settings.openai_api_key:
        st.warning("Chat requires OPENAI_API_KEY. Add it in Streamlit Secrets.")
        st.chat_input("Message M2AI Assistant…", disabled=True)
        return
    if asset_count == 0 and vector_store is None:
        st.info(
            "Your workspace is ready. Upload a PDF or DOCX technical manual in "
            "**Document workspace** to start asking questions."
        )
        st.chat_input("Message M2AI Assistant…", disabled=True)
        return

    if not messages:
        st.markdown(
            '<div class="m2ai-chat-welcome">'
            '<div class="m2ai-chat-orb">◈</div>'
            '<h2>What would you like to understand?</h2>'
            '<p>Ask a question about your uploaded manuals. M2AI searches technical '
            'content, tables, and described original images, then responds with traceable source references.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("##### Try asking")
        suggestions = [
            ("Find a specification", "Find the specified operating voltage and cite its source."),
            ("Explain a procedure", "Explain the relevant maintenance procedure step by step."),
            ("Compare technical values", "Compare the relevant values found in the extracted tables."),
        ]
        suggestion_cols = st.columns(3)
        for col, (label, prompt) in zip(suggestion_cols, suggestions):
            with col:
                if st.button(label, use_container_width=True, key=f"m2ai_prompt_{label}"):
                    st.session_state["m2ai_pending_question"] = prompt
                    st.rerun()

    for message in messages:
        with st.chat_message(
            message["role"],
            avatar="assets/M2AI_logo.webp" if message["role"] == "assistant" else "🧑‍🔧",
        ):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_sources(message.get("sources", []))

    st.markdown(
        '<div class="m2ai-chat-footnote">M2AI answers are grounded in retrieved workspace content. '
        'Always verify critical maintenance actions against the approved technical manual.</div>',
        unsafe_allow_html=True,
    )

    pending_question = st.session_state.pop("m2ai_pending_question", None)
    question = st.chat_input(
        "Message M2AI Assistant…",
        key="rag_chat_input",
    )
    question = question or pending_question
    if question:
        _submit_question(question, registry, vector_store)
