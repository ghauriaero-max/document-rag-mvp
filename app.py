"""Entry point for the Document RAG MVP Streamlit application."""

import streamlit as st

from config import settings
from ui.upload import render_upload_section

st.set_page_config(
    page_title=settings.app_name,
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Lightweight design system: restrained navy/teal palette, generous spacing,
# clear hierarchy, and responsive Streamlit-native components.
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      :root { --ink:#17263c; --muted:#68788d; --teal:#087e8b; --line:#e4eaf0; --panel:#f6f9fb; }
      html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
      .stApp { background:linear-gradient(180deg,#f7fafc 0%,#ffffff 320px); color:var(--ink); }
      [data-testid="stHeader"] { background:rgba(247,250,252,.88); }
      .block-container { max-width:1440px; padding-top:2.2rem; padding-bottom:3rem; }
      h1,h2,h3 { font-family:'Manrope','DM Sans',sans-serif !important; color:var(--ink); letter-spacing:-.035em; }
      h1 { font-size:2.25rem !important; font-weight:800 !important; }
      h2 { font-weight:700 !important; }
      [data-testid="stSidebar"] { background:#14263d; border-right:1px solid #203650; }
      [data-testid="stSidebar"] * { color:#edf4fa !important; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#b8c8d8 !important; }
      .brand-mark { width:42px;height:42px;border-radius:13px;background:linear-gradient(135deg,#0b8b98,#42b8a9);display:flex;align-items:center;justify-content:center;color:white;font-size:22px;font-weight:800;box-shadow:0 8px 20px #087e8b33; }
      .eyebrow { color:var(--teal);font-size:.72rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;margin-bottom:.45rem; }
      .hero { padding:1.35rem 1.5rem;border:1px solid var(--line);border-radius:20px;background:linear-gradient(115deg,#ffffff 0%,#f0f8f8 100%);box-shadow:0 8px 30px #1c355008;margin-bottom:1.35rem; }
      .hero-sub { color:var(--muted);font-size:1rem;max-width:760px;line-height:1.6; }
      .status-pill { display:inline-block;padding:.35rem .7rem;border-radius:999px;background:#e7f5f2;color:#087e70;font-size:.75rem;font-weight:700;border:1px solid #cce9e3; }
      div[data-testid="stMetric"] { background:white;border:1px solid var(--line);padding:1rem 1.1rem;border-radius:15px;box-shadow:0 5px 18px #1c355006; }
      div[data-testid="stMetricLabel"] { color:var(--muted);font-weight:600; }
      div[data-testid="stMetricValue"] { color:var(--ink);font-family:'Manrope',sans-serif;font-weight:800; }
      .section-kicker { color:var(--teal);font-size:.72rem;text-transform:uppercase;letter-spacing:.12em;font-weight:700;margin-bottom:.2rem; }
      .info-card { background:white;border:1px solid var(--line);border-radius:16px;padding:1.1rem 1.2rem;height:100%; }
      .info-card h4 { margin:.2rem 0 .35rem 0;color:var(--ink);font-family:'Manrope',sans-serif;font-size:1rem; }
      .info-card p { color:var(--muted);font-size:.9rem;line-height:1.5;margin:0; }
      .step-number { display:inline-flex;width:27px;height:27px;border-radius:9px;align-items:center;justify-content:center;background:#e7f4f4;color:var(--teal);font-weight:800;margin-bottom:.5rem; }
      div[data-baseweb="tab-list"] { gap:.35rem;border-bottom:1px solid var(--line); }
      button[data-baseweb="tab"] { border-radius:10px 10px 0 0;padding:.65rem 1rem;font-weight:600; }
      .stButton > button[kind="primary"] { background:linear-gradient(110deg,#087e8b,#119b91);border:0;border-radius:10px;font-weight:700;padding:.62rem 1rem; }
      .stButton > button { border-radius:10px; }
      [data-testid="stFileUploader"] { border:1px dashed #a8bac8;border-radius:15px;background:#fbfdfe;padding:.5rem; }
      [data-testid="stExpander"] { border:1px solid var(--line);border-radius:12px;background:#fff; }
      hr { border-color:var(--line); }
      footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:12px;margin:.4rem 0 1.7rem 0;">'
        '<div class="brand-mark">◈</div><div><div style="font-family:Manrope;font-weight:800;font-size:1.05rem;">M2AI</div>'
        '<div style="font-size:.72rem;color:#b8c8d8;">DOCUMENT INTELLIGENCE</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("**WORKSPACE**")
    st.caption("Technical knowledge assistant")
    st.divider()
    st.markdown("**CURRENT CAPABILITIES**")
    st.markdown("✓ PDF and DOCX ingestion")
    st.markdown("✓ Text and table extraction")
    st.markdown("✓ Image and diagram candidates")
    st.markdown("✓ LangChain + FAISS indexing")
    st.divider()
    st.caption("MVP · Development environment")

st.markdown('<div class="eyebrow">M2AI · KNOWLEDGE WORKSPACE</div>', unsafe_allow_html=True)
header_left, header_right = st.columns([4, 1])
with header_left:
    st.title("Document RAG")
    st.markdown(
        '<div class="hero-sub">Turn technical manuals and documents into searchable, '
        'source-grounded knowledge.</div>',
        unsafe_allow_html=True,
    )
with header_right:
    st.markdown('<div style="text-align:right;padding-top:1.2rem;"><span class="status-pill">● MVP BUILD</span></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><div style="font-family:Manrope;font-size:1.08rem;font-weight:700;color:#17263c;">Your technical knowledge, organised.</div>'
    '<div style="color:#68788d;margin-top:.35rem;line-height:1.55;">Upload PDF or DOCX manuals, inspect extracted content, and prepare it for semantic retrieval. '
    'The current build focuses on reliable document ingestion and indexing.</div></div>',
    unsafe_allow_html=True,
)

dashboard_tab, documents_tab, settings_tab = st.tabs(
    ["⌂  Overview", "▤  Document workspace", "⚙  Configuration"]
)

with dashboard_tab:
    st.markdown('<div class="section-kicker">WORKSPACE OVERVIEW</div>', unsafe_allow_html=True)
    st.subheader("Build your knowledge base")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Documents in session", "—", help="Persistent document tracking is not implemented yet.")
    metric2.metric("Indexed chunks", str(st.session_state.get("rag_indexed_chunk_count", 0)))
    metric3.metric("Questions answered", "—", help="Question answering will be added in a later milestone.")
    st.markdown("### Workflow")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="info-card"><div class="step-number">01</div><h4>Upload documents</h4><p>Add PDF and DOCX technical manuals to the workspace.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="info-card"><div class="step-number">02</div><h4>Inspect extraction</h4><p>Review text, structured tables, images and diagram candidates.</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="info-card"><div class="step-number">03</div><h4>Build an index</h4><p>Prepare LangChain documents, embeddings and a FAISS index.</p></div>', unsafe_allow_html=True)
    st.markdown("### Platform status")
    status1, status2 = st.columns(2)
    with status1:
        st.markdown('<div class="info-card"><h4>Document processing</h4><p>PDF and DOCX extraction is available. Tables are retained as separate knowledge units.</p></div>', unsafe_allow_html=True)
    with status2:
        st.markdown('<div class="info-card"><h4>Search infrastructure</h4><p>LangChain chunking and FAISS indexing are implemented. Index persistence and RAG chat are upcoming.</p></div>', unsafe_allow_html=True)

with documents_tab:
    render_upload_section()

with settings_tab:
    st.markdown('<div class="section-kicker">APPLICATION SETTINGS</div>', unsafe_allow_html=True)
    st.subheader("Model and retrieval configuration")
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="info-card"><h4>Embedding model</h4><p>OpenAI text embedding model used to represent document content.</p></div>', unsafe_allow_html=True)
        st.code(settings.embedding_model, language="text")
        st.markdown("**Chunk size**")
        st.write(f"{settings.chunk_size:,} characters")
        st.markdown("**Chunk overlap**")
        st.write(f"{settings.chunk_overlap:,} characters")
    with right:
        st.markdown('<div class="info-card"><h4>Language model</h4><p>Chat model reserved for the upcoming question-answering pipeline.</p></div>', unsafe_allow_html=True)
        st.code(settings.chat_model or "Not configured", language="text")
        st.markdown("**Retrieval top-k**")
        st.write(settings.retrieval_top_k)
        st.markdown("**Maximum upload size**")
        st.write(f"{settings.max_upload_size_mb} MB")
    st.markdown("### API connectivity")
    if settings.openai_api_key:
        st.success("OpenAI API key detected in the application environment.")
    else:
        st.warning("OpenAI API key is not configured. Add it through Streamlit Cloud → App settings → Secrets. Never commit API keys to GitHub.")

st.divider()
st.caption("M2AI Document RAG · Built for technical documentation · Development preview")
