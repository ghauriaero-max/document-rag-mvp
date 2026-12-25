"""Premium enterprise-style interface for the M2AI Document RAG workspace."""

import streamlit as st
from pathlib import Path

from config import settings
from ui.upload import render_upload_section
from ui.keyword_search import render_keyword_search
from ui.chat import render_chat
from ui.multimodal_retrieval import render_multimodal_retrieval
from datetime import datetime, timedelta, timezone

import extra_streamlit_components as stx

from services.authentication import (
    REMEMBER_COOKIE,
    authenticate,
    configured_users,
    create_remember_token,
    remember_me_available,
    verify_remember_token,
)

LOGO_PATH = Path(__file__).parent / "assets" / "M2AI_logo.webp"

st.set_page_config(
    page_title="M2AI | Document Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
      :root {
        --navy:#101f33; --navy-2:#172b43; --ink:#17263b; --muted:#718096;
        --teal:#0b8790; --teal-bright:#16a6a0; --line:#e6ebf1;
        --canvas:#f5f7fa; --white:#ffffff;
      }
      html, body, [class*="css"] { font-family:'Inter',sans-serif; font-feature-settings:'ss01' on; }
      h1,h2,h3,h4,.brand-name,.hero-title,.chat-welcome-title,.surface-title { font-family:'Plus Jakarta Sans','Inter',sans-serif !important; }
      .stApp { background:var(--canvas); color:var(--ink); }
      [data-testid="stHeader"] { background:rgba(245,247,250,.88); }
      .block-container { max-width:1480px; padding:2rem 2.4rem 3rem; }
      h1,h2,h3,h4 { font-family:'Manrope','DM Sans',sans-serif !important; color:var(--ink); letter-spacing:-.035em; }
      h1 { font-size:2.45rem !important; font-weight:800 !important; line-height:1.12 !important; }
      h2 { font-size:1.55rem !important; font-weight:750 !important; }
      h3 { font-size:1.15rem !important; font-weight:700 !important; }
      p,li { line-height:1.58; }
      [data-testid="stSidebar"] { background:linear-gradient(165deg,#102138 0%,#172d47 58%,#12333d 100%); border-right:1px solid #203750; }
      [data-testid="stSidebar"] * { color:#edf4fa !important; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#aebed0 !important; }
      [data-testid="stSidebar"] hr { border-color:#34495f; }
      .brand-lockup { display:flex;align-items:center;gap:12px;padding:.4rem .15rem 1.35rem; }
      .brand-symbol { width:44px;height:44px;border-radius:14px;background:linear-gradient(145deg,#19a9a5,#087d8b);display:flex;align-items:center;justify-content:center;color:#fff;font-family:Manrope;font-size:24px;font-weight:800;box-shadow:0 9px 24px #07152266; }
      .brand-name { font-family:Manrope;font-size:1.08rem;font-weight:800;color:#fff;letter-spacing:.02em; }
      .brand-caption { font-size:.63rem;letter-spacing:.16em;color:#a9bdce;margin-top:2px; }
      .side-label { font-size:.64rem;letter-spacing:.16em;font-weight:700;color:#7f9bb1;text-transform:uppercase;margin:.65rem 0 .55rem; }
      .side-foot { color:#9eb1c2;font-size:.72rem;line-height:1.55; }
      .eyebrow { color:var(--teal);font-size:.68rem;font-weight:800;letter-spacing:.18em;text-transform:uppercase;margin-bottom:.55rem; }
      .topline { display:flex;align-items:center;justify-content:space-between;margin-bottom:.4rem; }
      .live-chip { display:inline-flex;align-items:center;gap:7px;padding:.42rem .72rem;border:1px solid #cce9e4;background:#eaf7f4;border-radius:999px;color:#08786f;font-size:.7rem;font-weight:800;letter-spacing:.04em; }
      .live-dot { width:7px;height:7px;border-radius:50%;background:#12a58f;box-shadow:0 0 0 3px #12a58f22; }
      .hero-panel { position:relative;overflow:hidden;background:linear-gradient(112deg,#10243b 0%,#183c50 65%,#12616a 120%);border-radius:22px;padding:1.65rem 1.8rem;margin:1.2rem 0 1.5rem;box-shadow:0 16px 36px #14283d18; }
      .hero-panel:after { content:'';position:absolute;width:280px;height:280px;border:1px solid #ffffff16;border-radius:50%;right:-65px;top:-145px;box-shadow:0 0 0 35px #ffffff08,0 0 0 72px #ffffff05; }
      .hero-title { position:relative;z-index:1;color:#fff;font-family:Manrope;font-size:1.35rem;font-weight:800;letter-spacing:-.025em; }
      .hero-copy { position:relative;z-index:1;color:#c3d3df;font-size:.9rem;max-width:760px;line-height:1.65;margin-top:.45rem; }
      .hero-meta { position:relative;z-index:1;color:#83d6d0;font-size:.67rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;margin-top:1.1rem; }
      .chat-history-panel { min-height:440px;padding:1.1rem; }
      .chat-panel-title { color:#17334b;font-family:Manrope;font-weight:800;font-size:.95rem;padding-bottom:.85rem;border-bottom:1px solid #e7ecef; }
      .chat-new-label { margin-top:1rem;padding:.7rem .8rem;border:1px solid #d8e7e5;border-radius:9px;background:#f0f8f6;color:#087d82;font-size:.78rem;font-weight:800; }
      .chat-history-empty { margin-top:1.2rem;color:#8998a5;font-size:.78rem;line-height:1.6; }
      .chat-welcome { min-height:370px;padding:2.1rem 1.8rem 1.6rem;text-align:center;border:1px solid #e2e9ed;border-radius:17px;background:radial-gradient(ellipse at 50% 0%,rgba(24,159,158,.09),transparent 48%),#fffdfa;box-shadow:0 8px 24px rgba(22,48,68,.045); }
      .chat-orb { display:flex;align-items:center;justify-content:center;width:58px;height:58px;margin:0 auto 1rem;border-radius:18px;background:linear-gradient(145deg,#e4f5f1,#e6f0f6);border:1px solid #d2e9e5;color:#087f83;font-size:1.8rem;box-shadow:0 7px 18px rgba(8,126,137,.1); }
      .chat-welcome-title { color:#132e46;font-family:Manrope;font-size:1.45rem;font-weight:850;letter-spacing:-.04em; }
      .chat-welcome-copy { max-width:520px;margin:.45rem auto 1.45rem;color:#718294;font-size:.85rem;line-height:1.6; }
      .chat-prompt-grid { display:grid;grid-template-columns:1fr 1fr;gap:.7rem;text-align:left; }
      .chat-prompt { display:flex;flex-direction:column;gap:.35rem;min-height:83px;padding:.85rem;border:1px solid #e2e9ed;border-radius:11px;background:#fff; }
      .chat-prompt b { color:#24465a;font-size:.78rem; }
      .chat-prompt span { color:#8493a0;font-size:.7rem;line-height:1.45; }
      @media(max-width:800px) { .chat-history-panel { min-height:120px;margin-bottom:1rem; } .chat-welcome { min-height:0;padding:1.3rem 1rem; } .chat-prompt-grid { grid-template-columns:1fr; } }
      .section-kicker { color:var(--teal);font-size:.66rem;text-transform:uppercase;letter-spacing:.16em;font-weight:800;margin-bottom:.3rem; }
      .section-intro { color:var(--muted);font-size:.88rem;margin-top:-.3rem;margin-bottom:1rem; }
      .surface { background:#fff;border:1px solid var(--line);border-radius:17px;padding:1.15rem 1.25rem;box-shadow:0 5px 18px #15283b07;height:100%; }
      .surface-title { color:var(--ink);font-family:Manrope;font-weight:750;font-size:.98rem;margin:.1rem 0 .35rem; }
      .surface-copy { color:var(--muted);font-size:.82rem;line-height:1.55; }
      .workflow-index { display:inline-flex;align-items:center;justify-content:center;width:29px;height:29px;border-radius:10px;background:#e8f5f3;color:#087e80;font-weight:800;font-size:.76rem;margin-bottom:.7rem; }
      .feature-icon { display:inline-flex;align-items:center;justify-content:center;width:34px;height:34px;border-radius:11px;background:#edf5f7;color:#147d88;font-size:1rem;margin-bottom:.6rem; }
      div[data-testid="stMetric"] { background:#fff;border:1px solid var(--line);padding:1.05rem 1.1rem;border-radius:16px;box-shadow:0 5px 18px #15283b06; }
      div[data-testid="stMetricLabel"] { color:var(--muted);font-size:.76rem;font-weight:600; }
      div[data-testid="stMetricValue"] { color:var(--ink);font-family:Manrope;font-size:1.75rem;font-weight:800; }
      div[data-testid="stMetricDelta"] { font-size:.7rem; }
      /* Horizontal workspace menu replacing content tabs */
      div[role="radiogroup"] {
        display:flex;
        flex-direction:row;
        flex-wrap:wrap;
        gap:.45rem;
        width:100%;
        padding:.42rem;
        margin:.2rem 0 1.45rem;
        border:1px solid #dce5ec;
        border-radius:14px;
        background:linear-gradient(180deg,#fff 0%,#f5f8fa 100%);
        box-shadow:0 7px 22px rgba(19,42,63,.06);
      }
      div[role="radiogroup"] > label {
        flex:0 0 auto;
        min-height:43px;
        padding:.62rem 1.05rem;
        margin:0;
        border:1px solid transparent;
        border-radius:9px;
        color:#607286;
        font-size:.86rem;
        font-weight:750;
        background:transparent;
        transition:all .18s ease;
      }
      div[role="radiogroup"] > label:has(input:checked) {
        color:#fff;
        background:linear-gradient(115deg,#102a43 0%,#17465a 68%,#087f83 125%);
        border-color:rgba(15,91,105,.45);
        box-shadow:0 5px 13px rgba(13,48,69,.18);
      }
      div[role="radiogroup"] > label > div:first-child { display:none; }
      div[role="radiogroup"] > label p { font-weight:750; }
      @media(max-width:800px) {
        div[role="radiogroup"] { overflow-x:auto;flex-wrap:nowrap; }
        div[role="radiogroup"] > label { white-space:nowrap;padding:.58rem .78rem;font-size:.78rem; }
      }
      /* Premium enterprise navigation tabs */
      div[data-baseweb="tab-list"] {
        display:flex;align-items:center;gap:.38rem;width:fit-content;max-width:100%;
        padding:.38rem;margin:.25rem 0 1.25rem;border:1px solid #dce5ec;
        border-radius:15px;background:linear-gradient(180deg,#fff 0%,#f4f7fa 100%);
        box-shadow:0 7px 22px rgba(19,42,63,.07),inset 0 1px 0 rgba(255,255,255,.9);
      }
      button[data-baseweb="tab"] {
        position:relative;min-height:49px;padding:.78rem 1.3rem;border:1px solid transparent;
        border-radius:10px;background:transparent;color:#607286;font-size:1rem;
        font-weight:800;letter-spacing:.005em;
        transition:background .2s ease,color .2s ease,box-shadow .2s ease,border-color .2s ease;
      }
      button[data-baseweb="tab"]:hover { color:#123b50;background:#eaf1f5; }
      button[data-baseweb="tab"][aria-selected="true"] {
        color:#fff !important;
        background:linear-gradient(115deg,#102a43 0%,#17465a 68%,#087f83 125%);
        border-color:rgba(15,91,105,.45);
        box-shadow:0 5px 13px rgba(13,48,69,.2),inset 0 1px 0 rgba(255,255,255,.12);
      }
      button[data-baseweb="tab"][aria-selected="true"] p { color:#fff !important; }
      div[data-baseweb="tab-highlight"],div[data-baseweb="tab-border"] { display:none; }
      button[data-baseweb="tab"]:focus-visible { outline:3px solid rgba(22,166,160,.38);outline-offset:2px; }
      @media (max-width:800px) {
        div[data-baseweb="tab-list"] { width:100%;overflow-x:auto;border-radius:12px;gap:.2rem; }
        button[data-baseweb="tab"] { flex:0 0 auto;padding:.7rem .92rem;font-size:.88rem; }
      }
      .stButton > button[kind="primary"] { background:linear-gradient(110deg,#087e8b,#13a39a);border:0;border-radius:11px;color:#fff;font-weight:750;padding:.66rem 1.05rem;box-shadow:0 7px 15px #087e8b26; }
      .stButton > button[kind="primary"]:hover { background:linear-gradient(110deg,#066d78,#0c8e87);border:0; }
      .stButton > button { border-radius:10px;font-weight:650; }
      [data-testid="stFileUploader"] { border:1px dashed #a9bac8;border-radius:16px;background:#fbfcfe;padding:.55rem; }
      [data-testid="stExpander"] { border:1px solid var(--line);border-radius:13px;background:#fff; }
      [data-testid="stAlert"] { border-radius:12px; }
      [data-testid="stCode"] { border-radius:10px; }
      hr { border-color:var(--line);margin:1.4rem 0; }
      footer { visibility:hidden; }
      @media (max-width: 800px) {
        .block-container { padding:1.2rem 1rem 2rem; }
        h1 { font-size:2rem !important; }
        .hero-panel { padding:1.2rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# Authentication gate. A signed, expiring browser cookie can restore a login.
if "authenticated_user" not in st.session_state:
    st.session_state["authenticated_user"] = None

cookie_manager = stx.CookieManager(key="m2ai_auth_cookie_manager")
browser_cookies = cookie_manager.get_all() or {}
if not st.session_state["authenticated_user"] and REMEMBER_COOKIE in browser_cookies:
    remembered_user = verify_remember_token(browser_cookies.get(REMEMBER_COOKIE, ""))
    if remembered_user:
        st.session_state["authenticated_user"] = remembered_user
        st.rerun()
    else:
        cookie_manager.delete(REMEMBER_COOKIE)

if not st.session_state["authenticated_user"]:
    st.markdown(
        """
        <style>
          [data-testid="stSidebar"] { display:none; }
          [data-testid="stHeader"] { background:transparent; }
          .stApp {
            background-image:
              linear-gradient(90deg, rgba(4,15,35,.18), rgba(4,15,35,.32)),
              url("https://raw.githubusercontent.com/ghauriaero-max/document-rag-mvp/main/M%C2%B2AI%20Futuristic%20Intelligence%20Logo.png");
            background-size:cover;
            background-position:90% center;
            background-repeat:no-repeat;
            background-attachment:fixed;
            min-height:100vh;
            animation:m2ai-logo-drift 26s ease-in-out infinite alternate;
          }
          @keyframes m2ai-logo-drift {
            0% { background-position:87% 48%; }
            100% { background-position:96% 52%; }
          }
          .stApp { position:relative; isolation:isolate; }
          /* 1) Floating digital particles + 2) Pulsating holographic glow */
          .stApp::after {
            content:"";
            position:fixed;
            z-index:0;
            pointer-events:none;
            inset:-12%;
            background:
              radial-gradient(circle at 12% 22%,rgba(94,238,239,.52) 0 1.2px,transparent 2.8px),
              radial-gradient(circle at 24% 68%,rgba(94,238,239,.38) 0 1px,transparent 2.6px),
              radial-gradient(circle at 39% 35%,rgba(94,238,239,.42) 0 1.3px,transparent 3px),
              radial-gradient(circle at 53% 79%,rgba(94,238,239,.34) 0 1px,transparent 2.5px),
              radial-gradient(circle at 67% 18%,rgba(94,238,239,.4) 0 1.2px,transparent 2.8px),
              radial-gradient(circle at 83% 58%,rgba(94,238,239,.46) 0 1.2px,transparent 3px),
              radial-gradient(circle at 91% 29%,rgba(94,238,239,.32) 0 1px,transparent 2.5px),
              radial-gradient(ellipse at 78% 42%,rgba(31,190,196,.2) 0%,rgba(20,105,139,.1) 34%,transparent 66%),
              radial-gradient(ellipse at 92% 76%,rgba(12,132,157,.14) 0%,transparent 54%),
              linear-gradient(118deg,rgba(5,18,39,.02) 0%,rgba(31,153,171,.08) 48%,rgba(4,22,43,.02) 100%);
            background-size:100% 100%;
            filter:blur(12px);
            opacity:.68;
            animation:m2ai-particles-float 22s ease-in-out infinite alternate,m2ai-hologram-pulse 7s ease-in-out infinite,m2ai-ambient-flow 18s ease-in-out infinite alternate;
          }
          /* 3) A restrained cyan scanning beam */
          .stApp::before {
            content:"";
            position:fixed;
            z-index:0;
            pointer-events:none;
            left:-18%;
            top:0;
            width:34%;
            height:100%;
            background:linear-gradient(90deg,transparent,rgba(79,232,238,.025) 28%,rgba(93,242,245,.16) 50%,rgba(79,232,238,.025) 72%,transparent);
            filter:blur(10px);
            transform:skewX(-16deg);
            animation:m2ai-scan 9s ease-in-out infinite;
          }
          @keyframes m2ai-particles-float {
            0% { transform:translate3d(-1.2%,1%,0); }
            100% { transform:translate3d(1.4%,-1.2%,0); }
          }
          @keyframes m2ai-hologram-pulse {
            0%,100% { opacity:.48; filter:blur(15px) brightness(.9); }
            50% { opacity:.82; filter:blur(20px) brightness(1.2); }
          }
          @keyframes m2ai-ambient-flow {
            0% { background-position:0% 0%; }
            100% { background-position:3% 2%; }
          }
          @keyframes m2ai-scan {
            0%,12% { transform:translateX(0) skewX(-16deg); opacity:0; }
            20% { opacity:.8; }
            82% { opacity:.8; }
            100% { transform:translateX(390%) skewX(-16deg); opacity:0; }
          }
          .block-container {
            position:relative;
            z-index:1;
            width:100%;
            max-width:none;
            min-height:100vh;
            margin:0;
            padding:.65rem 1.25rem 3rem 3rem;
            display:flex;
            flex-direction:column;
            align-items:flex-end;
            justify-content:flex-start;
          }
          .block-container > div {
            width:min(100%, 300px);
            align-self:flex-end;
            margin-left:auto;
            margin-right:0;
          }
          .login-kicker {
            color:#73e6e7; font-size:.68rem; font-weight:800;
            letter-spacing:.18em; text-transform:uppercase; text-align:center;
            margin-bottom:.45rem;
          }
          .login-kicker-bottom { margin-top:.8rem; margin-bottom:0; color:#aeb8c2; }
          .login-title { text-align:center; }
          .login-subtitle { text-align:center; }
          [data-testid="stForm"] {
            animation:m2ai-panel-slide-in 1000ms cubic-bezier(.2,.75,.25,1) both;
            background:linear-gradient(145deg,rgba(8,25,47,.94),rgba(10,48,66,.91));
            border:1px solid rgba(83,211,220,.58);
            border-top:4px solid #21c6c8;
            border-radius:20px;
            padding:1.15rem 1.25rem 1.05rem;
            min-height:310px;
            box-shadow:0 24px 70px rgba(0,0,0,.52),0 0 28px rgba(24,190,199,.12);
            backdrop-filter:blur(18px);
          }
          [data-testid="stForm"] label,
          [data-testid="stForm"] p,
          [data-testid="stForm"] [data-testid="stMarkdownContainer"] {
            color:#e5f2f7 !important;
            font-weight:650;
          }
          [data-testid="stForm"] input {
            background:rgba(235,246,250,.97);
            border:1px solid rgba(112,190,204,.72);
            border-radius:9px;
            color:#10283d;
          }
          [data-testid="stForm"] input:focus {
            border-color:#28d0d0;
            box-shadow:0 0 0 2px rgba(40,208,208,.2);
          }
          [data-testid="stForm"] [data-testid="InputInstructions"] {
            display:none !important;
          }
          .login-title {
            color:#fff !important;
            font-family:Manrope,sans-serif;
            font-size:1.9rem;
            font-weight:800;
            letter-spacing:-.04em;
            margin:.4rem 0 .2rem;
          }
          .login-subtitle { color:#d0e0ed; font-size:.88rem; margin-bottom:1rem; }
          [data-testid="stFormSubmitButton"] button {
            min-height:2.8rem;
            border-radius:10px;
            background:linear-gradient(110deg,#087f9c,#13b9ae);
            border:0;
            color:white;
            font-weight:800;
          }
          [data-testid="stAlert"] { background:rgba(255,255,255,.95); }
          .login-footer {
            color:#e1edf5; text-align:center; font-size:.72rem;
            text-shadow:0 1px 5px #00152d; margin-top:1rem;
          }
          @keyframes m2ai-panel-slide-in {
            from { opacity:0; transform:translate(42px,-14px); }
            to { opacity:1; transform:translate(0,0); }
          }
          @media (prefers-reduced-motion:reduce) {
            .stApp, .stApp::before, .stApp::after { animation:none; }
            [data-testid="stForm"] { animation:none; }
          }
          @media (max-width:800px) {
            .block-container { width:100%; max-width:100%; margin:0; padding:1.5rem 1rem 2rem; align-items:center; justify-content:flex-start; }
            .stApp { background-position:82% center; }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="login-title">Welcome back</div>', unsafe_allow_html=True)
    st.markdown('<div class="login-subtitle">Sign in to access Document Intelligence.</div>', unsafe_allow_html=True)
    with st.form("m2ai_login_form", clear_on_submit=False):
        username = st.text_input("Username", placeholder="Enter your username", autocomplete="username")
        password = st.text_input("Password", type="password", placeholder="Enter your password", autocomplete="current-password")
        remember_me = st.checkbox("Remember me for 30 days", value=True, help="Keeps this browser signed in. Do not use on shared or public computers.")
        submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        st.markdown('<div class="login-kicker login-kicker-bottom">M2AI · SECURE WORKSPACE</div>', unsafe_allow_html=True)
    if submitted:
        if authenticate(username, password):
            normalized_user = username.strip().lower()
            st.session_state["authenticated_user"] = normalized_user
            if remember_me and remember_me_available():
                remember_token = create_remember_token(normalized_user)
                if remember_token:
                    cookie_manager.set(
                        REMEMBER_COOKIE,
                        remember_token,
                        expires_at=datetime.now(timezone.utc) + timedelta(days=30),
                    )
            else:
                cookie_manager.delete(REMEMBER_COOKIE)
            st.rerun()
        else:
            st.error("Invalid username or password. Please try again.")
    if not remember_me_available():
        st.caption("Remember me is disabled until a 32-character AUTH_REMEMBER_SECRET is added under [auth] in Streamlit Secrets.")
    if not configured_users():
        st.warning("Authentication accounts are not configured yet. Add the account settings in Streamlit Cloud → App settings → Secrets.")
    st.stop()

# Authenticated workspace visual system — presentation only; application logic is unchanged.
st.markdown(
    """
    <style>
      /* Refined enterprise canvas and page rhythm */
      .stApp {
        background:
          radial-gradient(ellipse at 88% 2%,rgba(18,139,145,.075),transparent 31%),
          radial-gradient(ellipse at 4% 48%,rgba(37,83,120,.045),transparent 28%),
          #f3f6f9 !important;
      }
      [data-testid="stHeader"] {
        background:rgba(243,246,249,.86) !important;
        border-bottom:1px solid rgba(218,227,235,.75);
        backdrop-filter:blur(14px);
      }
      .block-container {
        max-width:1440px !important;
        padding:2.35rem clamp(1.25rem,3vw,3.15rem) 3.5rem !important;
      }
      h1 {
        color:#10263d !important;
        font-size:2.65rem !important;
        letter-spacing:-.055em !important;
      }
      h2,h3,h4 { color:#17334b !important; }
      /* Sidebar becomes a restrained product navigation rail */
      [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#0d2035 0%,#132d45 62%,#103b47 100%) !important;
        border-right:1px solid rgba(117,165,184,.18);
        box-shadow:8px 0 28px rgba(12,31,49,.08);
      }
      [data-testid="stSidebar"] [data-testid="stImage"] img {
        border-radius:13px;
      }
      [data-testid="stSidebar"] .stButton > button {
        border:1px solid rgba(173,207,220,.22);
        background:rgba(255,255,255,.07);
        color:#f0f7fb;
        border-radius:10px;
      }
      [data-testid="stSidebar"] .stButton > button:hover {
        border-color:rgba(91,218,214,.65);
        background:rgba(35,157,160,.2);
      }
      /* Executive page identity */
      .topline {
        padding:.15rem 0 .85rem;
        margin-bottom:.6rem;
        border-bottom:1px solid #dfe7ed;
      }
      .eyebrow {
        color:#0c7780 !important;
        font-size:.69rem;
        letter-spacing:.2em;
      }
      .live-chip {
        padding:.43rem .78rem;
        background:#e9f5f2;
        border-color:#c9e6df;
        color:#08766d;
      }
      /* Hero becomes a premium product banner */
      .hero-panel {
        min-height:178px;
        display:flex;
        flex-direction:column;
        justify-content:center;
        padding:2rem 2.2rem;
        margin:1.45rem 0 1.8rem;
        border:1px solid rgba(125,204,207,.18);
        border-radius:23px;
        background:
          radial-gradient(circle at 88% 18%,rgba(55,190,183,.2),transparent 28%),
          linear-gradient(112deg,#0c2037 0%,#15364e 58%,#0c5961 120%);
        box-shadow:0 18px 42px rgba(14,39,58,.14),inset 0 1px 0 rgba(255,255,255,.08);
      }
      .hero-title {
        max-width:800px;
        font-size:1.55rem;
        letter-spacing:-.035em;
      }
      .hero-copy { max-width:780px;color:#c7d8e3;font-size:.92rem; }
      .hero-meta {
        display:inline-flex;
        align-self:flex-start;
        padding:.42rem .68rem;
        border:1px solid rgba(132,221,216,.22);
        border-radius:7px;
        background:rgba(7,24,40,.25);
        color:#9ae5df;
        font-size:.64rem;
        letter-spacing:.16em;
      }
      /* Navigation: elevated, crisp, high-contrast segmented control */
      div[data-baseweb="tab-list"] {
        padding:.42rem;
        margin:0 0 1.65rem;
        border:1px solid #d8e2e9;
        border-radius:14px;
        background:rgba(255,255,255,.88);
        box-shadow:0 8px 24px rgba(20,47,68,.055);
      }
      button[data-baseweb="tab"] {
        min-height:47px;
        padding:.72rem 1.25rem;
        border-radius:9px;
        font-size:.9rem;
        font-weight:750;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        background:linear-gradient(115deg,#102b43,#155269 75%,#087f83);
        box-shadow:0 5px 14px rgba(13,48,69,.18);
      }
      /* Content surfaces, metrics and workflow cards */
      div[data-testid="stMetric"] {
        min-height:116px;
        padding:1.2rem 1.25rem;
        border:1px solid #e0e8ee;
        border-radius:16px;
        background:linear-gradient(145deg,#fff,#fbfcfd);
        box-shadow:0 8px 24px rgba(22,48,68,.045);
      }
      div[data-testid="stMetricLabel"] { color:#64788a;font-weight:700; }
      div[data-testid="stMetricValue"] { color:#112d45;font-size:1.9rem; }
      .surface {
        border:1px solid #e0e8ee;
        border-radius:16px;
        padding:1.3rem 1.35rem;
        background:linear-gradient(145deg,#fff 0%,#fcfdfe 100%);
        box-shadow:0 8px 24px rgba(22,48,68,.045);
        transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease;
      }
      .surface:hover {
        transform:translateY(-2px);
        border-color:#c7dce1;
        box-shadow:0 13px 30px rgba(22,48,68,.075);
      }
      .workflow-index,.feature-icon {
        border:1px solid #d5ece9;
        background:linear-gradient(145deg,#eaf7f5,#e9f1f7);
        color:#087d82;
      }
      .section-kicker {
        color:#087e83;
        letter-spacing:.19em;
      }
      .section-intro { color:#718294; }
      /* Polished controls across the workspace */
      .stButton > button {
        min-height:2.55rem;
        border:1px solid #d7e1e8;
        border-radius:10px;
        font-weight:700;
        transition:all .18s ease;
      }
      .stButton > button[kind="primary"] {
        background:linear-gradient(110deg,#087d89,#119d96);
        box-shadow:0 7px 17px rgba(8,126,137,.18);
      }
      [data-testid="stFileUploader"] {
        border:1px dashed #9eb8c5;
        border-radius:16px;
        background:linear-gradient(145deg,#fbfdfe,#f5f9fb);
      }
      [data-testid="stExpander"],[data-testid="stAlert"] {
        border-radius:13px;
        border-color:#dfe7ed;
      }
      [data-testid="stCode"] {
        border:1px solid #e0e8ee;
        border-radius:11px;
      }
      hr { border-color:#dce5eb !important; }
      @media (max-width:800px) {
        .block-container { padding:1.25rem 1rem 2.25rem !important; }
        h1 { font-size:2.1rem !important; }
        .hero-panel { min-height:0;padding:1.4rem 1.25rem;border-radius:17px; }
        .hero-title { font-size:1.25rem; }
        div[data-baseweb="tab-list"] { width:100%;overflow-x:auto; }
        button[data-baseweb="tab"] { flex:0 0 auto;padding:.65rem .85rem;font-size:.82rem; }
        .surface:hover { transform:none; }
      }
      @media (prefers-reduced-motion:reduce) {
        .surface,.stButton > button { transition:none !important; }
      }
    
      /* Refined premium visual system: restrained jewel tones, warm highlights, crisp typography */
      :root {
        --ink:#17243a; --muted:#68788d; --line:#e2e8f0; --canvas:#f4f6fb;
        --accent-blue:#4169d8; --accent-violet:#7862c8; --accent-teal:#159b98;
        --accent-amber:#d69b43; --accent-coral:#d97868;
      }
      .stApp { background:
        radial-gradient(ellipse at 4% 0%,rgba(91,119,213,.075),transparent 31%),
        radial-gradient(ellipse at 96% 8%,rgba(21,155,152,.065),transparent 27%),
        var(--canvas); }
      .block-container { padding-top:1.7rem; }
      h1,h2,h3,h4 { color:#17243a !important; }
      h1 { letter-spacing:-.045em !important; }
      .eyebrow,.section-kicker { color:#536bd0 !important; }
      .live-chip { background:#e9f6f2; border-color:#c8e8dc; color:#167c70; }
      .live-dot { background:#20a58e; box-shadow:0 0 0 3px rgba(32,165,142,.16); }
      .hero-panel {
        background:
          radial-gradient(circle at 83% 16%,rgba(123,111,219,.28),transparent 25%),
          radial-gradient(circle at 96% 88%,rgba(34,181,171,.24),transparent 30%),
          linear-gradient(112deg,#182943 0%,#263c60 54%,#245b68 112%);
        border:1px solid rgba(155,174,230,.24);
        box-shadow:0 18px 44px rgba(34,48,83,.16),inset 0 1px 0 rgba(255,255,255,.1);
      }
      .hero-meta { color:#b9e9df; border-color:rgba(185,233,223,.28); }
      .surface,div[data-testid="stMetric"] {
        border-color:#e1e7f0;
        box-shadow:0 7px 22px rgba(30,48,82,.045);
      }
      .surface-title { color:#243958; }
      .workflow-index { background:linear-gradient(140deg,#edf0ff,#e7f7f4);border-color:#dce3fb;color:#536bd0; }
      .feature-icon { background:linear-gradient(140deg,#edf0ff,#e7f7f4);color:#536bd0; }
      div[data-testid="stMetricValue"] { color:#344f9a; }
      div[data-testid="stMetricLabel"] { color:#718096; }
      .chat-welcome { background:radial-gradient(ellipse at 50% 0%,rgba(83,107,208,.09),transparent 48%),#fff; }
      .chat-orb { background:linear-gradient(145deg,#e9edff,#e4f7f2);border-color:#dbe4fa;color:#526bd0; }
      .chat-prompt { border-color:#e3e8f1;transition:border-color .18s ease,box-shadow .18s ease,transform .18s ease; }
      .chat-prompt:hover { border-color:#c5d0f2;box-shadow:0 7px 18px rgba(60,82,145,.08);transform:translateY(-1px); }
      .chat-prompt b { color:#30466c; }
      .stButton > button[kind="primary"],[data-testid="stFormSubmitButton"] button {
        background:linear-gradient(110deg,#4867ce 0%,#536fcf 48%,#159b98 120%);
        border:0;box-shadow:0 7px 18px rgba(69,99,199,.2);
      }
      .stButton > button[kind="primary"]:hover,[data-testid="stFormSubmitButton"] button:hover {
        background:linear-gradient(110deg,#3c59bd,#148b8a);
        box-shadow:0 9px 22px rgba(69,99,199,.26);
      }
      .stButton > button:focus-visible,input:focus-visible,textarea:focus-visible {
        outline:3px solid rgba(83,107,208,.28) !important;outline-offset:2px;
      }
      div[data-baseweb="tab-list"],div[role="radiogroup"] {
        border-color:#dfe5f0;background:rgba(255,255,255,.92);
      }
      button[data-baseweb="tab"][aria-selected="true"],
      div[role="radiogroup"] > label:has(input:checked) {
        background:linear-gradient(110deg,#354e9b 0%,#536bc9 64%,#168f91 125%);
        border-color:rgba(83,107,201,.25);
      }
      [data-testid="stFileUploader"] {
        border-color:#aebce7;
        background:linear-gradient(145deg,#fcfcff,#f3f7fb);
      }
      [data-testid="stExpander"],[data-testid="stAlert"] { border-color:#e1e7f0; }
      [data-testid="stCode"] { background:#f7f8fc; }
      [data-testid="stSidebar"] {
        background:linear-gradient(160deg,#17253e 0%,#26385a 58%,#174b55 115%) !important;
      }
      [data-testid="stSidebar"] .side-label { color:#a8b8e8 !important; }
      [data-testid="stSidebar"] .side-foot { color:#b9c7d8 !important; }
      .brand-symbol { background:linear-gradient(145deg,#667be0,#159b98); }
      @media (prefers-reduced-motion:reduce) {
        .chat-prompt,.surface,.stButton > button { transition:none !important; }
        .chat-prompt:hover,.surface:hover { transform:none !important; }
      }
</style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
    else:
        st.markdown(
            '<div class="brand-lockup"><div class="brand-symbol">◈</div>'
            '<div><div class="brand-name">M2AI</div><div class="brand-caption">DOCUMENT INTELLIGENCE</div></div></div>',
            unsafe_allow_html=True,
        )
    st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
    st.caption("Technical knowledge environment")
    st.divider()
    st.markdown('<div class="side-label">Available modules</div>', unsafe_allow_html=True)
    st.markdown("◫  Document ingestion")
    st.markdown("▤  Table extraction")
    st.markdown("◈  Diagram inspection")
    st.markdown("⌘  LangChain indexing")
    st.divider()
    st.markdown("Signed in as **" + st.session_state["authenticated_user"] + "**")
    if st.button("Sign out", use_container_width=True):
        st.session_state["authenticated_user"] = None
        cookie_manager.delete(REMEMBER_COOKIE)
        st.rerun()
    st.markdown('<div class="side-label">Environment</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-foot">MVP DEVELOPMENT<br/>Cloud workspace · Streamlit</div>', unsafe_allow_html=True)


st.markdown(
    '<div class="topline"><div class="eyebrow">M2AI &nbsp; / &nbsp; KNOWLEDGE WORKSPACE</div>'
    '<div class="live-chip"><span class="live-dot"></span> DEVELOPMENT BUILD</div></div>',
    unsafe_allow_html=True,
)
brand_col, title_col = st.columns([1, 4], vertical_alignment="center")
with brand_col:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=150)
with title_col:
    st.title("Document Intelligence")
st.markdown(
    '<div style="color:#718096;font-size:.98rem;max-width:790px;margin-top:-.35rem;">'
    'A focused workspace for transforming technical documentation into structured, searchable knowledge.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-panel"><div class="hero-title">Make every technical document usable knowledge.</div>'
    '<div class="hero-copy">Ingest engineering manuals, inspect extracted text, tables and diagrams, '
    'then prepare high-quality content for semantic retrieval and grounded question answering.</div>'
    '<div class="hero-meta">PDF &nbsp;·&nbsp; DOCX &nbsp;·&nbsp; LANGCHAIN &nbsp;·&nbsp; FAISS</div></div>',
    unsafe_allow_html=True,
)

active_menu = st.radio(
    "Workspace navigation",
    ["ℹ️  About", "📁  Document workspace", "💬  Chat", "🔎  Keyword Search", "🧭  Multimodal Retrieval", "⚙️  Settings"],
    horizontal=True,
    label_visibility="collapsed",
    key="workspace_menu",
)

if active_menu == "ℹ️  About":
    st.markdown('<div class="section-kicker">ABOUT M2AI</div>', unsafe_allow_html=True)
    st.subheader("Technical Document Intelligence")
    st.markdown(
        '<div class="section-intro">A retrieval-augmented knowledge workspace for engineering manuals. '
        'M2AI turns technical documents into traceable text, table and image assets, then retrieves relevant evidence '
        'to support grounded answers.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### System at a glance")
    overview_cols = st.columns(3)
    overview_cols[0].metric("Document formats", "PDF · DOCX")
    overview_cols[1].metric("Evidence modalities", "Text · Tables · Images")
    overview_cols[2].metric("Answer style", "Streaming · Cited")

    st.markdown("### What the system does")
    capability_cards = [
        ("01", "Document ingestion", "Accepts PDF and DOCX manuals, plus standalone JPG/PNG image uploads. Ingestion is fingerprint-aware to avoid reprocessing unchanged content."),
        ("02", "Structured extraction", "Extracts PDF text with PyMuPDF, tables primarily with pdfplumber and a PyMuPDF fallback, and DOCX paragraphs/tables with python-docx."),
        ("03", "Independent evidence stores", "Maintains separate text, structured-table and original-image assets with source metadata such as document name, page and figure context."),
        ("04", "Hybrid retrieval", "Combines FAISS semantic similarity with BM25 lexical retrieval for chat evidence. Text, tables and images can also be retrieved through separate modality-specific paths."),
        ("05", "Grounded chat", "Uses a LangChain prompt-and-model pipeline, conversation context, streaming output and source labels such as [S1]. The assistant is instructed to disclose missing or conflicting evidence."),
        ("06", "Persistent workspace", "Uses Neon-managed PostgreSQL for the persistent asset registry and stores/reloads the FAISS index through the configured cloud persistence path."),
    ]
    for row_start in range(0, len(capability_cards), 2):
        cols = st.columns(2)
        for col, item in zip(cols, capability_cards[row_start:row_start + 2]):
            number, heading, description = item
            with col:
                st.markdown(
                    f'<div class="surface"><div class="workflow-index">{number}</div>'
                    f'<div class="surface-title">{heading}</div>'
                    f'<div class="surface-copy">{description}</div></div>',
                    unsafe_allow_html=True,
                )

    st.markdown("### Models and frameworks")
    model_col, framework_col = st.columns(2)
    with model_col:
        st.markdown('<div class="surface"><div class="surface-title">AI models and retrieval engines</div>'
                    '<div class="surface-copy">Runtime configuration is read from Streamlit Secrets or environment variables. Secret values are never displayed here.</div></div>', unsafe_allow_html=True)
        st.markdown(f"**Chat model**  \\n\u0060{settings.chat_model or 'gpt-4o-mini (application default)'}\u0060")
        st.caption("OpenAI chat model through LangChain ChatOpenAI. The model name can be overridden with OPENAI_CHAT_MODEL.")
        st.markdown(f"**Embedding model**  \\n\u0060{settings.embedding_model}\u0060")
        st.caption("OpenAIEmbeddings creates document/query vectors for the FAISS semantic index.")
        st.markdown("**Retrieval**")
        st.write("FAISS semantic similarity + BM25 keyword matching; image retrieval currently uses lexical BM25.")
    with framework_col:
        st.markdown('<div class="surface"><div class="surface-title">Application and data stack</div>'
                    '<div class="surface-copy">Core libraries and infrastructure used by the current implementation.</div></div>', unsafe_allow_html=True)
        st.markdown(
            "- **Frontend:** Streamlit\n"
            "- **RAG orchestration:** LangChain Core, Text Splitters and Community integrations\n"
            "- **Vector store:** FAISS (CPU)\n"
            "- **PDF processing:** PyMuPDF and pdfplumber\n"
            "- **DOCX processing:** python-docx\n"
            "- **Image validation:** Pillow\n"
            "- **Persistence:** Neon PostgreSQL, SQLAlchemy and psycopg\n"
            "- **Cloud object integration:** boto3"
        )

    st.markdown("### Current runtime parameters")
    parameter_cols = st.columns(4)
    parameter_cols[0].metric("Chunk size", f"{settings.chunk_size:,}", help="Characters per text chunk.")
    parameter_cols[1].metric("Chunk overlap", f"{settings.chunk_overlap:,}", help="Overlap between adjacent chunks.")
    parameter_cols[2].metric("Retrieval top-k", str(settings.retrieval_top_k))
    parameter_cols[3].metric("Upload limit", f"{settings.max_upload_size_mb} MB")

    st.markdown("### Evidence flow")
    st.code(
        "PDF / DOCX / JPG / PNG upload\n"
        "        ↓\n"
        "Extraction and normalization\n"
        "        ↓\n"
        "Separate text · table · original-image assets\n"
        "        ↓\n"
        "LangChain chunking + OpenAI embeddings → FAISS\n"
        "BM25 lexical indexes → text / table / image retrieval\n"
        "        ↓\n"
        "Hybrid evidence selection → LangChain chat model\n"
        "        ↓\n"
        "Streaming answer + source citations",
        language="text",
    )

    st.markdown("### Engineering principles")
    principle_cols = st.columns(3)
    with principle_cols[0]:
        st.markdown('<div class="surface"><div class="surface-title">Evidence before answers</div><div class="surface-copy">Responses should be grounded in retrieved manual content. Unsupported specifications and procedures must not be invented.</div></div>', unsafe_allow_html=True)
    with principle_cols[1]:
        st.markdown('<div class="surface"><div class="surface-title">Preserve original figures</div><div class="surface-copy">Retrieved technical images are original extracted or uploaded assets, linked to their source metadata—not AI-generated substitutes.</div></div>', unsafe_allow_html=True)
    with principle_cols[2]:
        st.markdown('<div class="surface"><div class="surface-title">Traceability</div><div class="surface-copy">Evidence records retain source and location metadata so users can return to the originating manual or page.</div></div>', unsafe_allow_html=True)

    with st.expander("Current scope and implementation notes"):
        st.markdown(
            "- PDF text and table extraction and DOCX paragraph/table extraction are implemented.\n"
            "- Embedded raster images are extracted from PDF and DOCX; standalone JPG/PNG uploads are supported.\n"
            "- Chat uses hybrid FAISS + BM25 evidence retrieval and streams generated answers with source citations.\n"
            "- Image retrieval currently ranks captions, labels and metadata lexically (BM25). The semantic image encoder/vector-index interfaces are extension points, not an active image-embedding pipeline.\n"
            "- Scanned-page OCR is not part of the current extraction path. PDF vector drawings are optional diagram candidates and are not equivalent to full vector-document understanding.\n"
            "- Actual model availability, API quota and database connectivity depend on the deployment secrets and external services."
        )
    st.caption("M2AI Document Intelligence · Technical knowledge workspace · MVP development")

elif active_menu == "📁  Document workspace":
    render_upload_section()

elif active_menu == "💬  Chat":
    render_chat()

elif active_menu == "🔎  Keyword Search":
    render_keyword_search()

elif active_menu == "🧭  Multimodal Retrieval":
    render_multimodal_retrieval()

elif active_menu == "⚙️  Settings":
    st.markdown('<div class="section-kicker">SYSTEM CONFIGURATION</div>', unsafe_allow_html=True)
    st.subheader("Models and retrieval")
    st.markdown('<div class="section-intro">Current application parameters. Secret values are never displayed.</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="surface"><div class="surface-title">Embedding model</div><div class="surface-copy">Converts document content into vectors for semantic retrieval.</div></div>', unsafe_allow_html=True)
        st.code(settings.embedding_model, language="text")
        st.markdown("**Chunk size**")
        st.write(f"{settings.chunk_size:,} characters")
        st.markdown("**Chunk overlap**")
        st.write(f"{settings.chunk_overlap:,} characters")
    with right:
        st.markdown('<div class="surface"><div class="surface-title">Chat model</div><div class="surface-copy">Reserved for the LangChain question-answering pipeline.</div></div>', unsafe_allow_html=True)
        st.code(settings.chat_model or "Not configured", language="text")
        st.markdown("**Retrieval top-k**")
        st.write(settings.retrieval_top_k)
        st.markdown("**Maximum upload size**")
        st.write(f"{settings.max_upload_size_mb} MB")
    st.markdown("### API configuration")
    if settings.openai_api_key:
        st.success("OpenAI API key is present in the app configuration.")
        st.caption("Presence alone does not confirm that the key is valid or that API billing/access is enabled.")
        if st.button("Verify OpenAI Embeddings Connection", type="primary"):
            try:
                from langchain_openai import OpenAIEmbeddings
                with st.spinner("Sending a small test request to the configured embedding model..."):
                    client = OpenAIEmbeddings(
                        model=settings.embedding_model,
                        api_key=settings.openai_api_key,
                    )
                    test_vector = client.embed_query(
                        "M2AI Document RAG connection verification."
                    )
                if test_vector and all(isinstance(value, (int, float)) for value in test_vector):
                    st.session_state["openai_embeddings_verified"] = True
                    st.session_state["openai_embeddings_dimensions"] = len(test_vector)
                    st.success(
                        f"Connection verified. Model: {settings.embedding_model} · "
                        f"Vector dimensions: {len(test_vector):,}."
                    )
                else:
                    st.session_state["openai_embeddings_verified"] = False
                    st.error("The API returned an unexpected embedding response.")
            except Exception as exc:
                st.session_state["openai_embeddings_verified"] = False
                st.error(
                    "OpenAI verification failed. Check that the key is valid, the "
                    "embedding model is available, and API billing/usage is enabled. "
                    f"Error: {type(exc).__name__}: {exc}"
                )
        if st.session_state.get("openai_embeddings_verified"):
            st.caption(
                "Successful verification in this session · "
                f"{st.session_state.get('openai_embeddings_dimensions', 0):,} dimensions."
            )
    else:
        st.warning("OpenAI API key is not configured. Add it through Streamlit Cloud → App settings → Secrets. Never commit API keys to GitHub.")

st.divider()
st.markdown(
    '<div style="display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;color:#8a98a8;font-size:.72rem;">'
    '<span>M2AI DOCUMENT INTELLIGENCE</span><span>Technical knowledge workspace · Development preview</span></div>',
    unsafe_allow_html=True,
)
