"""Dedicated keyword-search workspace tab."""
import streamlit as st

from services.asset_store import get_registry
from services.keyword_search import search_keyword_assets
from services.persistence import load_registry_items, storage_configured


def render_keyword_search() -> None:
    """Search saved document text and extracted tables without model/API calls."""
    st.markdown('<div class="section-kicker">TECHNICAL BM25 RETRIEVAL</div>', unsafe_allow_html=True)
    st.subheader("Keyword search")
    st.markdown(
        '<div class="section-intro">Search saved technical-manual text and extracted table rows. '
        'BM25 ranks results using term rarity, frequency and passage length; common voltage '
        'notation and selected technical synonyms are normalized locally.</div>',
        unsafe_allow_html=True,
    )

    # The user may open this tab before visiting Document workspace. Restore
    # durable assets here too, so the search tab works independently.
    if storage_configured() and not st.session_state.get("rag_assets_restored"):
        try:
            durable = load_registry_items()
            registry = get_registry(st.session_state)
            for collection in ("text", "tables", "images"):
                for asset_id, item in durable[collection].items():
                    registry[collection].setdefault(asset_id, item)
            st.session_state["rag_assets_restored"] = True
            st.caption(
                f"Loaded {sum(len(items) for items in durable.values())} saved asset(s) "
                "from persistent storage."
            )
        except Exception as exc:
            st.error(f"Could not restore saved assets: {exc}")

    with st.container(border=True):
        st.caption("BM25 keyword search · No API required")
        query_col, limit_col = st.columns([4, 1])
        with query_col:
            keyword_query = st.text_input(
                "Search by keyword or technical phrase",
                placeholder="e.g. UHF antenna, 28 VDC, connector pin",
                key="rag_keyword_query",
            )
        with limit_col:
            keyword_limit = st.selectbox(
                "Maximum results",
                [5, 10, 20],
                index=1,
                key="rag_keyword_limit",
            )
        if st.button("Search documents", key="run_keyword_search", type="primary"):
            if not keyword_query.strip():
                st.warning("Enter a keyword or phrase first.")
                st.session_state.pop("rag_keyword_results", None)
            else:
                registry = get_registry(st.session_state)
                results = search_keyword_assets(registry, keyword_query, limit=keyword_limit)
                st.session_state["rag_keyword_results"] = results
                st.session_state["rag_keyword_last_query"] = keyword_query

    if "rag_keyword_results" in st.session_state:
        keyword_results = st.session_state["rag_keyword_results"]
        if keyword_results:
            st.markdown(f"**{len(keyword_results)} matching result(s)**")
            for rank, result in enumerate(keyword_results, start=1):
                metadata = result["metadata"]
                source = metadata.get("source", metadata.get("filename", "Saved document"))
                page = metadata.get("page")
                heading = f"Result {rank} · {source}"
                if page is not None:
                    heading += f" · Page {page}"
                heading += f" · {result['unit_type'].title()}"
                with st.expander(heading, expanded=(rank == 1)):
                    if metadata.get("caption"):
                        st.caption(metadata["caption"])
                    if result.get("matched_row"):
                        st.caption("Matching table row (with column headings)")
                        st.write(result["matched_row"])
                    else:
                        st.write(result["snippet"])
                    st.caption(
                        f"Matched terms: {', '.join(result['matched_terms'])} · "
                        f"BM25 score: {result['score']:.4f}"
                    )
        else:
            st.info("No keyword matches found in the saved text or tables.")

    st.info(
        "BM25 is lexical retrieval: it improves ranking and technical-term matching, "
        "but does not infer intent like an embedding-based semantic search system. "
        "For meaning-based retrieval, use the semantic indexing workflow in Document workspace."
    )
