"""Unified multimodal retrieval workspace."""
import streamlit as st

from services.asset_store import get_registry
from services.multimodal_retrieval import retrieve_all
from services.persistence import load_registry_items, storage_configured


def _restore_assets() -> None:
    if not storage_configured() or st.session_state.get("rag_assets_restored"):
        return
    durable = load_registry_items()
    registry = get_registry(st.session_state)
    for collection in ("text", "tables", "images"):
        for asset_id, item in durable[collection].items():
            registry[collection].setdefault(asset_id, item)
    st.session_state["rag_assets_restored"] = True


def render_multimodal_retrieval() -> None:
    """Run text, table, and original-image pipelines and show combined evidence."""
    st.markdown('<div class="section-kicker">INDEPENDENT MULTIMODAL RETRIEVAL</div>', unsafe_allow_html=True)
    st.subheader("Unified retrieval")
    st.markdown(
        '<div class="section-intro">Search text passages, structured table rows, and original '
        'images/diagram candidates independently, then inspect a combined evidence list with '
        'source-document and page references. Retrieval is local and does not call an LLM.</div>',
        unsafe_allow_html=True,
    )
    try:
        _restore_assets()
    except Exception as exc:
        st.error(f"Could not restore persistent assets: {exc}")
        return

    registry = get_registry(st.session_state)
    counts = {
        "Text": len(registry["text"]),
        "Tables": len(registry["tables"]),
        "Images & diagrams": len(registry["images"]),
    }
    metric_cols = st.columns(3)
    for col, (label, count) in zip(metric_cols, counts.items()):
        col.metric(label, count)

    with st.container(border=True):
        query_col, limit_col = st.columns([4, 1])
        with query_col:
            query = st.text_input(
                "Search all evidence types",
                placeholder="e.g. UHF antenna connection, 28 VDC input, radio block diagram",
                key="multimodal_retrieval_query",
            )
        with limit_col:
            limit = st.selectbox("Per type", [3, 5, 10, 20], index=1, key="multimodal_retrieval_limit")
        run = st.button("Retrieve evidence", type="primary", key="run_multimodal_retrieval")

    if run:
        if not query.strip():
            st.warning("Enter a technical query first.")
            st.session_state.pop("multimodal_retrieval_results", None)
        else:
            results = retrieve_all(registry, query, limit_per_type=limit)
            st.session_state["multimodal_retrieval_results"] = results
            st.session_state["multimodal_retrieval_last_query"] = query

    results = st.session_state.get("multimodal_retrieval_results")
    if results is None:
        st.info("Run a search to retrieve text, tables, and original images together.")
        return

    text_col, table_col, image_col = st.columns(3)
    text_col.metric("Text matches", len(results["text"]))
    table_col.metric("Table matches", len(results["tables"]))
    image_col.metric("Image matches", len(results["images"]))

    st.markdown("### Combined evidence")
    if not results["combined"]:
        st.info("No matching evidence was found in the saved asset collections.")
        return

    for rank, item in enumerate(results["combined"], start=1):
        reference = item["source_reference"]
        title = f"{rank}. {item['modality'].title()} · {reference['citation']}"
        with st.expander(title, expanded=(rank == 1)):
            if item["modality"] == "image":
                if item.get("content"):
                    st.image(item["content"], caption=item.get("image_kind", "Original image"))
                else:
                    st.warning("This image record has no stored binary content.")
                st.caption(
                    "Original image bytes are returned; no generated replacement is used. "
                    f"Format: {item.get('image_format', 'unknown')}."
                )
            elif item["modality"] == "table":
                if item.get("metadata", {}).get("caption"):
                    st.caption(item["metadata"]["caption"])
                st.markdown("**Matching row with column context**")
                st.write(item.get("matched_row", item.get("snippet", "")))
            else:
                st.write(item.get("snippet", item.get("content", "")))

            st.caption(
                f"Source: {reference['source']} · {reference['location_label']} · "
                f"BM25: {item['score']:.4f} · Cross-type normalized score: "
                f"{item['normalized_score']:.3f}"
            )
            if item.get("matched_terms"):
                st.caption("Matched terms: " + ", ".join(item["matched_terms"]))

    with st.expander("Pipeline-specific results", expanded=False):
        for heading, key in (("Text retrieval", "text"), ("Structured table retrieval", "tables"), ("Original image retrieval", "images")):
            st.markdown(f"**{heading}: {len(results[key])} result(s)**")
            for item in results[key]:
                st.write(f"- {item['source_reference']['citation']} · BM25 {item['score']:.4f}")
