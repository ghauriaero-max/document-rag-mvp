"""Document upload, validation, and extraction interface."""

import streamlit as st
import fitz
from hashlib import sha256
from time import perf_counter

from config import settings
from services.extraction import extract_document
from services.asset_store import register_images, register_units, registry_counts, get_registry
from services.persistence import (
    storage_configured,
    save_registry_item,
    save_registry_items,
    mark_document_processed,
    is_document_processed,
    save_source_document,
)
from services.session_cache import (
    get_storage_health,
    restore_workspace,
    restore_faiss_index,
    mark_workspace_cache_fresh,
)
from services.image_extraction import (
    extract_document_images,
    extract_pdf_vector_diagrams,
    extract_standalone_image,
)
from services.indexing import (
    build_langchain_documents,
    update_faiss_vector_store,
    retrieve_similar_documents,
    save_faiss_index,
    load_faiss_index,
)
from utils.validators import validate_document


def _table_records(table_data: list[list[str]]) -> list[dict[str, str]]:
    """Convert extracted table rows into records for a real Streamlit table."""
    if not table_data:
        return []

    if len(table_data) > 1:
        raw_headers = table_data[0]
        data_rows = table_data[1:]
    else:
        raw_headers = [f"Column {index + 1}" for index in range(len(table_data[0]))]
        data_rows = table_data

    headers: list[str] = []
    used: set[str] = set()
    for index, header in enumerate(raw_headers):
        base = header.strip() or f"Column {index + 1}"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base} ({suffix})"
            suffix += 1
        headers.append(candidate)
        used.add(candidate)

    records: list[dict[str, str]] = []
    for row in data_rows:
        padded = row + [""] * max(0, len(headers) - len(row))
        records.append({header: padded[index] for index, header in enumerate(headers)})
    return records



def _render_pdf_page_preview(pdf_bytes: bytes, page_number: int) -> bytes | None:
    """Render one original PDF page for side-by-side extraction review."""
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
            if page_number < 1 or page_number > len(document):
                return None
            page = document[page_number - 1]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2), alpha=False)
            return pixmap.tobytes("png")
    except Exception:
        return None


def _render_extraction_quality_review(
    filename: str,
    pdf_bytes: bytes,
    images: list,
) -> None:
    """Compare extracted image regions with original PDF pages and collect session feedback."""
    if not images:
        return

    st.markdown("### Extraction quality review")
    st.caption(
        "Compare each extracted candidate with its original PDF page. "
        "Your accept/reject selections are temporary and reset when the session ends."
    )

    accepted = 0
    rejected = 0
    undecided = 0

    for index, extracted_image in enumerate(images, start=1):
        metadata = extracted_image.metadata
        pages = metadata.get("pages", [])
        page_number = pages[0] if pages else None
        kind = (
            "Vector diagram candidate"
            if metadata.get("extractor") == "pymupdf_vector_region"
            else "Embedded raster image"
        )
        title = f"{kind} {index}"
        if page_number:
            title += f" — PDF page {page_number}"

        with st.expander(title, expanded=False):
            if page_number:
                original_page = _render_pdf_page_preview(pdf_bytes, page_number)
                left, right = st.columns(2)
                with left:
                    st.caption(f"Original PDF page {page_number}")
                    if original_page:
                        st.image(original_page, use_container_width=True)
                    else:
                        st.warning("Could not render the original PDF page.")
                with right:
                    st.caption("Extracted region/image")
                    st.image(extracted_image.content, use_container_width=True)
            else:
                st.image(extracted_image.content, use_container_width=True)

            st.caption(
                f"Extractor: {metadata.get('extractor', 'unknown')} | "
                f"Dimensions: {metadata.get('width', 'unknown')} × "
                f"{metadata.get('height', 'unknown')} | "
                f"SHA-256: {metadata.get('sha256', 'not available')[:16]}"
            )

            review_key = f"quality_review::{filename}::{metadata.get('sha256', index)}"
            choice = st.radio(
                "Candidate quality",
                ["Not reviewed", "Accept", "Reject"],
                key=review_key,
                horizontal=True,
            )
            if choice == "Accept":
                accepted += 1
            elif choice == "Reject":
                rejected += 1
            else:
                undecided += 1

    st.write(
        f"Review summary: **{accepted} accepted**, "
        f"**{rejected} rejected**, **{undecided} not reviewed**."
    )


def render_upload_section() -> None:
    """Render upload validation and a text, table, and image extraction preview."""
    st.markdown('<div class="section-kicker">DOCUMENT INGESTION</div>', unsafe_allow_html=True)
    st.markdown("""
    <style>
      [data-testid="stFileUploader"] { margin-top:-.25rem; }
      [data-testid="stFileUploader"] section { padding:.55rem .7rem; }
      [data-testid="stMetric"] { min-height:88px !important; padding:.75rem .9rem !important; }
      [data-testid="stExpander"] { margin:.35rem 0; }
    </style>
    """, unsafe_allow_html=True)
    st.subheader("Document workspace")
    st.caption(
        f"Upload technical manuals, inspect extracted knowledge units, and prepare "
        f"documents for semantic search. PDF and DOCX · Up to {settings.max_upload_size_mb} MB per file."
    )
    st.markdown(
        '<div class="info-card"><h4>Supported document formats</h4>'
        '<p>PDF manuals · DOCX documents · Text · Structured tables · Embedded images · Vector diagram candidates</p></div>',
        unsafe_allow_html=True,
    )

    if storage_configured():
        healthy, health_message = get_storage_health(st.session_state)
        if healthy:
            st.success("Persistent storage: connected")
            try:
                restore_summary = restore_workspace(
                    st.session_state,
                    include_source_documents=True,
                )
                if restore_summary["assets_restored"] or restore_summary["source_documents_restored"]:
                    st.caption(
                        f"Workspace cache ready · {restore_summary['asset_count']} extracted asset(s) · "
                        f"{restore_summary['source_document_count']} original document(s)."
                    )
            except Exception as exc:
                st.error(f"Could not restore saved assets: {exc}")
        else:
            st.error(health_message)
    else:
        st.warning(
            "Persistent storage is not configured. Assets will remain session-only until "
            "DATABASE_URL is added to Streamlit Secrets."
        )

    if storage_configured() and settings.openai_api_key:
        if restore_faiss_index(st.session_state):
            st.caption(
                f"FAISS index available · {st.session_state.get('rag_indexed_chunk_count', 0)} chunks."
            )
        elif st.session_state.get("rag_faiss_restore_error"):
            st.warning(
                "Saved FAISS index could not be restored: "
                + st.session_state["rag_faiss_restore_error"]
            )

    # Three equal-width tiles. The third tile is rendered after extraction so
    # newly uploaded content is available when the index button is used.
    source_col, image_col, index_col = st.columns(3, gap="medium")
    with source_col:
        st.markdown("### 01 · Source documents")
        with st.container(border=True):
            st.markdown('<div class="section-kicker">DOCUMENT INGESTION</div>', unsafe_allow_html=True)
            st.subheader("Source documents")
            st.caption("Upload PDF or DOCX technical manuals.")
            uploaded_files = st.file_uploader(
                "Upload PDF or DOCX manuals",
                type=["pdf", "docx"],
                accept_multiple_files=True,
                help="Original source files are saved in PostgreSQL when connected.",
            )
    with image_col:
        st.markdown("### 02 · Standalone images")
        with st.container(border=True):
            st.markdown('<div class="section-kicker">IMAGE INGESTION</div>', unsafe_allow_html=True)
            st.subheader("Standalone images")
            st.caption("Upload Original image assets.")
            uploaded_images = st.file_uploader(
                "Upload JPG or PNG diagrams",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="standalone_image_uploader",
                help=f"Maximum {settings.max_upload_size_mb} MB per image.",
            )

    image_assets = st.session_state.setdefault("rag_image_assets", {})
    if uploaded_images:
        for uploaded_image in uploaded_images:
            try:
                asset = extract_standalone_image(
                    uploaded_image.getvalue(),
                    uploaded_image.name,
                    max_size_mb=settings.max_upload_size_mb,
                )
                fingerprint = asset.metadata["sha256"]
                if fingerprint not in image_assets:
                    image_assets[fingerprint] = asset
                    register_images(st.session_state, [asset])
                    if storage_configured():
                        save_registry_item("images", get_registry(st.session_state)["images"][fingerprint])
                    mark_workspace_cache_fresh(st.session_state, assets=True)
                    st.success(f"Added image asset: {uploaded_image.name}")
                else:
                    st.info(f"Already added; duplicate skipped: {uploaded_image.name}")
            except ValueError as exc:
                st.error(f"{uploaded_image.name}: {exc}")

    # Vision analysis is deferred and user-triggered to control API usage and ingestion time.
    registry = get_registry(st.session_state)
    pending_image_items = [
        (asset_id, item)
        for asset_id, item in registry["images"].items()
        if not (item.get("metadata") or {}).get("description")
    ]
    with st.expander("Optional · Generate searchable image descriptions", expanded=False):
        st.caption(
            "Use the configured OpenAI vision model to describe uploaded and extracted images. "
            "Descriptions are stored as searchable metadata linked to each original image. "
            "Original image bytes remain unchanged."
        )
        if not settings.openai_api_key:
            st.info("Add OPENAI_API_KEY in Streamlit Secrets to enable image analysis.")
        elif pending_image_items:
            st.caption(
                f"{len(pending_image_items)} image(s) await analysis. "
                "Each run processes up to 10 images to keep API usage controlled."
            )
            if st.button(
                "Analyze next 10 images",
                type="primary",
                key="analyze_pending_image_assets",
            ):
                from services.image_captioning import describe_image

                analyzed = 0
                failures = 0
                batch = pending_image_items[:10]
                with st.status("Analyzing images with the vision model...", expanded=True) as status:
                    for asset_id, item in batch:
                        metadata = dict(item.get("metadata") or {})
                        source_name = metadata.get("source", asset_id[:12])
                        try:
                            description = describe_image(
                                item.get("content", b""),
                                item.get("image_format", "png"),
                            )
                            metadata["description"] = description
                            metadata["description_model"] = settings.chat_model or "gpt-4o-mini"
                            metadata["description_status"] = "complete"
                            if storage_configured():
                                updated_item = {**item, "metadata": metadata}
                                save_registry_item("images", updated_item)
                            item["metadata"] = metadata
                            image_asset = image_assets.get(asset_id)
                            if image_asset is not None:
                                image_asset.metadata.update(metadata)
                            analyzed += 1
                            status.write(f"Described: {source_name}")
                        except Exception as exc:
                            failures += 1
                            status.write(f"Could not analyze {source_name}: {exc}")
                    mark_workspace_cache_fresh(st.session_state, assets=True)
                    status.update(
                        label=f"Image analysis complete · {analyzed} succeeded · {failures} failed",
                        state="complete" if failures == 0 else "error",
                    )
                st.rerun()
        else:
            st.success("All stored images have searchable descriptions.")

    st.markdown("### 04 · Document & image library")
    with st.container(border=True):
        st.markdown('<div class="section-kicker">ASSET LIBRARY</div>', unsafe_allow_html=True)
        st.subheader("Document & image library")
        st.caption("Browse saved source documents and original image assets in one place.")
        saved_documents = st.session_state.get("rag_source_documents", {})
        with st.expander(f"Document library · {len(saved_documents)} stored source file(s)", expanded=False):
            if saved_documents:
                for document_id, document in saved_documents.items():
                    metadata = document["metadata"]
                    filename = metadata.get("filename", metadata.get("source", "source-document"))
                    doc_col, action_col = st.columns([4, 1], vertical_alignment="center")
                    with doc_col:
                        st.markdown(f"**{filename}**")
                        st.caption(f"{metadata.get('file_type', '').upper()} · {metadata.get('size_bytes', 0) / (1024 * 1024):.2f} MB")
                    with action_col:
                        st.download_button("Download", data=document["content"], file_name=filename, mime=("application/pdf" if metadata.get("file_type") == "pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"), key=f"download_source_{document_id}", use_container_width=True)
            else:
                st.caption("No source documents saved yet.")
        with st.expander(f"Image library · {len(image_assets)} unique asset(s)", expanded=False):
            if image_assets:
                preview_columns = st.columns(min(4, len(image_assets)))
                for image_index, asset in enumerate(image_assets.values()):
                    with preview_columns[image_index % len(preview_columns)]:
                        st.image(asset.content, caption=f"{asset.metadata.get('source', 'Image asset')} · {asset.metadata.get('width', '?')} × {asset.metadata.get('height', '?')} px", use_container_width=True)
                        digest = asset.metadata.get("sha256", asset.metadata.get("asset_id", ""))
                        if digest:
                            st.caption(f"SHA-256: {digest[:12]}")
            else:
                st.caption("No image assets saved yet.")

    if not uploaded_files:
        if not uploaded_images and not image_assets:
            st.info("Select PDF/DOCX documents or upload standalone JPG/PNG image assets.")
        st.info("You can build or restore the semantic index below using documents already saved in PostgreSQL.")

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) selected for processing**")

        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.getvalue()
            document_id = sha256(file_bytes).hexdigest()
            processed_in_session = st.session_state.setdefault("rag_processed_documents", set())
            if document_id in processed_in_session:
                st.info(f"{uploaded_file.name}: already extracted in this session; skipping repeat processing.")
                continue
            if storage_configured() and is_document_processed(document_id):
                processed_in_session.add(document_id)
                st.info(f"{uploaded_file.name}: this exact file was already extracted and saved; skipping repeat processing.")
                continue
            validation = validate_document(
                filename=uploaded_file.name,
                content=file_bytes,
                max_size_mb=settings.max_upload_size_mb,
            )

            with st.container(border=True):
                st.markdown(f"### {uploaded_file.name}")
                st.caption(f"DOCUMENT · {uploaded_file.size / (1024 * 1024):.2f} MB")

                if not validation.valid:
                    st.error(validation.message)
                    continue

                st.success(validation.message)

                source_documents = st.session_state.setdefault("rag_source_documents", {})
                source_documents[document_id] = {
                    "asset_id": document_id,
                    "metadata": {
                        "source": uploaded_file.name,
                        "filename": uploaded_file.name,
                        "file_type": uploaded_file.name.rsplit(".", 1)[-1].lower(),
                        "size_bytes": len(file_bytes),
                        "sha256": document_id,
                    },
                    "content": file_bytes,
                }
                if storage_configured():
                    try:
                        save_source_document(uploaded_file.name, file_bytes)
                        mark_workspace_cache_fresh(st.session_state, source_documents=True)
                        st.caption("Original source document saved to PostgreSQL.")
                    except Exception as exc:
                        st.error(f"Could not persist original source document: {exc}")
                        continue

                try:
                    extraction_started = perf_counter()
                    with st.status("Extracting document content...", expanded=True) as extraction_status:
                        st.write("Extracting text and structured tables...")
                        units = extract_document(uploaded_file.name, file_bytes)
                        for unit in units:
                            unit.metadata["document_sha256"] = document_id
                        extraction_status.update(label="Extracting embedded raster images...", state="running")
                        images = extract_document_images(uploaded_file.name, file_bytes, include_vector=False)
                        for image in images:
                            image.metadata["document_sha256"] = document_id
                        register_units(st.session_state, units)
                        register_images(st.session_state, images)
                        if storage_configured():
                            registry = get_registry(st.session_state)
                            for collection in ("text", "tables", "images"):
                                document_items = [
                                    item for item in registry[collection].values()
                                    if item.get("metadata", {}).get("document_sha256") == document_id
                                ]
                                save_registry_items(collection, document_items)
                            mark_document_processed(document_id, {
                                "source": uploaded_file.name,
                                "size_bytes": len(file_bytes),
                                "text_units": sum(unit.unit_type == "text" for unit in units),
                                "table_units": sum(unit.unit_type == "table" for unit in units),
                                "raster_images": len(images),
                            })
                        processed_in_session.add(document_id)
                        mark_workspace_cache_fresh(st.session_state, assets=True, source_documents=True)
                        extraction_status.update(label="Text, tables, and raster images extracted", state="complete")
                    st.caption(f"Ingestion completed in {perf_counter() - extraction_started:.1f} seconds.")
                except Exception as exc:
                    st.error(
                        "The file passed basic validation but could not be parsed. "
                        f"Details: {exc}"
                    )
                    continue

                text_units = [unit for unit in units if unit.unit_type == "text"]
                table_units = [unit for unit in units if unit.unit_type == "table"]

                raster_images = [
                    image for image in images
                    if image.metadata.get("extractor") != "pymupdf_vector_region"
                ]
                vector_diagrams = [
                    image for image in images
                    if image.metadata.get("extractor") == "pymupdf_vector_region"
                ]

                col1, col2, col3, col4, col5 = st.columns(5)
                asset_counts = registry_counts(st.session_state)
                col1.metric("Text units", len(text_units))
                col2.metric("Table units", len(table_units))
                col3.metric("Raster images", len(raster_images))
                col4.metric("Vector regions", len(vector_diagrams))
                col5.metric("Total text/table units", len(units))
                registry_label = (
                    "Persistent PostgreSQL registry"
                    if storage_configured()
                    else "Session-only asset registry"
                )
                registry_summary = (
                    f"{asset_counts['text']} text · "
                    f"{asset_counts['tables']} tables · "
                    f"{asset_counts['images']} original images/diagrams"
                )
                st.caption(f"{registry_label} · {registry_summary}")

                if not units and not images:
                    st.warning(
                        "No extractable text, tables, or embedded raster images were found. "
                        "Scanned PDFs may require OCR, which is not included yet."
                    )
                    continue

                with st.expander("Preview extracted content", expanded=False):
                    for index, unit in enumerate(units, start=1):
                        location = (
                            f"Page {unit.metadata['page']}"
                            if "page" in unit.metadata
                            else f"Item {index}"
                        )
                        heading = f"{unit.unit_type.title()} — {location}"
                        st.markdown(f"**{heading}**")

                        if unit.unit_type == "table" and unit.table_data:
                            caption = unit.metadata.get("caption")
                            if caption:
                                st.caption(caption)
                            records = _table_records(unit.table_data)
                            if records:
                                st.table(records)
                            else:
                                st.caption("The detected table did not contain displayable rows.")
                        else:
                            preview = unit.content
                            if len(preview) > 3000:
                                preview = preview[:3000] + "\n\n[Preview truncated]"
                            st.text(preview)

                    if images:
                        st.markdown("**Extracted images and diagram candidates**")
                        for image_index, extracted_image in enumerate(images, start=1):
                            metadata = extracted_image.metadata
                            if "pages" in metadata:
                                location = "PDF page(s): " + ", ".join(
                                    str(page) for page in metadata["pages"]
                                )
                            else:
                                location = f"DOCX image index: {metadata['image_indices'][0]}"
                            image_kind = (
                                "Vector diagram candidate"
                                if metadata.get("extractor") == "pymupdf_vector_region"
                                else "Embedded raster image"
                            )
                            dimensions = (
                                f"{metadata['width']} × {metadata['height']} px"
                                if metadata.get("width") and metadata.get("height")
                                else extracted_image.image_format.upper()
                            )
                            st.image(
                                extracted_image.content,
                                caption=f"{image_kind} {image_index} — {location} — {dimensions}",
                                use_container_width=True,
                            )

                    if uploaded_file.name.lower().endswith(".pdf") and images:
                        _render_extraction_quality_review(
                            uploaded_file.name,
                            file_bytes,
                            images,
                        )

    # Expensive vector drawing analysis is deliberately user-triggered.
    if saved_documents:
        with st.expander("Optional · Extract vector diagrams", expanded=False):
            st.caption("Vector-region detection can be CPU-intensive. Run it only for manuals where vector diagrams are needed.")
            for stored_id, stored_document in saved_documents.items():
                stored_meta = stored_document["metadata"]
                stored_name = stored_meta.get("filename", stored_meta.get("source", "manual.pdf"))
                if stored_meta.get("file_type") != "pdf":
                    continue
                if st.button(f"Extract vector diagrams · {stored_name}", key=f"vector_extract_{stored_id}"):
                    try:
                        with st.spinner(f"Detecting and rendering vector regions in {stored_name}..."):
                            vector_images = extract_pdf_vector_diagrams(
                                stored_document["content"], stored_name
                            )
                            for vector_image in vector_images:
                                vector_image.metadata["document_sha256"] = stored_id
                            added = register_images(st.session_state, vector_images)
                            image_assets = st.session_state.setdefault("rag_image_assets", {})
                            for vector_image in vector_images:
                                image_assets[vector_image.metadata["sha256"]] = vector_image
                            if storage_configured():
                                registry = get_registry(st.session_state)
                                batch = [
                                    registry["images"][image.metadata["sha256"]]
                                    for image in vector_images
                                    if image.metadata["sha256"] in registry["images"]
                                ]
                                save_registry_items("images", batch)
                            st.success(f"Vector extraction complete: {len(vector_images)} candidate(s), {added} new image asset(s).")
                    except Exception as exc:
                        st.error(f"Vector diagram extraction failed: {exc}")

    with index_col:
        st.markdown("### 03 · Vector Semantics")
        with st.container(border=True):
            st.markdown('<div class="section-kicker">SEMANTIC SEARCH PREPARATION</div>', unsafe_allow_html=True)
            st.subheader("Vector index")
            st.caption(
                "Build or restore a persistent FAISS index from saved text and tables. "
                "Text is chunked with LangChain; each table is kept as one knowledge unit."
            )
    
            if not settings.openai_api_key:
                st.warning(
                    "OpenAI API key is not configured. Add OPENAI_API_KEY in "
                    "Streamlit app Settings → Secrets, then restart/redeploy the app."
                )
            else:
                if st.button("Build Vector Index", type="primary"):
                    all_units = []
                    registry = get_registry(st.session_state)
                    from services.extraction import ExtractedUnit
    
                    for collection, unit_type in (("text", "text"), ("tables", "table")):
                        for item in registry[collection].values():
                            all_units.append(
                                ExtractedUnit(
                                    unit_type=unit_type,
                                    content=item.get("content", ""),
                                    metadata=dict(item.get("metadata", {})),
                                    table_data=item.get("table_data") if unit_type == "table" else None,
                                )
                            )
    
                    if all_units:
                        try:
                            with st.spinner("Checking existing chunk fingerprints and embedding only new content..."):
                                vector_store, indexing_stats = update_faiss_vector_store(
                                    all_units,
                                    vector_store=st.session_state.get("rag_vector_store"),
                                )
                                index_metadata = None
                                if indexing_stats["new_chunks"] > 0 or not st.session_state.get("rag_index_persisted"):
                                    index_metadata = save_faiss_index(vector_store)
                            st.session_state["rag_vector_store"] = vector_store
                            st.session_state["rag_index_persisted"] = True
                            mark_workspace_cache_fresh(st.session_state, index=True)
                            st.session_state["rag_indexed_document_count"] = len(st.session_state.get("rag_source_documents", {}))
                            st.session_state["rag_indexed_unit_count"] = len(all_units)
                            st.session_state["rag_indexed_chunk_count"] = len(vector_store.docstore._dict)
                            st.success(
                                f"Incremental indexing complete: {indexing_stats['new_chunks']} new chunks embedded; "
                                f"{indexing_stats['skipped_chunks']} existing/duplicate chunks skipped; "
                                f"{len(vector_store.docstore._dict)} total indexed chunks."
                            )
                            if index_metadata:
                                st.caption(f"Updated FAISS index saved to PostgreSQL · {index_metadata['size_bytes']:,} bytes.")
                            else:
                                st.caption("No new content detected; existing persistent embeddings were reused.")
                        except Exception as exc:
                            st.error(f"Indexing or persistence failed: {exc}")
                    else:
                        st.warning("No saved text or table assets are available. Upload and extract a manual first.")
    
                if "rag_vector_store" in st.session_state:
                    st.success(
                        f"A FAISS index is available with "
                        f"{st.session_state.get('rag_indexed_chunk_count', 0)} chunks."
                    )
    
        with st.expander("Test semantic retrieval", expanded=False):
                if "rag_vector_store" in st.session_state:
                    st.markdown("### Test semantic retrieval")
                    st.caption(
                        "Enter a question or technical phrase. LangChain will retrieve the "
                        "closest matching text chunks and tables from the current FAISS index."
                    )
                    retrieval_question = st.text_input(
                        "Search the indexed knowledge base",
                        placeholder="e.g. What are the connector pin assignments?",
                        key="rag_retrieval_question",
                    )
                    if st.button("Retrieve relevant passages", key="run_semantic_retrieval"):
                        if not retrieval_question.strip():
                            st.warning("Enter a question or search phrase first.")
                        else:
                            try:
                                with st.spinner("Searching the FAISS index..."):
                                    matches = retrieve_similar_documents(
                                        st.session_state["rag_vector_store"],
                                        retrieval_question,
                                    )
                                st.session_state["rag_last_retrieval"] = matches
                                st.session_state["rag_last_retrieval_query"] = retrieval_question
                            except Exception as exc:
                                st.error(f"Retrieval failed: {exc}")
        
                    if st.session_state.get("rag_last_retrieval"):
                        st.markdown("#### Retrieved source passages")
                        for rank, document in enumerate(st.session_state["rag_last_retrieval"], start=1):
                            metadata = document.metadata
                            source = metadata.get("source", metadata.get("filename", "Uploaded document"))
                            page = metadata.get("page")
                            unit_type = metadata.get("unit_type", "content")
                            heading = f"Result {rank} · {source}"
                            if page is not None:
                                heading += f" · Page {page}"
                            heading += f" · {unit_type.title()}"
                            with st.expander(heading, expanded=(rank == 1)):
                                st.write(document.page_content)
                                st.caption(
                                    "Metadata: " + ", ".join(
                                        f"{key}={value}"
                                        for key, value in metadata.items()
                                        if key not in {"table_data"} and value is not None
                                    )
                                )
        



    st.info(
        "FAISS indexes are saved in Neon PostgreSQL when indexing completes. Original PDF/DOCX files and extracted text, tables "
        "and image assets are saved to PostgreSQL when DATABASE_URL is configured. "
        "Vector diagram candidates are detected heuristically from clusters of PDF "
        "drawing objects; review them because some tables or decorative graphics may "
        "also be captured. OCR and semantic figure classification are not included."
    )
