"""Document upload, validation, and extraction interface."""

import streamlit as st

from config import settings
from services.extraction import extract_document
from services.image_extraction import extract_document_images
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


def render_upload_section() -> None:
    """Render upload validation and a text, table, and image extraction preview."""
    st.subheader("Upload and inspect documents")
    st.caption(
        f"Supported formats: PDF and DOCX. Maximum size: "
        f"{settings.max_upload_size_mb} MB per file."
    )

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        help="Files are processed in memory only; they are not stored persistently yet.",
    )

    if not uploaded_files:
        st.info("Select one or more PDF or DOCX files to validate and extract.")
        return

    st.write(f"Selected files: {len(uploaded_files)}")

    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.getvalue()
        validation = validate_document(
            filename=uploaded_file.name,
            content=file_bytes,
            max_size_mb=settings.max_upload_size_mb,
        )

        with st.container(border=True):
            st.write(f"**{uploaded_file.name}**")
            st.caption(f"Size: {uploaded_file.size / (1024 * 1024):.2f} MB")

            if not validation.valid:
                st.error(validation.message)
                continue

            st.success(validation.message)

            try:
                units = extract_document(uploaded_file.name, file_bytes)
                images = extract_document_images(uploaded_file.name, file_bytes)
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
            col1.metric("Text units", len(text_units))
            col2.metric("Table units", len(table_units))
            col3.metric("Raster images", len(raster_images))
            col4.metric("Vector regions", len(vector_diagrams))
            col5.metric("Total text/table units", len(units))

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
                    st.markdown("**Embedded images**")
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

    st.warning(
        "Extraction preview only: source files and extracted units are currently "
        "held in memory. They are not saved to durable storage or indexed in FAISS. "
        "Vector diagram candidates are detected heuristically from clusters of PDF "
        "drawing objects; review them because some tables or decorative graphics may "
        "also be captured. OCR and semantic figure classification are not included."
    )
