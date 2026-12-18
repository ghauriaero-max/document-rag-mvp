"""Document upload interface with basic validation only."""

import streamlit as st

from config import settings
from utils.validators import validate_document


def render_upload_section() -> None:
    """Render the PDF/DOCX upload and validation workflow."""
    st.subheader("Upload documents")
    st.caption(
        f"Supported formats: PDF and DOCX. Maximum size: "
        f"{settings.max_upload_size_mb} MB per file."
    )

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        help="Files are checked in memory only; they are not stored or indexed yet.",
    )

    if not uploaded_files:
        st.info("Select one or more PDF or DOCX files to begin validation.")
        return

    st.write(f"Selected files: {len(uploaded_files)}")
    valid_count = 0

    for uploaded_file in uploaded_files:
        result = validate_document(
            filename=uploaded_file.name,
            content=uploaded_file.getvalue(),
            max_size_mb=settings.max_upload_size_mb,
        )

        with st.container(border=True):
            st.write(f"**{uploaded_file.name}**")
            st.caption(f"Size: {uploaded_file.size / (1024 * 1024):.2f} MB")

            if result.valid:
                valid_count += 1
                st.success(result.message)
            else:
                st.error(result.message)

    st.write(f"**Validation summary:** {valid_count} of {len(uploaded_files)} file(s) passed.")

    st.warning(
        "Validation only: files are not saved, extracted, embedded, or added to FAISS. "
        "Secure document storage will be implemented in a later milestone."
    )
