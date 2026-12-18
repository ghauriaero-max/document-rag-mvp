"""Extract text and tables from PDF and DOCX documents."""

from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

import fitz
import pdfplumber
from docx import Document as DocxDocument


@dataclass
class ExtractedUnit:
    """A separately traceable text or table unit from a source document."""

    unit_type: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _clean_cell(value: Any) -> str:
    """Normalize a table cell while preserving its textual content."""
    if value is None:
        return ""
    return " ".join(str(value).replace("\n", " ").split())


def _format_table(rows: list[list[Any]]) -> str:
    """Format table rows as readable pipe-separated text."""
    normalized = [
        [_clean_cell(cell) for cell in row]
        for row in rows
        if row and any(_clean_cell(cell) for cell in row)
    ]
    if not normalized:
        return ""

    width = max(len(row) for row in normalized)
    normalized = [row + [""] * (width - len(row)) for row in normalized]
    return "\n".join(" | ".join(row) for row in normalized)


def extract_pdf(content: bytes, filename: str) -> list[ExtractedUnit]:
    """Extract page text and tables from a PDF held in memory.

    PyMuPDF supplies page text. pdfplumber supplies table structure.
    Page numbers in metadata are 1-based.
    """
    units: list[ExtractedUnit] = []

    with fitz.open(stream=content, filetype="pdf") as pdf:
        if pdf.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported in this version.")

        with pdfplumber.open(BytesIO(content)) as table_pdf:
            for page_index, page in enumerate(pdf):
                page_number = page_index + 1
                text = page.get_text("text").strip()
                if text:
                    units.append(
                        ExtractedUnit(
                            unit_type="text",
                            content=text,
                            metadata={
                                "source": filename,
                                "page": page_number,
                                "extractor": "pymupdf",
                            },
                        )
                    )

                if page_index < len(table_pdf.pages):
                    table_page = table_pdf.pages[page_index]
                    for table_index, table in enumerate(table_page.extract_tables() or []):
                        table_text = _format_table(table)
                        if table_text:
                            units.append(
                                ExtractedUnit(
                                    unit_type="table",
                                    content=table_text,
                                    metadata={
                                        "source": filename,
                                        "page": page_number,
                                        "table_index": table_index,
                                        "extractor": "pdfplumber",
                                    },
                                )
                            )

    return units


def extract_docx(content: bytes, filename: str) -> list[ExtractedUnit]:
    """Extract paragraphs and tables from a DOCX document.

    DOCX page numbers are not reliable without a rendering engine, so the
    metadata records paragraph and table order instead.
    """
    document = DocxDocument(BytesIO(content))
    units: list[ExtractedUnit] = []

    for paragraph_index, paragraph in enumerate(document.paragraphs):
        text = paragraph.text.strip()
        if text:
            units.append(
                ExtractedUnit(
                    unit_type="text",
                    content=text,
                    metadata={
                        "source": filename,
                        "paragraph_index": paragraph_index,
                        "style": paragraph.style.name if paragraph.style else None,
                        "extractor": "python-docx",
                    },
                )
            )

    for table_index, table in enumerate(document.tables):
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        table_text = _format_table(rows)
        if table_text:
            units.append(
                ExtractedUnit(
                    unit_type="table",
                    content=table_text,
                    metadata={
                        "source": filename,
                        "table_index": table_index,
                        "extractor": "python-docx",
                    },
                )
            )

    return units


def extract_document(
    filename: str,
    content: bytes,
) -> list[ExtractedUnit]:
    """Dispatch extraction according to the document extension."""
    lowered = filename.lower()
    if lowered.endswith(".pdf"):
        return extract_pdf(content, filename)
    if lowered.endswith(".docx"):
        return extract_docx(content, filename)
    raise ValueError("Unsupported document type. Only PDF and DOCX are supported.")
