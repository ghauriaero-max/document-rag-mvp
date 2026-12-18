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
    table_data: list[list[str]] | None = None


def _clean_cell(value: Any) -> str:
    """Normalize a table cell while preserving its textual content."""
    if value is None:
        return ""
    return " ".join(str(value).replace("\n", " ").split())


def _normalize_table(rows: list[list[Any]]) -> list[list[str]]:
    """Return a rectangular table while preserving individual cells."""
    normalized = [
        [_clean_cell(cell) for cell in row]
        for row in rows
        if row and any(_clean_cell(cell) for cell in row)
    ]
    if not normalized:
        return []

    width = max(len(row) for row in normalized)
    return [row + [""] * (width - len(row)) for row in normalized]


def _format_table(rows: list[list[Any]]) -> str:
    """Create a text representation for embedding and retrieval."""
    normalized = _normalize_table(rows)
    return "\n".join(" | ".join(row) for row in normalized)


def _table_fingerprint(table_text: str) -> str:
    """Create a whitespace-insensitive key to avoid duplicate table units."""
    return " ".join(table_text.casefold().split())


def _extract_pdf_page_tables(
    fitz_page: Any,
    plumber_page: Any,
    filename: str,
    page_number: int,
) -> list[ExtractedUnit]:
    """Try pdfplumber first, then PyMuPDF table detection strategies.

    The fallback is useful for PDFs whose table geometry is not detected by
    pdfplumber's default settings. Duplicate results are suppressed.
    """
    candidates: list[tuple[str, list[list[Any]]]] = []

    try:
        for table in plumber_page.extract_tables() or []:
            candidates.append(("pdfplumber", table))
    except Exception:
        # A table parsing failure on one page should not prevent other pages
        # or the PyMuPDF fallback from being processed.
        pass

    find_tables = getattr(fitz_page, "find_tables", None)
    if callable(find_tables):
        for strategy in ("lines", "text"):
            try:
                finder = find_tables(strategy=strategy)
                for table in finder.tables:
                    extracted = table.extract()
                    if extracted:
                        candidates.append((f"pymupdf_{strategy}", extracted))
                # Try both strategies; duplicate detections are removed
                # after normalization below.
            except Exception:
                # Continue to the next strategy if a strategy is unsupported
                # or fails on this page.
                continue

    units: list[ExtractedUnit] = []
    seen: set[str] = set()

    for extractor, rows in candidates:
        table_data = _normalize_table(rows)
        table_text = _format_table(table_data)
        fingerprint = _table_fingerprint(table_text)
        if not table_text or fingerprint in seen:
            continue

        seen.add(fingerprint)
        units.append(
            ExtractedUnit(
                unit_type="table",
                content=table_text,
                metadata={
                    "source": filename,
                    "page": page_number,
                    "table_index": len(units),
                    "extractor": extractor,
                },
                table_data=table_data,
            )
        )

    return units


def extract_pdf(content: bytes, filename: str) -> list[ExtractedUnit]:
    """Extract page text and tables from a PDF held in memory.

    PyMuPDF supplies page text and acts as a table-detection fallback.
    pdfplumber is the primary table extractor. Page numbers are 1-based.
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

                plumber_page = (
                    table_pdf.pages[page_index]
                    if page_index < len(table_pdf.pages)
                    else None
                )
                if plumber_page is not None:
                    units.extend(
                        _extract_pdf_page_tables(
                            fitz_page=page,
                            plumber_page=plumber_page,
                            filename=filename,
                            page_number=page_number,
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
        table_data = _normalize_table(rows)
        table_text = _format_table(table_data)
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
                    table_data=table_data,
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
