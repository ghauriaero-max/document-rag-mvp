"""Extract text and tables from PDF and DOCX documents."""

from dataclasses import dataclass, field
from io import BytesIO
import re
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
    """Normalize whitespace in a cell without discarding line boundaries."""
    if value is None:
        return ""
    lines = [" ".join(line.split()) for line in str(value).splitlines()]
    return "\n".join(line for line in lines if line)


def _is_numeric_line(value: str) -> bool:
    """Recognize common numeric table values, years, percentages, and currency."""
    value = value.strip().replace(",", "").replace("$", "").replace("%", "")
    value = value.replace("(", "").replace(")", "").replace("−", "-")
    return bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value))


def _expand_aligned_multiline_rows(rows: list[list[str]]) -> list[list[str]]:
    """Expand vertically stacked values when columns contain aligned line lists."""
    expanded: list[list[str]] = []
    for row in rows:
        split_cells = [cell.splitlines() if cell else [] for cell in row]
        counts = {len(lines) for lines in split_cells if lines}
        if len(counts) == 1:
            count = next(iter(counts))
            nonempty = [lines for lines in split_cells if lines]
            if count > 1 and len(nonempty) >= 2:
                # Expand only when the lines look like data, not wrapped headers.
                numeric_lines = sum(
                    _is_numeric_line(line)
                    for lines in nonempty
                    for line in lines
                )
                total_lines = sum(len(lines) for lines in nonempty)
                if numeric_lines / total_lines >= 0.7:
                    for index in range(count):
                        expanded.append([
                            lines[index] if lines else ""
                            for lines in split_cells
                        ])
                    continue
        expanded.append([" ".join(lines) for lines in split_cells])
    return expanded


def _normalize_table(rows: list[list[Any]]) -> list[list[str]]:
    """Return a rectangular table, retaining aligned values as separate rows."""
    cleaned = [[_clean_cell(cell) for cell in row] for row in rows if row]
    cleaned = [row for row in cleaned if any(cell for cell in row)]
    if not cleaned:
        return []

    expanded = _expand_aligned_multiline_rows(cleaned)
    width = max(len(row) for row in expanded)
    return [row + [""] * (width - len(row)) for row in expanded]


def _format_table(rows: list[list[Any]]) -> str:
    """Create a text representation for embedding and retrieval."""
    normalized = _normalize_table(rows)
    return "\n".join(" | ".join(row) for row in normalized)


def _table_fingerprint(table_text: str) -> str:
    """Create a whitespace-insensitive key to avoid duplicate table units."""
    return " ".join(table_text.casefold().split())


def _extract_caption(rows: list[list[str]]) -> tuple[str | None, list[list[str]]]:
    """Separate a merged title row from the actual table grid."""
    if len(rows) < 2:
        return None, rows
    first = rows[0]
    nonempty = [cell.strip() for cell in first if cell.strip()]
    if len(nonempty) == 1 and len(nonempty[0].split()) >= 3:
        remaining = rows[1:]
        if remaining and sum(bool(cell.strip()) for cell in remaining[0]) >= 2:
            return " ".join(nonempty[0].split()), remaining
    return None, rows


def _looks_like_graph_axis_artifact(rows: list[list[str]]) -> bool:
    """Reject small chart-axis detections misidentified as tabular data."""
    if len(rows) > 3:
        return False
    for row in rows:
        joined = " ".join(row)
        tokens = joined.split()
        has_axis_label = any(token.upper() in {"X", "Y"} for token in tokens)
        numeric_count = sum(_is_numeric_line(token) for token in tokens)
        if has_axis_label and numeric_count >= 4:
            return True
    return False


def _extract_pdf_page_tables(
    fitz_page: Any,
    plumber_page: Any,
    filename: str,
    page_number: int,
) -> list[ExtractedUnit]:
    """Use pdfplumber first, with PyMuPDF table detection as a fallback."""
    candidates: list[tuple[str, list[list[Any]]]] = []

    try:
        for table in plumber_page.extract_tables() or []:
            candidates.append(("pdfplumber", table))
    except Exception:
        pass

    # pdfplumber is the primary extractor. PyMuPDF is a fallback only when
    # pdfplumber returns no tables; running both can create noisy character-level
    # false positives that are not equivalent to the original table.
    if not any(rows for extractor, rows in candidates if extractor == "pdfplumber"):
        find_tables = getattr(fitz_page, "find_tables", None)
        if callable(find_tables):
            for strategy in ("lines", "text"):
                try:
                    finder = find_tables(strategy=strategy)
                    for table in finder.tables:
                        extracted = table.extract()
                        if extracted:
                            candidates.append((f"pymupdf_{strategy}", extracted))
                except Exception:
                    continue

    units: list[ExtractedUnit] = []
    seen: set[str] = set()

    for extractor, rows in candidates:
        table_data = _normalize_table(rows)
        caption, table_data = _extract_caption(table_data)
        if not table_data or _looks_like_graph_axis_artifact(table_data):
            continue

        table_text = _format_table(table_data)
        fingerprint = _table_fingerprint(table_text)
        if not table_text or fingerprint in seen:
            continue

        seen.add(fingerprint)
        metadata = {
            "source": filename,
            "page": page_number,
            "table_index": len(units),
            "extractor": extractor,
        }
        if caption:
            metadata["caption"] = caption

        units.append(
            ExtractedUnit(
                unit_type="table",
                content=table_text,
                metadata=metadata,
                table_data=table_data,
            )
        )

    return units


def extract_pdf(content: bytes, filename: str) -> list[ExtractedUnit]:
    """Extract page text and tables from a PDF held in memory. Page numbers are 1-based."""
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
    """Extract paragraphs and tables from a DOCX document."""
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


def extract_document(filename: str, content: bytes) -> list[ExtractedUnit]:
    """Dispatch extraction according to the document extension."""
    lowered = filename.lower()
    if lowered.endswith(".pdf"):
        return extract_pdf(content, filename)
    if lowered.endswith(".docx"):
        return extract_docx(content, filename)
    raise ValueError("Unsupported document type. Only PDF and DOCX are supported.")
