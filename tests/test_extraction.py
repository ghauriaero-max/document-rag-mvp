"""Tests for PDF and DOCX extraction."""

from io import BytesIO

from docx import Document

from services.extraction import extract_document, extract_docx


def make_docx_bytes() -> bytes:
    document = Document()
    document.add_heading("Maintenance Manual", level=1)
    document.add_paragraph("Inspect the power supply before operation.")

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Parameter"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Input voltage"
    table.cell(1, 1).text = "28 V"

    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def test_docx_extracts_paragraphs_and_table():
    units = extract_docx(make_docx_bytes(), "manual.docx")

    assert any(unit.unit_type == "text" and "Maintenance Manual" in unit.content for unit in units)
    table_units = [unit for unit in units if unit.unit_type == "table"]
    assert len(table_units) == 1
    assert "Input voltage | 28 V" in table_units[0].content
    assert table_units[0].table_data == [
        ["Parameter", "Value"],
        ["Input voltage", "28 V"],
    ]


def test_docx_table_metadata_keeps_source_and_index():
    units = extract_docx(make_docx_bytes(), "manual.docx")
    table_units = [unit for unit in units if unit.unit_type == "table"]

    assert len(table_units) == 1
    assert table_units[0].metadata["source"] == "manual.docx"
    assert table_units[0].metadata["table_index"] == 0


def test_unsupported_extension_is_rejected():
    try:
        extract_document("notes.txt", b"some text")
    except ValueError as exc:
        assert "Only PDF and DOCX" in str(exc)
    else:
        raise AssertionError("Expected unsupported extension to raise ValueError")


def test_corrupt_pdf_is_rejected():
    try:
        extract_document("broken.pdf", b"%PDF-not-a-real-document")
    except Exception:
        pass
    else:
        raise AssertionError("Expected corrupt PDF to raise an exception")


def test_table_cells_are_padded_to_rectangular_shape():
    from services.extraction import _normalize_table

    assert _normalize_table([["A", "B"], ["one"]]) == [
        ["A", "B"],
        ["one", ""],
    ]
