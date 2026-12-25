"""Tests for PDF and DOCX extraction."""

from io import BytesIO

from docx import Document

from services.extraction import (
    _expand_aligned_multiline_rows,
    _extract_caption,
    _looks_like_graph_axis_artifact,
    _normalize_table,
    extract_document,
    extract_docx,
)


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
    assert table_units[0].table_data == [["Parameter", "Value"], ["Input voltage", "28 V"]]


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
    assert _normalize_table([["A", "B"], ["one"]]) == [["A", "B"], ["one", ""]]


def test_aligned_multiline_numeric_cells_expand_into_rows():
    assert _normalize_table([
        ["Year", "Number"],
        ["2009\n2010\n2011", "503\n351\n390"],
    ]) == [
        ["Year", "Number"],
        ["2009", "503"],
        ["2010", "351"],
        ["2011", "390"],
    ]


def test_wrapped_headers_remain_in_single_header_row():
    assert _normalize_table([["Year", "Per Capita\nIncome", "Revenue\nper Student"]]) == [
        ["Year", "Per Capita Income", "Revenue per Student"]
    ]


def test_merged_table_title_is_separated_as_caption():
    caption, rows = _extract_caption([
        ["PERSONAL INCOME AND\nPUBLIC EDUCATION REVENUE\nIN COUNTRY X", "", ""],
        ["Year", "Per Capita Income", "Revenue per Student"],
        ["1930", "$6,610", "$710"],
    ])
    assert caption == "PERSONAL INCOME AND PUBLIC EDUCATION REVENUE IN COUNTRY X"
    assert rows[0] == ["Year", "Per Capita Income", "Revenue per Student"]


def test_graph_axis_detection_rejects_probability_chart_artifact():
    assert _looks_like_graph_axis_artifact([
        ["0.18 0.30", "0.06 0.32 0.14"],
        ["0 1 2 3 4 5\nX", ""],
    ])


def test_normal_data_table_is_not_rejected_as_graph():
    assert not _looks_like_graph_axis_artifact([
        ["City", "Population"],
        ["New York", "8,008"],
        ["Los Angeles", "3,695"],
    ])


def test_pdf_text_extraction_preserves_source_and_page():
    import fitz

    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Avionics maintenance procedure")
    payload = document.tobytes()
    document.close()

    units = extract_document("synthetic_manual.pdf", payload)
    text_units = [unit for unit in units if unit.unit_type == "text"]

    assert len(text_units) == 1
    assert "Avionics maintenance procedure" in text_units[0].content
    assert text_units[0].metadata["source"] == "synthetic_manual.pdf"
    assert text_units[0].metadata["page"] == 1


def test_pdf_table_extraction_preserves_rows_source_and_page():
    from services.extraction import _extract_pdf_page_tables

    class FakeTable:
        def extract(self):
            return [["Connector", "Pin"], ["Audio", "13"]]

    class FakeFinder:
        tables = [FakeTable()]

    class FakeFitZPage:
        def find_tables(self, strategy):
            return FakeFinder()

    class FakePlumberPage:
        def extract_tables(self):
            # pdfplumber returns a list of tables, each containing rows.
            return [[["Connector", "Pin"], ["Audio", "13"]]]

    units = _extract_pdf_page_tables(
        fitz_page=FakeFitZPage(),
        plumber_page=FakePlumberPage(),
        filename="avionics_manual.pdf",
        page_number=7,
    )

    assert len(units) == 1  # duplicate detector merges equivalent parser output
    assert units[0].unit_type == "table"
    assert units[0].table_data == [["Connector", "Pin"], ["Audio", "13"]]
    assert units[0].metadata["source"] == "avionics_manual.pdf"
    assert units[0].metadata["page"] == 7
    assert units[0].metadata["extractor"] == "pdfplumber"


def test_pdf_table_extraction_preserves_caption_separately():
    from services.extraction import _extract_pdf_page_tables

    class FakePlumberPage:
        def extract_tables(self):
            return [[
                ["CONNECTOR PIN ASSIGNMENTS", ""],
                ["Signal", "Pin"],
                ["Audio", "13"],
            ]]

    class FakeFitZPage:
        def find_tables(self, strategy):
            class EmptyFinder:
                tables = []
            return EmptyFinder()

    units = _extract_pdf_page_tables(
        fitz_page=FakeFitZPage(),
        plumber_page=FakePlumberPage(),
        filename="avionics_manual.pdf",
        page_number=3,
    )

    assert len(units) == 1
    assert units[0].metadata["caption"] == "CONNECTOR PIN ASSIGNMENTS"
    assert units[0].table_data[0] == ["Signal", "Pin"]
    assert units[0].table_data[1] == ["Audio", "13"]
