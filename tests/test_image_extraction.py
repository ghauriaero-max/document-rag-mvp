"""Tests for embedded raster-image extraction using synthetic documents."""

from io import BytesIO

import fitz
from docx import Document
from docx.shared import Inches
from PIL import Image

from services.image_extraction import (
    extract_docx_images,
    extract_document_images,
    extract_pdf_images,
    extract_pdf_vector_diagrams,
)


def make_png_bytes() -> bytes:
    image = Image.new("RGB", (48, 32), "white")
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def make_pdf_with_image() -> bytes:
    stream = BytesIO()
    document = fitz.open()
    page = document.new_page()
    page.insert_image(fitz.Rect(40, 40, 180, 130), stream=make_png_bytes())
    document.save(stream)
    document.close()
    return stream.getvalue()


def make_docx_with_image() -> bytes:
    document = Document()
    document.add_paragraph("Illustration: equipment front panel")
    document.add_picture(BytesIO(make_png_bytes()), width=Inches(1))
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def test_pdf_embedded_image_is_extracted_with_page_metadata():
    images = extract_pdf_images(make_pdf_with_image(), "synthetic_manual.pdf")
    assert len(images) == 1
    assert images[0].metadata["source"] == "synthetic_manual.pdf"
    assert images[0].metadata["pages"] == [1]
    assert images[0].metadata["width"] == 48
    assert images[0].metadata["height"] == 32
    assert images[0].content


def test_docx_inline_image_is_extracted():
    images = extract_docx_images(make_docx_with_image(), "synthetic_manual.docx")
    assert len(images) == 1
    assert images[0].metadata["source"] == "synthetic_manual.docx"
    assert images[0].metadata["extractor"] == "python-docx"
    assert images[0].content


def test_image_extraction_dispatches_by_extension():
    assert len(extract_document_images("synthetic_manual.pdf", make_pdf_with_image())) == 1
    assert len(extract_document_images("synthetic_manual.docx", make_docx_with_image())) == 1


def test_unsupported_image_document_extension_is_rejected():
    try:
        extract_document_images("manual.txt", b"text")
    except ValueError as exc:
        assert "Only PDF and DOCX" in str(exc)
    else:
        raise AssertionError("Expected unsupported extension to raise ValueError")



def make_pdf_with_vector_diagram() -> bytes:
    stream = BytesIO()
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    # A synthetic block diagram made entirely from vector lines and rectangles.
    page.draw_rect(fitz.Rect(80, 120, 180, 175), color=(0, 0, 0), width=1.5)
    page.draw_rect(fitz.Rect(300, 120, 400, 175), color=(0, 0, 0), width=1.5)
    page.draw_line(fitz.Point(180, 147), fitz.Point(300, 147), color=(0, 0, 0), width=2)
    page.draw_line(fitz.Point(240, 147), fitz.Point(240, 115), color=(0, 0, 0), width=1)
    page.draw_line(fitz.Point(240, 115), fitz.Point(260, 115), color=(0, 0, 0), width=1)
    page.insert_text(fitz.Point(95, 150), "RADIO A")
    page.insert_text(fitz.Point(315, 150), "RADIO B")
    page.insert_text(fitz.Point(90, 210), "Figure 8 SC4400 AUX Pinout Diagram (Cable Side)")
    document.save(stream)
    document.close()
    return stream.getvalue()


def test_pdf_vector_diagram_is_rendered_as_png_region():
    diagrams = extract_pdf_vector_diagrams(
        make_pdf_with_vector_diagram(),
        "synthetic_vector_manual.pdf",
    )
    assert diagrams
    assert diagrams[0].image_format == "png"
    assert diagrams[0].metadata["pages"] == [1]
    assert diagrams[0].metadata["extractor"] == "pymupdf_vector_region"
    assert diagrams[0].metadata["drawing_count"] >= 5
    assert diagrams[0].metadata["figure_caption"] == "Figure 8 SC4400 AUX Pinout Diagram (Cable Side)"
    assert diagrams[0].metadata["figure_label"] == "Figure 8"
    assert "RADIO A" in diagrams[0].metadata["nearby_text"]
    assert diagrams[0].content.startswith(bytes.fromhex("89504e470d0a1a0a"))



def test_standalone_png_is_validated_and_preserved():
    from services.image_extraction import extract_standalone_image

    payload = make_png_bytes()
    asset = extract_standalone_image(payload, "standalone.png")

    assert asset.content == payload
    assert asset.image_format == "png"
    assert asset.metadata["width"] == 48
    assert asset.metadata["height"] == 32
    assert len(asset.metadata["sha256"]) == 64
    assert asset.metadata["source_type"] == "standalone_upload"


def test_standalone_image_rejects_extension_content_mismatch():
    from services.image_extraction import extract_standalone_image

    try:
        extract_standalone_image(make_png_bytes(), "diagram.jpg")
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("Expected mismatched image extension to be rejected")


def test_standalone_image_rejects_corrupt_content():
    from services.image_extraction import extract_standalone_image

    try:
        extract_standalone_image(b"not-an-image", "diagram.png")
    except ValueError as exc:
        assert "not a valid image" in str(exc)
    else:
        raise AssertionError("Expected corrupt image content to be rejected")


def test_vector_grouping_discards_non_finite_and_degenerate_geometry():
    import math
    import fitz

    from services.image_extraction import _group_vector_drawing_bounds

    page_rect = fitz.Rect(0, 0, 595, 842)
    drawings = [
        {"rect": (math.nan, 20, 100, 120)},
        {"rect": (10, 10, 10, 80)},  # zero width
        {"rect": (80, 120, 180, 175)},
        {"rect": (300, 120, 400, 175)},
        {"rect": (180, 147, 300, 148)},
        {"rect": (240, 147, 241, 115)},
        {"rect": (240, 115, 260, 116)},
    ]

    groups = _group_vector_drawing_bounds(drawings, page_rect)

    assert groups
    assert all(
        all(math.isfinite(value) for value in (rect.x0, rect.y0, rect.x1, rect.y1))
        and rect.width > 0
        and rect.height > 0
        for rect, _ in groups
    )

def test_document_image_dispatch_defers_vector_regions_until_requested():
    pdf_bytes = make_pdf_with_vector_diagram()
    normal_images = extract_document_images("vector_manual.pdf", pdf_bytes)
    with_vectors = extract_document_images(
        "vector_manual.pdf", pdf_bytes, include_vector=True
    )

    assert all(
        image.metadata.get("extractor") != "pymupdf_vector_region"
        for image in normal_images
    )
    assert any(
        image.metadata.get("extractor") == "pymupdf_vector_region"
        for image in with_vectors
    )
