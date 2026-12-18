"""Unit tests for document intake validation."""

from utils.validators import validate_document


def test_valid_pdf():
    result = validate_document("manual.pdf", b"%PDF-1.7 sample")
    assert result.valid


def test_valid_docx_signature():
    result = validate_document("manual.docx", b"PK\x03\x04sample")
    assert result.valid


def test_reject_unsupported_extension():
    result = validate_document("notes.txt", b"some text")
    assert not result.valid


def test_reject_empty_file():
    result = validate_document("empty.pdf", b"")
    assert not result.valid


def test_reject_oversized_file():
    result = validate_document("large.pdf", b"%PDF-" + b"x" * 20, max_size_mb=0)
    assert not result.valid


def test_reject_invalid_pdf_signature():
    result = validate_document("fake.pdf", b"not a pdf")
    assert not result.valid
