"""Validation helpers for uploaded PDF and DOCX documents."""

from dataclasses import dataclass
from pathlib import PurePath


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    message: str


ALLOWED_EXTENSIONS = {".pdf", ".docx"}


def validate_document(
    filename: str,
    content: bytes,
    max_size_mb: int = 50,
) -> ValidationResult:
    """Validate filename, size, and basic file signature.

    This is an intake check, not a full security scan or document parser.
    """
    suffix = PurePath(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        return ValidationResult(False, "Unsupported file type. Upload a PDF or DOCX file.")

    if not content:
        return ValidationResult(False, "The selected file is empty.")

    max_bytes = max_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        return ValidationResult(
            False,
            f"File exceeds the {max_size_mb} MB size limit.",
        )

    if suffix == ".pdf" and not content.startswith(b"%PDF-"):
        return ValidationResult(False, "The file does not appear to be a valid PDF.")

    if suffix == ".docx" and not content.startswith(b"PK"):
        return ValidationResult(False, "The file does not appear to be a valid DOCX package.")

    return ValidationResult(True, "File passed basic validation.")
