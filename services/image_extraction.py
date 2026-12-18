"""Extract embedded raster images from PDF and DOCX documents."""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from typing import Any

import fitz
from PIL import Image
from docx import Document as DocxDocument


@dataclass
class ExtractedImage:
    """An embedded raster image with traceable source metadata."""

    content: bytes
    image_format: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _image_dimensions(image_bytes: bytes) -> tuple[int | None, int | None]:
    """Read image dimensions without requiring a separate image-processing library."""
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            return image.width, image.height
    except Exception:
        return None, None


def extract_pdf_images(content: bytes, filename: str) -> list[ExtractedImage]:
    """Extract unique embedded raster images and record every page using each image.

    This does not capture vector drawings, chart primitives, or scanned-page OCR.
    """
    images_by_hash: dict[str, ExtractedImage] = {}

    with fitz.open(stream=content, filetype="pdf") as pdf:
        if pdf.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported in this version.")

        for page_index, page in enumerate(pdf):
            page_number = page_index + 1
            for image_index, image_info in enumerate(page.get_images(full=True)):
                xref = image_info[0]
                if not xref:
                    continue
                try:
                    extracted = pdf.extract_image(xref)
                    image_bytes = extracted.get("image", b"")
                    image_format = extracted.get("ext", "bin").lower()
                except Exception:
                    continue

                if not image_bytes:
                    continue

                fingerprint = sha256(image_bytes).hexdigest()
                width, height = _image_dimensions(image_bytes)
                existing = images_by_hash.get(fingerprint)

                if existing is None:
                    images_by_hash[fingerprint] = ExtractedImage(
                        content=image_bytes,
                        image_format=image_format,
                        metadata={
                            "source": filename,
                            "pages": [page_number],
                            "image_indices": [image_index],
                            "xref": xref,
                            "width": width,
                            "height": height,
                            "extractor": "pymupdf",
                            "sha256": fingerprint,
                        },
                    )
                else:
                    if page_number not in existing.metadata["pages"]:
                        existing.metadata["pages"].append(page_number)
                    existing.metadata["image_indices"].append(image_index)

    return list(images_by_hash.values())


def extract_docx_images(content: bytes, filename: str) -> list[ExtractedImage]:
    """Extract unique raster images referenced by DOCX inline picture shapes."""
    document = DocxDocument(BytesIO(content))
    images_by_hash: dict[str, ExtractedImage] = {}

    for image_index, shape in enumerate(document.inline_shapes):
        try:
            blip = shape._inline.graphic.graphicData.pic.blipFill.blip
            relationship_id = blip.embed
            image_part = document.part.related_parts[relationship_id]
            image_bytes = image_part.blob
            image_format = image_part.content_type.rsplit("/", 1)[-1].lower()
        except Exception:
            continue

        if not image_bytes:
            continue

        fingerprint = sha256(image_bytes).hexdigest()
        existing = images_by_hash.get(fingerprint)
        if existing is None:
            images_by_hash[fingerprint] = ExtractedImage(
                content=image_bytes,
                image_format=image_format,
                metadata={
                    "source": filename,
                    "image_indices": [image_index],
                    "relationship_id": relationship_id,
                    "width_emu": int(shape.width),
                    "height_emu": int(shape.height),
                    "extractor": "python-docx",
                    "sha256": fingerprint,
                },
            )
        else:
            existing.metadata["image_indices"].append(image_index)

    return list(images_by_hash.values())


def extract_document_images(filename: str, content: bytes) -> list[ExtractedImage]:
    """Dispatch embedded-image extraction by document extension."""
    lowered = filename.lower()
    if lowered.endswith(".pdf"):
        return extract_pdf_images(content, filename)
    if lowered.endswith(".docx"):
        return extract_docx_images(content, filename)
    raise ValueError("Unsupported document type. Only PDF and DOCX are supported.")
