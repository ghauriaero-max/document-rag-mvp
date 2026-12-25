"""Extract embedded raster images from PDF and DOCX documents."""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import math
import re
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



def extract_standalone_image(
    content: bytes,
    filename: str,
    max_size_mb: int = 50,
) -> ExtractedImage:
    """Validate and package a user-uploaded JPG/PNG as a traceable image asset."""
    from pathlib import PurePath

    suffix = PurePath(filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Only JPG and PNG image files are supported.")
    if not content:
        raise ValueError("The selected image is empty.")
    if len(content) > max_size_mb * 1024 * 1024:
        raise ValueError(f"Image exceeds the {max_size_mb} MB size limit.")

    try:
        with Image.open(BytesIO(content)) as image:
            image.verify()
        with Image.open(BytesIO(content)) as image:
            image_format = (image.format or "").lower()
            width, height = image.size
    except Exception as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc

    expected_format = "jpeg" if suffix in {".jpg", ".jpeg"} else "png"
    if image_format != expected_format:
        raise ValueError("The image content does not match its file extension.")

    fingerprint = sha256(content).hexdigest()
    return ExtractedImage(
        content=content,
        image_format=image_format,
        metadata={
            "source": filename,
            "source_type": "standalone_upload",
            "pages": [],
            "width": width,
            "height": height,
            "extractor": "pillow_upload_validation",
            "sha256": fingerprint,
        },
    )


def _nearby_page_text(page: Any, bounds: fitz.Rect, margin: float = 72) -> str:
    """Capture nearby printed labels/captions to make original figures searchable."""
    expanded = fitz.Rect(
        max(page.rect.x0, bounds.x0 - margin),
        max(page.rect.y0, bounds.y0 - margin),
        min(page.rect.x1, bounds.x1 + margin),
        min(page.rect.y1, bounds.y1 + margin),
    )
    blocks = []
    try:
        for block in page.get_text("blocks"):
            if len(block) < 5 or not isinstance(block[4], str):
                continue
            block_rect = fitz.Rect(block[:4])
            if block_rect.intersects(expanded):
                text = " ".join(block[4].split())
                if text:
                    blocks.append((round(block_rect.y0, 1), round(block_rect.x0, 1), text))
    except Exception:
        return ""
    blocks.sort(key=lambda item: (item[0], item[1]))
    return " ".join(item[2] for item in blocks)




def _figure_caption_for_bounds(page: Any, bounds: fitz.Rect, max_gap: float = 150) -> str:
    """Find the nearest printed Figure N caption associated with an image region.

    Page prose is kept separately as nearby_text. Only the actual figure caption
    is promoted to caption/figure_caption so it can be used as high-signal
    retrieval metadata without allowing adjacent paragraphs or tables to match.
    """
    below_candidates: list[tuple[float, str]] = []
    above_candidates: list[tuple[float, str]] = []
    try:
        blocks = page.get_text("blocks")
    except Exception:
        return ""

    for block in blocks:
        if len(block) < 5 or not isinstance(block[4], str):
            continue
        block_rect = fitz.Rect(block[:4])
        for line in block[4].splitlines():
            match = re.search(r"\bFigure\s+\d+\b[^\r\n]*", line, re.IGNORECASE)
            if not match:
                continue
            caption = " ".join(match.group(0).split()).strip()
            if not caption:
                continue

            # Prefer a caption below the drawing. Some manual layouts place
            # the caption at the top of the following page, so use a nearby
            # caption above only when no below-caption is available.
            is_below = block_rect.y0 >= bounds.y1
            if is_below:
                vertical_gap = block_rect.y0 - bounds.y1
            elif block_rect.y1 <= bounds.y0:
                vertical_gap = bounds.y0 - block_rect.y1
            else:
                vertical_gap = 0.0

            overlap = max(
                0.0,
                min(bounds.x1, block_rect.x1) - max(bounds.x0, block_rect.x0),
            )
            center_distance = abs(
                (bounds.x0 + bounds.x1) / 2 - (block_rect.x0 + block_rect.x1) / 2
            )
            if vertical_gap > max_gap or (overlap <= 0 and center_distance > 130):
                continue

            score = vertical_gap + center_distance * 0.25 - min(overlap, 200) * 0.05
            (below_candidates if is_below else above_candidates).append((score, caption))

    candidates = below_candidates or above_candidates
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _figure_label(caption: str) -> str:
    """Return the stable Figure N label from a caption, when present."""
    match = re.search(r"\bFigure\s+\d+\b", caption, re.IGNORECASE)
    return match.group(0) if match else ""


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
                image_rects = page.get_image_rects(xref)
                image_bounds = image_rects[0] if image_rects else page.rect
                nearby_text = _nearby_page_text(page, image_bounds)
                figure_caption = _figure_caption_for_bounds(page, image_bounds)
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
                            "bbox": [round(value, 2) for value in image_bounds],
                            "caption": figure_caption,
                            "figure_caption": figure_caption,
                            "figure_label": _figure_label(figure_caption),
                            "nearby_text": nearby_text,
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




def _rectangles_touch(first: fitz.Rect, second: fitz.Rect, padding: float = 8) -> bool:
    """Return whether two drawing bounds overlap or sit close enough to form one figure."""
    expanded = fitz.Rect(
        first.x0 - padding,
        first.y0 - padding,
        first.x1 + padding,
        first.y1 + padding,
    )
    return expanded.intersects(second)


def _group_vector_drawing_bounds(
    drawings: list[dict[str, Any]],
    page_rect: fitz.Rect,
) -> list[tuple[fitz.Rect, int]]:
    """Group nearby PDF drawing objects into candidate illustration regions."""
    candidates: list[tuple[fitz.Rect, int]] = []
    for drawing in drawings:
        try:
            raw_coordinates = tuple(float(value) for value in drawing.get("rect", (0, 0, 0, 0)))
            if len(raw_coordinates) != 4 or not all(math.isfinite(value) for value in raw_coordinates):
                continue
            rect = fitz.Rect(raw_coordinates)
            # PyMuPDF may return reversed endpoints for vertical or horizontal
            # line bounds. Normalize before applying width/height filters.
            rect.normalize()
        except (TypeError, ValueError, OverflowError):
            continue
        coordinates = (rect.x0, rect.y0, rect.x1, rect.y1)
        if not all(math.isfinite(value) for value in coordinates):
            continue
        # PDF line drawings have zero width or height by definition. Retain
        # them as thin bounds so they can connect neighbouring diagram shapes.
        epsilon = 0.5
        if rect.width <= 0 and rect.height > 0:
            rect.x0 -= epsilon / 2
            rect.x1 += epsilon / 2
        if rect.height <= 0 and rect.width > 0:
            rect.y0 -= epsilon / 2
            rect.y1 += epsilon / 2
        if rect.width <= 0 or rect.height <= 0:
            continue
        candidates.append((rect, 1))

    groups: list[tuple[fitz.Rect, int]] = []
    while candidates:
        bounds, count = candidates.pop(0)
        changed = True
        while changed:
            changed = False
            remaining: list[tuple[fitz.Rect, int]] = []
            for rect, item_count in candidates:
                if _rectangles_touch(bounds, rect):
                    bounds |= rect
                    count += item_count
                    changed = True
                else:
                    remaining.append((rect, item_count))
            candidates = remaining

        area_ratio = (bounds.width * bounds.height) / max(
            page_rect.width * page_rect.height, 1
        )
        # Reject tiny symbols, page furniture, and near-full-page drawing backgrounds.
        if count >= 5 and 0.012 <= area_ratio <= 0.72:
            groups.append((bounds, count))

    # Merge overlapping candidate groups, then apply the same area guard.
    merged: list[tuple[fitz.Rect, int]] = []
    for bounds, count in groups:
        for index, (existing, existing_count) in enumerate(merged):
            if existing.intersects(bounds):
                merged[index] = (existing | bounds, existing_count + count)
                break
        else:
            merged.append((bounds, count))
    return merged


def extract_pdf_vector_diagrams(
    content: bytes,
    filename: str,
    scale: float = 2.0,
) -> list[ExtractedImage]:
    """Render candidate vector-illustration regions from PDF pages as PNG images.

    This is a heuristic: it detects clusters of PDF drawing objects, not semantic
    diagrams. Tables, charts, and complex page furniture may also produce candidates.
    """
    diagrams: list[ExtractedImage] = []
    seen: set[str] = set()

    with fitz.open(stream=content, filetype="pdf") as pdf:
        if pdf.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported in this version.")

        for page_index, page in enumerate(pdf):
            page_number = page_index + 1
            drawings = page.get_drawings()
            for diagram_index, (bounds, drawing_count) in enumerate(
                _group_vector_drawing_bounds(drawings, page.rect),
                start=1,
            ):
                # A small margin retains labels positioned just outside linework.
                clip = fitz.Rect(
                    max(page.rect.x0, bounds.x0 - 10),
                    max(page.rect.y0, bounds.y0 - 10),
                    min(page.rect.x1, bounds.x1 + 10),
                    min(page.rect.y1, bounds.y1 + 10),
                )
                try:
                    pixmap = page.get_pixmap(
                        matrix=fitz.Matrix(scale, scale),
                        clip=clip,
                        alpha=False,
                    )
                    image_bytes = pixmap.tobytes("png")
                except Exception:
                    continue

                fingerprint = sha256(image_bytes).hexdigest()
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                figure_caption = _figure_caption_for_bounds(page, clip)
                diagrams.append(
                    ExtractedImage(
                        content=image_bytes,
                        image_format="png",
                        metadata={
                            "source": filename,
                            "pages": [page_number],
                            "diagram_index": diagram_index,
                            "drawing_count": drawing_count,
                            "bbox": [round(value, 2) for value in clip],
                            "caption": figure_caption,
                            "figure_caption": figure_caption,
                            "figure_label": _figure_label(figure_caption),
                            "nearby_text": _nearby_page_text(page, clip),
                            "width": pixmap.width,
                            "height": pixmap.height,
                            "extractor": "pymupdf_vector_region",
                            "sha256": fingerprint,
                        },
                    )
                )

    return diagrams


def extract_document_images(
    filename: str, content: bytes, *, include_vector: bool = False
) -> list[ExtractedImage]:
    """Extract embedded raster images; vector-region rendering is deferred by default."""
    lowered = filename.lower()
    if lowered.endswith(".pdf"):
        raster_images = extract_pdf_images(content, filename)
        if include_vector:
            return raster_images + extract_pdf_vector_diagrams(content, filename)
        return raster_images
    if lowered.endswith(".docx"):
        return extract_docx_images(content, filename)
    raise ValueError("Unsupported document type. Only PDF and DOCX are supported.")
