"""Vision-assisted descriptions for searchable original image assets.

Descriptions are metadata attached to the original binary asset. The original image
bytes are never altered or replaced; vision analysis is explicitly user-triggered.
"""
from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

from PIL import Image
from langchain_core.messages import HumanMessage

from config import settings


def _vision_data_url(content: bytes) -> str:
    """Create a bounded JPEG preview for the vision request without changing stored bytes."""
    if not content:
        raise ValueError("Image content is empty.")

    try:
        with Image.open(BytesIO(content)) as image:
            image.load()
            image.thumbnail((2048, 2048))
            if image.mode in {"RGBA", "LA"}:
                background = Image.new("RGB", image.size, "white")
                background.paste(image, mask=image.getchannel("A"))
                image = background
            else:
                image = image.convert("RGB")
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=88, optimize=True)
    except Exception as exc:
        raise ValueError("The image could not be decoded for vision analysis.") from exc

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def describe_image(
    content: bytes,
    image_format: str = "png",
    *,
    llm: Any | None = None,
) -> str:
    """Describe visible image content for technical natural-language retrieval.

    The returned description is metadata only; the original image bytes remain
    unchanged and are the asset displayed to the user.
    """
    if llm is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=settings.chat_model or "gpt-4o-mini",
            api_key=settings.openai_api_key,
            temperature=0,
            max_tokens=450,
        )

    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Create a concise, retrieval-oriented description of this image from "
                    "a StreamCaster MIMO Radio technical user manual. The manual contains "
                    "radio enclosure photographs, hardware-interface views, connector and "
                    "cable-side pinout diagrams, wiring layouts, mechanical drawings and "
                    "mounting patterns, specification charts, web-configuration screenshots, "
                    "diagnostic pages, spectrum-scan plots, network topology/routing views, "
                    "map overlays, and LAN/WAN backbone diagrams. Identify which kind of "
                    "figure this actually is, then describe its main subject. Transcribe "
                    "clearly legible figure numbers/titles, radio model names (SC4400, "
                    "SC4200, SC3822, SC3500, SC3800), connector labels, ports, pin numbers, "
                    "signal names, dimensions, axes, legends, and UI labels where visible. "
                    "Describe visible components and spatial relationships only when clear. "
                    "Use alternate search terms only when they accurately describe the "
                    "visible content (for example: ruggedized enclosure/radio front panel; "
                    "pinout/pin assignment/contact layout; mechanical drawing/mounting "
                    "pattern; network topology/routing path; spectrum scan/zero span). "
                    "Never infer unreadable pin numbers, specifications, wiring, functions, "
                    "or component identities. Mark uncertain or unreadable details. Do not "
                    "claim a pinout, routing path, or mechanical dimension is shown unless "
                    "it is actually visible. Return plain text with short fields: Subject; "
                    "Figure type; Visible details; Legible labels; Search terms. Keep the "
                    "complete description under 160 words."
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": _vision_data_url(content)},
            },
        ]
    )
    response = llm.invoke([message])
    result = response.content
    if isinstance(result, list):
        result = " ".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in result
        )
    description = str(result or "").strip()
    if not description:
        raise RuntimeError("The vision model returned an empty image description.")
    return description
