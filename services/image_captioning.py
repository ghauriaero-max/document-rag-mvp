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
    """Describe visible image content for text-based retrieval.

    The model is instructed to distinguish legible labels from uncertain details.
    The returned text is intended for asset metadata, not as a replacement image.
    """
    if llm is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=settings.chat_model or "gpt-4o-mini",
            api_key=settings.openai_api_key,
            temperature=0,
            max_tokens=350,
        )

    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Describe this technical image for retrieval in an engineering-manual "
                    "knowledge base. Identify the visible subject, components, relationships, "
                    "diagram type, and clearly legible labels or text. Include useful technical "
                    "search terms. Do not guess unreadable labels, specifications, pin numbers, "
                    "or functions; explicitly say when a detail is unclear. Keep the description "
                    "concise (about 80–140 words). Return only the description."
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
