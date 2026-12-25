"""Tests for vision-assisted image description metadata."""
from io import BytesIO

from PIL import Image

from services.image_captioning import describe_image


class FakeVisionModel:
    def __init__(self, content="A radio block diagram showing an antenna and receiver."):
        self.content = content
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return type("Response", (), {"content": self.content})()


def _png_bytes():
    image = Image.new("RGB", (12, 8), "white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_describe_image_uses_image_payload_and_returns_description():
    model = FakeVisionModel()
    description = describe_image(_png_bytes(), "png", llm=model)

    assert "radio block diagram" in description
    message = model.messages[0]
    assert message.content[0]["type"] == "text"
    assert message.content[1]["type"] == "image_url"
    assert message.content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_describe_image_rejects_invalid_image_bytes():
    model = FakeVisionModel()
    try:
        describe_image(b"not-an-image", "png", llm=model)
    except ValueError as exc:
        assert "could not be decoded" in str(exc)
    else:
        raise AssertionError("Invalid image bytes must be rejected.")
