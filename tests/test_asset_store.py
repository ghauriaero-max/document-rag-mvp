"""Tests for the independent text, table, and image asset registries."""
from io import BytesIO

from PIL import Image

from services.asset_store import get_registry, register_images, register_units, registry_counts
from services.extraction import ExtractedUnit
from services.image_extraction import extract_standalone_image


def test_text_and_tables_are_registered_in_separate_collections():
    state = {}
    units = [
        ExtractedUnit("text", "Power supply operates at 28 V.", {"source": "manual.pdf", "page": 2}),
        ExtractedUnit("table", "Parameter | Value\nVoltage | 28 V", {"source": "manual.pdf", "page": 3}, [["Parameter", "Value"], ["Voltage", "28 V"]]),
    ]
    assert register_units(state, units) == {"text": 1, "tables": 1}
    registry = get_registry(state)
    assert len(registry["text"]) == 1
    assert len(registry["tables"]) == 1
    assert next(iter(registry["tables"].values()))["table_data"][1] == ["Voltage", "28 V"]


def test_duplicate_units_are_not_registered_twice():
    state = {}
    unit = ExtractedUnit("text", "Unique content", {"source": "manual.pdf", "page": 1})
    assert register_units(state, [unit]) == {"text": 1, "tables": 0}
    assert register_units(state, [unit]) == {"text": 0, "tables": 0}


def test_original_images_have_an_independent_registry():
    stream = BytesIO()
    Image.new("RGB", (12, 8), "white").save(stream, format="PNG")
    asset = extract_standalone_image(stream.getvalue(), "diagram.png")
    state = {}
    assert register_images(state, [asset]) == 1
    assert register_images(state, [asset]) == 0
    assert registry_counts(state) == {"text": 0, "tables": 0, "images": 1}
    stored = next(iter(get_registry(state)["images"].values()))
    assert stored["content"] == stream.getvalue()
    assert stored["metadata"]["source"] == "diagram.png"
