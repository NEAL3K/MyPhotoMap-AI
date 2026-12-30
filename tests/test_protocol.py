import io
import json
from typing import Any

import pytest
from PIL import Image

from mpm_ai.contracts import ModelSpec
from mpm_ai.errors import Failure
from mpm_ai.outputs import validate
from mpm_ai.pipeline import get_entries
from mpm_ai.transforms import MAX_EDGE, decode_pil


@pytest.mark.parametrize(
    "entries",
    [
        '{"clip":{"visual":{"modelName":"x"},"visual":{"modelName":"x"}}}',
        '{"clip":{"visual":{"modelName":"x","options":{"path":"x"}}}}',
        '{"ocr":{"recognition":{"modelName":"a"}}}',
        '{"ocr":{"recognition":{"modelName":"a"},"detection":{"modelName":"b"}}}',
        '{"ocr":{"detection":{"modelName":"a","options":{"maxResolution":100000}},"recognition":{"modelName":"a"}}}',
        '{"facial-recognition":{"detection":{"modelName":"a","options":{"minScore":-1}},"recognition":{"modelName":"a"}}}',
    ],
)
def test_reject_unsupported_pipeline(entries: str) -> None:
    with pytest.raises(Failure, match="invalid_entries"):
        get_entries(entries, text=False)


def test_upstream_slots() -> None:
    for name, task, slots in [
        ("ViT-B-16-SigLIP2__webli", "clip", ["textual"]),
        ("ViT-B-16-SigLIP2__webli", "clip", ["visual"]),
        ("PP-OCRv5_mobile", "ocr", ["detection", "recognition"]),
        ("buffalo_l", "facial-recognition", ["detection", "recognition"]),
    ]:
        raw = {task: {slot: {"modelName": name} for slot in slots}}
        (entry,) = get_entries(json.dumps(raw), text="textual" in slots)
        assert entry.model_name == name and entry.task == task and set(entry.options) == set(slots)


def test_response_validation() -> None:
    clip = ModelSpec("clip", "x", "1", "rgb", 2, "l2")
    for broken in ("[0,0]", "[1,2]", "[NaN,0]", "[1]", "[true,0]", "[]"):
        with pytest.raises(Failure):
            validate(broken, clip, 0, 0)
    validate("[1,0]", clip, 0, 0)
    ocr = ModelSpec("ocr", "x", "1", "rgb", None, "none")
    result: dict[str, Any] = {"box": [], "text": [], "textScore": [], "boxScore": []}
    with pytest.raises(Failure):
        validate(dict(result, error="failed"), ocr, 10, 10)
    with pytest.raises(Failure):
        validate(dict(result, text=["line"]), ocr, 10, 10)
    validate({"box": [0, 0, 1, 0, 1, 1, 0, 1], "text": ["字"], "boxScore": [1], "textScore": [0.98]}, ocr, 10, 10)
    face = ModelSpec("facial-recognition", "x", "1", "rgb", 2, "none")
    bbox = {"x1": 1, "x2": 8, "y1": 0, "y2": 5}
    validate([{"boundingBox": bbox, "score": 0.9, "embedding": "[1,2]"}], face, 10, 10)
    with pytest.raises(Failure):
        validate([{"boundingBox": bbox, "score": 0.9, "embedding": "[1]"}], face, 10, 10)


def test_bounded_decoder() -> None:
    for width, encoding, reason in [(MAX_EDGE + 1, "PNG", "image_too_large"), (3, "GIF", "invalid_image")]:
        data = io.BytesIO()
        Image.new("RGB", (width, 2)).save(data, encoding)
        with pytest.raises(Failure, match=reason):
            decode_pil(data.getvalue())
    data = io.BytesIO()
    Image.new("RGB", (30, 20), (200, 5, 2)).save(data, "JPEG")
    pixel = decode_pil(data.getvalue()).getpixel((2, 2))
    assert isinstance(pixel, tuple) and pixel[0] > 190 and pixel[2] < 10
