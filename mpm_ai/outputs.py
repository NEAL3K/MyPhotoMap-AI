"""Validate the task result before acknowledging an analysis as complete."""

import json
import math
from typing import Any

from .contracts import ModelSpec
from .errors import Failure


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _unit(value: Any) -> bool:
    return _number(value) and 0 <= value <= 1


def _vector(value: Any, spec: ModelSpec) -> bool:
    if not isinstance(value, str) or len(value) > 1_000_000:
        return False
    vector = json.loads(value)
    if not isinstance(vector, list) or len(vector) != spec.dimension or not all(map(_number, vector)):
        return False
    norm = math.hypot(*vector)
    return 0 < norm < math.inf and (spec.normalization != "l2" or abs(norm - 1) < 0.01)


def _ocr(value: Any) -> bool:
    if not isinstance(value, dict) or value.keys() != {"text", "textScore", "box", "boxScore"}:
        return False
    if not all(isinstance(items, list) for items in value.values()):
        return False
    lines = value["text"]
    return (
        len(lines) == len(value["textScore"]) == len(value["boxScore"]) <= 4096
        and len(value["box"]) == 8 * len(lines)
        and all(isinstance(line, str) and line.strip() for line in lines)
        and all(_unit(v) for field in ("textScore", "box", "boxScore") for v in value[field])
    )


def _face(face: Any, spec: ModelSpec, width: int, height: int) -> bool:
    if not isinstance(face, dict) or face.keys() != {"boundingBox", "embedding", "score"}:
        return False
    box = face["boundingBox"]
    return (
        isinstance(box, dict)
        and box.keys() == {"x1", "y1", "x2", "y2"}
        and all(map(_number, box.values()))
        and 0 <= box["x1"] < box["x2"] <= width
        and 0 <= box["y1"] < box["y2"] <= height
        and _unit(face["score"])
        and _vector(face["embedding"], spec)
    )


def validate(value: Any, spec: ModelSpec, width: int, height: int) -> None:
    try:
        if spec.task == "clip":
            valid = _vector(value, spec)
        elif spec.task == "ocr":
            valid = _ocr(value)
        else:
            valid = (
                isinstance(value, list)
                and len(value) <= 512
                and all(_face(face, spec, width, height) for face in value)
            )
        if valid and len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode()) <= 8 * 1024 * 1024:
            return
    except (TypeError, ValueError, OverflowError, RecursionError):
        pass
    raise Failure(502, "invalid_result")
