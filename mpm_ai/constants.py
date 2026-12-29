"""Adapted 2026-12-30 from immich_model. See NOTICE.md."""

from enum import Enum


class StrEnum(str, Enum):
    """enum.StrEnum without the 3.11 floor."""

    __str__ = str.__str__


class ModelTask(StrEnum):
    FACIAL_RECOGNITION = "facial-recognition"
    OCR = "ocr"
    SEARCH = "clip"


class Submodel(StrEnum):
    """The per-model output subdirectories that may hold a model.onnx, in export order."""

    TEXTUAL = "textual"
    VISUAL = "visual"
    DETECTION = "detection"
    RECOGNITION = "recognition"
