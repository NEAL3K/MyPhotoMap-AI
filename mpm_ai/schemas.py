"""Immich v4.0.1 wire options, restricted 2026-12-30. See NOTICE.md."""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from .constants import ModelTask, Submodel

InferenceResponse = dict[str, Any]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class VisualOptions(Options):
    pass


class TextualOptions(Options):
    language: str | None = Field(None, min_length=1, max_length=32)


class FaceDetectionOptions(Options):
    min_score: Score = Field(0.7, alias="minScore")


class FaceRecognitionOptions(Options):
    pass


class TextDetectionOptions(Options):
    max_resolution: int = Field(736, alias="maxResolution", ge=32, le=4096)
    min_score: Score = Field(0.5, alias="minScore")


class TextRecognitionOptions(Options):
    min_score: Score = Field(0.9, alias="minScore")


SLOT_OPTIONS: dict[ModelTask, dict[Submodel, type[Options]]] = {
    ModelTask.SEARCH: {Submodel.VISUAL: VisualOptions, Submodel.TEXTUAL: TextualOptions},
    ModelTask.FACIAL_RECOGNITION: {
        Submodel.DETECTION: FaceDetectionOptions,
        Submodel.RECOGNITION: FaceRecognitionOptions,
    },
    ModelTask.OCR: {Submodel.DETECTION: TextDetectionOptions, Submodel.RECOGNITION: TextRecognitionOptions},
}
