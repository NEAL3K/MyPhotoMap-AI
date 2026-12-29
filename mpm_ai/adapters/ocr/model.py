"""Local PP-OCR inference. All sessions come from the device-checked runtime."""

import math
from pathlib import Path
from threading import Lock
from typing import Any

import cv2 as cv
import numpy as np
import yaml  # type: ignore[import-untyped]
from cv2.typing import MatLike
from PIL.Image import Image

from mpm_ai.contracts import Options, Runtime

from .geometry import Line, boxes, crop, reading_order


def _config(directory: Path, name: str, stage: str) -> dict[str, Any]:
    variant = name.split("_")[-1]
    config = yaml.safe_load((directory / f"{variant}_{stage}.yml").read_bytes())
    if config["Global"]["model_name"] != f"{name}_{stage}":
        raise ValueError("Mismatched OCR configuration")
    return dict(config["PostProcess"])


def _threshold(value: Any) -> float:
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Invalid OCR minScore")
    return float(value)


def _run(session: Any, image: MatLike) -> MatLike:
    tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
    (output,) = session.run(None, {session.get_inputs()[0].name: tensor})
    if (
        output.ndim < 2
        or output.size == 0
        or output.shape[0] != 1
        or not (output.min() >= -1e-5 and output.max() <= 1.00001)
    ):
        raise ValueError("Invalid OCR probabilities")
    return np.asarray(output[0])


def _line_input(patch: MatLike, *, classifier: bool) -> MatLike:
    width = min(192 if classifier else 3200, math.ceil(48 * patch.shape[1] / patch.shape[0]))
    padded = np.zeros((48, 192 if classifier else max(320, width), 3), np.float32)
    padded[:, :width] = cv.resize(patch, (width, 48)).astype(np.float32) / 127.5 - 1
    return padded


def _decode(scores: MatLike, alphabet: list[str]) -> tuple[str, float]:
    if scores.ndim != 2 or scores.shape[1] != len(alphabet):
        raise ValueError("Invalid OCR recognition shape")
    if not np.allclose(scores.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Invalid OCR recognition distribution")
    labels = scores.argmax(axis=1)
    # CTC collapses repeats before removing blanks, so A, blank, A gives AA.
    keep = (labels != 0) & np.r_[True, labels[1:] != labels[:-1]]
    if not keep.any():
        return "", 0.0
    text = "".join(alphabet[label] for label in labels[keep])
    return text, min(1.0, float(scores[keep, labels[keep]].mean()))


class OCR:
    def __init__(self, name: str, directory: Path, runtime: Runtime):
        self._lock = Lock()
        self._post = _config(directory, name, "det")
        recognition = _config(directory, name, "rec")
        if self._post["name"] != "DBPostProcess" or recognition["name"] != "CTCLabelDecode":
            raise ValueError("Unsupported OCR postprocessing")
        self._alphabet = ["", *recognition["character_dict"], " "]
        variant = name.split("_")[-1]
        self._det = self._cls = self._rec = None
        try:
            self._det = runtime.session(directory / f"{variant}_det.onnx")
            self._cls = runtime.session(directory / "line_cls.onnx")
            self._rec = runtime.session(directory / f"{variant}_rec.onnx")
            if self._rec.get_outputs()[0].shape[-1] != len(self._alphabet):
                raise ValueError("Mismatched OCR dictionary")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._det = self._cls = self._rec = None

    def predict(self, payload: Image | str, options: Options) -> dict[str, list[str] | list[float]]:
        if not isinstance(payload, Image) or payload.mode != "RGB" or min(payload.size) < 1:
            raise ValueError("OCR requires an RGB image")
        detection = options.get("detection", {})
        recognition = options.get("recognition", {})
        resolution = detection.get("maxResolution", 960)
        if type(resolution) is not int or not 32 <= resolution <= 4096:
            raise ValueError("Invalid OCR maxResolution")
        box_min = _threshold(detection.get("minScore", self._post["box_thresh"]))
        text_min = _threshold(recognition.get("minScore", 0.5))

        # DirectML forbids concurrent runs on one session. Stream one image
        # and one line at a time with bounded input widths on all devices.
        with self._lock:
            if self._det is None:
                raise RuntimeError("OCR model is closed")
            return self._predict(payload, resolution, box_min, text_min)

    def _predict(
        self, payload: Image, resolution: int, box_min: float, text_min: float
    ) -> dict[str, list[str] | list[float]]:
        longest = max(payload.size)
        width, height = (max(1, round(v * resolution / longest)) for v in payload.size)
        interpolation = cv.INTER_AREA if longest > resolution else cv.INTER_LINEAR
        rgb = cv.resize(np.asarray(payload), (width, height), interpolation=interpolation)
        image = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        w, h = (max(32, round(v / 32) * 32) for v in (width, height))
        pixels = cv.resize(image, (w, h)).astype(np.float32) / 255
        normalized = (pixels - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        prob = _run(self._det, normalized)
        if prob.shape != (1, h, w):
            raise ValueError("Invalid OCR detection shape")

        lines = []
        for quad, box_score in boxes(prob[0], image, self._post, box_min):
            patch, turns = crop(image, quad)
            orientation = _run(self._cls, _line_input(patch, classifier=True))
            if orientation.shape != (2,) or abs(float(orientation.sum()) - 1) > 1e-4:
                raise ValueError("Invalid OCR orientation")
            if orientation[1] > 0.9:
                patch = np.rot90(patch, 2)
                turns += 2
            scores = _run(self._rec, _line_input(patch, classifier=False))
            text, confidence = _decode(scores, self._alphabet)
            if text.strip() and confidence >= text_min:
                lines.append(Line(quad, turns, min(1.0, box_score), text, confidence))

        ordered = reading_order(lines)
        return {
            "box": [coord for line in ordered for coord in (line.quad / [width, height]).ravel().tolist()],
            "boxScore": [line.box_score for line in ordered],
            "text": [line.text for line in ordered],
            "textScore": [line.text_score for line in ordered],
        }
