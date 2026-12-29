"""SCRFD detection and five-point ArcFace alignment on upright protocol RGB pixels.

Geometry follows Immich ML v4.0.1, machine-learning/immich_ml/models/facial_recognition
(AGPL-3.0, see repository LICENSE). This implementation uses the original unfused
InsightFace graphs, validates tensor contracts and clips boxes to the request image.
"""

import json
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL.Image import Image

from mpm_ai.contracts import Options, Runtime
from mpm_ai.errors import Failure
from mpm_ai.schemas import FaceDetectionOptions, FaceRecognitionOptions

from . import SPEC

FACE_DETECTION_SIZE = 640
_STRIDES = (8, 16, 32)
_CROP = 112
_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
FloatArray = NDArray[np.float32]
Pixels = NDArray[np.uint8]


def _run(session: Any, rgb: Pixels, divisor: float) -> list[FloatArray]:
    # The image is RGB already. Both original graphs consume float32 NCHW.
    blob = cv2.dnn.blobFromImage(rgb, 1 / divisor, mean=(127.5,) * 3, swapRB=False)
    return cast(list[FloatArray], session.run(None, {session.get_inputs()[0].name: blob}))


def _decode(heads: list[FloatArray], minimum: float, scale: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    if len(heads) != 9:
        raise Failure(502, "invalid_result")

    levels = []
    for level, stride in enumerate(_STRIDES):
        side = FACE_DETECTION_SIZE // stride
        count = 2 * side**2
        # Each cell has two anchors. The original models omit the batch axis.
        scores, distances, offsets = heads[level::3]
        for head, channels in ((scores, 1), (distances, 4), (offsets, 10)):
            if head.shape != (count, channels) or not np.isfinite(head).all():
                raise Failure(502, "invalid_result")
        if (scores < 0).any() or (scores > 1).any():
            raise Failure(502, "invalid_result")
        indices = np.flatnonzero(scores[:, 0] >= minimum)
        row, col = np.divmod(indices // 2, side)
        centers = np.column_stack((col, row)).astype(np.float32) * stride
        delta = distances[indices] * stride
        boxes = np.column_stack((centers - delta[:, :2], centers + delta[:, 2:])) / scale
        points = (centers[:, None] + offsets[indices].reshape(-1, 5, 2) * stride) / scale
        levels.append((scores[indices, 0], boxes, points))

    scores, boxes, points = (np.concatenate(parts) for parts in zip(*levels))
    if not np.isfinite(boxes).all() or not np.isfinite(points).all():
        raise Failure(502, "invalid_result")
    rects = boxes.copy()
    rects[:, 2:] -= rects[:, :2]
    keep = cv2.dnn.NMSBoxes(rects.tolist(), scores.tolist(), 0.0, 0.4)
    indices = np.asarray(keep, dtype=np.intp).reshape(-1)
    return scores[indices], boxes[indices], points[indices]


def _align(image: Pixels, points: FloatArray) -> Pixels:
    # Least squares similarity transform, without reflection. In 2D the
    # rotation and scale can be solved together as a complex multiplication.
    mean = points.mean(axis=0)
    x, y = (points - mean).T
    target = _TEMPLATE.mean(axis=0)
    u, v = (_TEMPLATE - target).T
    denom = x @ x + y @ y
    if denom <= 0:
        raise Failure(502, "invalid_result")
    a, b = (x @ u + y @ v) / denom, (x @ v - y @ u) / denom
    rotation = np.array([[a, -b], [b, a]])
    transform = np.column_stack((rotation, target - rotation @ mean))
    if not np.isfinite(transform).all() or (a == 0 and b == 0):
        raise Failure(502, "invalid_result")
    return cast(Pixels, cv2.warpAffine(image, transform, (_CROP, _CROP)))


class FaceModel:
    def __init__(self, directory: Path, runtime: Runtime) -> None:
        # The store verifies both hashes and handles license confirmation.
        self.detector = runtime.session(directory / "det_10g.onnx")
        try:
            self.recognizer = runtime.session(directory / "w600k_r50.onnx")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self.detector = self.recognizer = None

    def predict(self, payload: Image | str, options: Options) -> list[dict[str, Any]]:
        if self.detector is None or self.recognizer is None:
            raise RuntimeError("face model closed")
        if not isinstance(payload, Image) or payload.mode != "RGB" or min(payload.size) == 0:
            raise ValueError("expected nonempty RGB image")
        if set(options) != {"detection", "recognition"}:
            raise ValueError("invalid face slots")
        minimum = FaceDetectionOptions.model_validate(options["detection"]).min_score
        FaceRecognitionOptions.model_validate(options["recognition"])

        rgb = np.asarray(payload)
        width, height = payload.size
        size = FACE_DETECTION_SIZE
        longest = max(width, height)
        w, h = max(1, width * size // longest), max(1, height * size // longest)
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        cv2.resize(rgb, (w, h), dst=canvas[:h, :w])
        # Immich and InsightFace use the rounded resized height for both axes.
        scores, boxes, landmarks = _decode(_run(self.detector, canvas, 128), minimum, h / height)
        boxes = np.clip(boxes.round(), 0, [width, height, width, height])
        results = []
        for score, box, points in zip(scores, boxes, landmarks, strict=True):
            x1, y1, x2, y2 = map(int, box)
            if x1 >= x2 or y1 >= y2:
                continue  # wholly in letterbox padding or outside the visible image
            outputs = _run(self.recognizer, _align(rgb, points), 127.5)
            if len(outputs) != 1:
                raise Failure(502, "invalid_result")
            embedding = outputs[0]
            if embedding.shape != (1, SPEC.dimension) or not np.isfinite(embedding).all() or not embedding.any():
                raise Failure(502, "invalid_result")
            results.append(
                {
                    "boundingBox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "score": float(score),
                    "embedding": json.dumps(embedding[0].tolist(), separators=(",", ":"), allow_nan=False),
                }
            )
        return results
