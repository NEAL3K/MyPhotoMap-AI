"""EmbeddingGemma 2 community ONNX, 70 soft tokens, one nonempty RGB image."""

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from mpm_ai.contracts import Runtime
from mpm_ai.errors import Failure

QUERY_PREFIX = "task: search result | query: "
_BUDGET = 70
_PATCH = 16
_POOL = 3
_TILE = _PATCH * _POOL
_PATCHES = _BUDGET * _POOL**2
_DML_DIGESTS = {
    "vision_encoder_fp16.onnx": "af54a0fbd521130b2e07568126ef8e727dc262854c65b2550269b740f9946bdf",
    "vision_encoder_quantized.onnx": "6cf9e367c240b6969c0ca1da0cf15bde7c8881337cf97192d6b520997845524a",
}


def patches(image: Image.Image) -> tuple[dict[str, NDArray[Any]], int]:
    w, h = image.size
    scale = math.sqrt(_BUDGET * _TILE**2 / (w * h))
    cols, rows = int(w * scale / _TILE), int(h * scale / _TILE)
    if cols == 0:
        cols, rows = 1, min(h // w, _BUDGET)
    if rows == 0:
        cols, rows = min(w // h, _BUDGET), 1
    tokens = cols * rows
    if not 1 <= tokens <= _BUDGET:
        raise Failure(400, "invalid_image")
    resized = image.resize((cols * _TILE, rows * _TILE), Image.Resampling.BICUBIC)
    rgb = np.asarray(resized, dtype=np.float32) / 255
    x, y = cols * _POOL, rows * _POOL
    count = x * y
    values = np.zeros((1, _PATCHES, _PATCH**2 * 3), dtype=np.float32)
    positions = np.full((1, _PATCHES, 2), -1, dtype=np.int64)
    values[0, :count] = rgb.reshape(y, _PATCH, x, _PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(count, -1)
    positions[0, :count] = np.stack(np.meshgrid(np.arange(x), np.arange(y)), axis=-1).reshape(count, 2)
    return {"pixel_values": values, "pixel_position_ids": positions}, tokens


def inputs(ids: list[int], features: NDArray[Any] | None = None) -> dict[str, NDArray[Any]]:
    empty = np.empty((0, 512), dtype=np.float32)
    if features is None:
        # Do not let user-supplied modality placeholders consume nonexistent rows.
        if len(ids) > 8192:
            raise Failure(413, "request_too_large")
        if any(i in (0, 1, 2, 255999, 256000) or 258880 <= i <= 258884 for i in ids[1:-1]):
            raise Failure(400, "invalid_input")
        features = empty
    input_ids = np.asarray([ids], dtype=np.int64)
    return {
        "input_ids": input_ids,
        "attention_mask": np.ones_like(input_ids),
        "image_features": features,
        "audio_features": empty,
        "video_features": empty,
    }


def image_inputs(image: Image.Image, vision: Any) -> dict[str, NDArray[Any]]:
    feed, tokens = patches(image)
    features = vision.run(["image_features"], feed)[0]
    if not isinstance(features, np.ndarray) or features.shape != (tokens, 512) or not np.isfinite(features).all():
        raise Failure(502, "invalid_result")
    return inputs([2, 255999] + [258880] * tokens + [258882, 1], features)


def directml_graph(path: Path) -> bytes:
    import onnx

    # In these specific graphs all 128 target shapes contain only positive sizes
    # and inferred -1 for B=1 and 630 patches. No literal zero can be reinterpreted.
    graph = onnx.load(path, load_external_data=False)
    changes = 0
    for node in graph.graph.node:
        if node.op_type == "Reshape":
            for attr in node.attribute:
                if attr.name == "allowzero" and attr.i == 1:
                    attr.i = 0
                    changes += 1
    data: bytes = graph.SerializeToString()
    if changes != 128 or hashlib.sha256(data).hexdigest() != _DML_DIGESTS.get(path.name):
        raise ValueError("incompatible_vision_graph")
    return data


def directml_session(path: Path, runtime: Runtime) -> Any:
    import onnxruntime as ort

    graph = directml_graph(path)
    weights = path.with_name(path.name + "_data")
    buffer = np.memmap(weights, dtype=np.uint8, mode="r")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.add_external_initializers_from_files_in_memory([weights.name], [buffer], [buffer.nbytes])
    return runtime.session(graph, options=options)
