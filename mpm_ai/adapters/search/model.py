"""Protocol 1 clip implementation. Only the store may resolve model files."""

import json
import string
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from mpm_ai.contracts import ModelSpec, Options, Runtime
from mpm_ai.errors import Failure

from . import gemma

_PUNCTUATION = str.maketrans("", "", string.punctuation)
_GEMMA_VARIANTS = {"embeddinggemma-2-70-q8": "quantized", "embeddinggemma-2-70-fp16": "fp16"}


def _embedding(output: object, dimension: int | None) -> str:
    if not isinstance(output, np.ndarray) or output.shape != (1, dimension) or output.dtype.kind != "f":
        raise Failure(502, "invalid_result")
    row = output[0].astype(np.float32, copy=False)
    length = np.linalg.norm(row)
    if not np.isfinite(length) or length <= 0:
        raise Failure(502, "invalid_result")
    return json.dumps((row / length).tolist(), allow_nan=False, separators=(",", ":"))


def _rgb224(image: Image.Image) -> NDArray[np.uint8]:
    return np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC))


class SearchModel:
    def __init__(self, spec: ModelSpec, directory: Path, runtime: Runtime) -> None:
        self.spec = spec
        self._directory = directory
        self._runtime = runtime
        self._sessions: dict[str, Any] = {}
        self._tokenizer: Any = None
        self._lock = Lock()
        self._closed = False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._sessions.clear()
            self._tokenizer = None

    def _session(self, filename: str) -> Any:
        if filename not in self._sessions:
            path = self._directory / filename
            if self._runtime.device == "directml" and filename.startswith("onnx/vision_encoder_"):
                self._sessions[filename] = gemma.directml_session(path, self._runtime)
            else:
                self._sessions[filename] = self._runtime.session(path)
        return self._sessions[filename]

    def _encode(self, text: str, filename: str = "tokenizer.json") -> list[int]:
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_file(str(self._directory / filename)).compile()
        return list(self._tokenizer.encode(text).ids)

    def _gemma(self, payload: Image.Image | str, variant: str) -> object:
        if isinstance(payload, str):
            feed = gemma.inputs(self._encode(gemma.QUERY_PREFIX + payload))
        else:
            vision = self._session(f"onnx/vision_encoder_{variant}.onnx")
            feed = gemma.image_inputs(payload, vision)
        main = self._session(f"onnx/model_{variant}.onnx")
        return main.run(["sentence_embedding"], feed)[0]

    def _siglip_ids(self, payload: str, filename: str) -> list[int]:
        text = " ".join(payload.split()).translate(_PUNCTUATION).lower()
        if not text.strip():
            raise Failure(400, "invalid_input")
        ids = self._encode(text, filename)
        # Preserve EOS when truncating the 64-position input.
        return ids[:63] + [1] if len(ids) > 64 else ids + [0] * (64 - len(ids))

    def _siglip_fp16(self, payload: Image.Image | str) -> object:
        if isinstance(payload, str):
            ids = np.asarray([self._siglip_ids(payload, "tokenizer.json")], dtype=np.int64)
            return self._session("onnx/text_model_fp16.onnx").run(["pooler_output"], {"input_ids": ids})[0]
        rgb = _rgb224(payload).astype(np.float32)
        pixels = np.ascontiguousarray((rgb / 127.5 - 1).transpose(2, 0, 1)[None])
        return self._session("onnx/vision_model_fp16.onnx").run(["pooler_output"], {"pixel_values": pixels})[0]

    def _siglip(self, payload: Image.Image | str) -> object:
        if isinstance(payload, str):
            ids = self._siglip_ids(payload, "textual/tokenizer.json")
            feed = {"text": np.asarray([ids], dtype=np.int32)}
            return self._session("textual/model.onnx").run(["text_embedding"], feed)[0]
        return self._session("visual/model.onnx").run(["image_embedding"], {"image": _rgb224(payload)[None]})[0]

    def _chinese_clip(self, payload: Image.Image | str) -> object:
        # The Xenova FP32 graph declares both modalities even for a single fetch.
        pixels: NDArray[np.float32]
        if isinstance(payload, str):
            ids = self._encode(payload)
            if len(ids) <= 2:
                raise Failure(400, "invalid_input")
            if len(ids) > 512:
                ids = ids[:511] + [102]
            pixels = np.zeros((1, 3, 224, 224), dtype=np.float32)
            output = "text_embeds"
        else:
            ids = [101, 102]
            rgb = _rgb224(payload).astype(np.float32) / 255
            mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
            std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
            pixels = np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1)[None])
            output = "image_embeds"
        input_ids = np.asarray([ids], dtype=np.int64)
        feed = {"input_ids": input_ids, "attention_mask": np.ones_like(input_ids), "pixel_values": pixels}
        return self._session("onnx/model.onnx").run([output], feed)[0]

    def predict(self, payload: Image.Image | str, options: Options) -> str:
        if isinstance(payload, str):
            # These multilingual models need no locale switch. Accept the v1 language hint.
            if options.keys() != {"textual"} or options["textual"].keys() - {"language"} or not payload.strip():
                raise Failure(400, "invalid_input")
        elif (
            not isinstance(payload, Image.Image)
            or options != {"visual": {}}
            or payload.mode != "RGB"
            or min(payload.size) <= 0
        ):
            raise Failure(400, "invalid_image")
        # Session creation, use and teardown must not race, especially on DirectML.
        with self._lock:
            if self._closed:
                raise RuntimeError("model_closed")
            name = self.spec.model_name
            if name in _GEMMA_VARIANTS:
                result = self._gemma(payload, _GEMMA_VARIANTS[name])
            elif name == "siglip2-b16-224":
                result = self._siglip(payload)
            elif name == "siglip2-b16-224-fp16":
                result = self._siglip_fp16(payload)
            elif name == "chinese-clip-b16-rgb":
                result = self._chinese_clip(payload)
            else:
                raise ValueError("unsupported_model")
            return _embedding(result, self.spec.dimension)
