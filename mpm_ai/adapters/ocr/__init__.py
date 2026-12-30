"""PP-OCR bundles. Keep discovery independent of native inference libraries."""

from collections.abc import Iterable
from functools import partial
from pathlib import Path

from mpm_ai.contracts import Adapter, Model, ModelSpec, Runtime


def _load(name: str, directory: Path, runtime: Runtime) -> Model:
    from .model import OCR

    return OCR(name, directory, runtime)


def adapters() -> Iterable[Adapter]:
    for name in ("PP-OCRv6_medium", "PP-OCRv6_small", "PP-OCRv5_server"):
        spec = ModelSpec(
            "ocr",
            name,
            "paddle-onnx-r1",
            "bgr-db960-line-ctc-v1",
            None,
            "none",
            ("cpu", "directml", "cuda"),
        )
        yield Adapter(spec, partial(_load, name))
