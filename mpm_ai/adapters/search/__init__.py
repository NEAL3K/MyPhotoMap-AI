"""Offline, paired image and text encoders. Discovery never imports the ML stack."""

from collections.abc import Iterable
from functools import partial
from pathlib import Path

from mpm_ai.contracts import Adapter, Device, Model, ModelSpec, Runtime

_DEVICES: tuple[Device, ...] = ("cpu", "cuda", "directml")
_GEMMA_REVISION = "daa72c51243991dfcaf9f9137d2c573d8f7790c0"
_GEMMA_PREPROCESSING = "gemma2-rgb70-searchquery-v1"


def _load(spec: ModelSpec, directory: Path, runtime: Runtime) -> Model:
    if runtime.device not in spec.devices:
        raise ValueError("unsupported_device")
    from .model import SearchModel

    return SearchModel(spec, directory, runtime)


def adapters() -> Iterable[Adapter]:
    for name, revision, preprocessing, dimension in (
        ("embeddinggemma-2-70-fp16", _GEMMA_REVISION, _GEMMA_PREPROCESSING, 768),
        ("embeddinggemma-2-70-q8", _GEMMA_REVISION, _GEMMA_PREPROCESSING, 768),
        ("siglip2-b16-224", "81999505043a05dbc3ff4c6ba9932d93a15216a4", "siglip2-rgb224-canonical64-v1", 768),
        ("siglip2-b16-224-fp16", "dedd1e35000301332db9d8d769b3c0f9d5af72ad", "siglip2-rgb224-canonical64-v1", 768),
        ("chinese-clip-b16-rgb", "f26904860903e70e050b8f48255e5f48401816e9", "cnclip-rgb224-512-v1", 512),
    ):
        spec = ModelSpec("clip", name, revision, preprocessing, dimension, "l2", _DEVICES)
        yield Adapter(spec, partial(_load, spec))
