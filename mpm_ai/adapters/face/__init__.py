"""Offline-only InsightFace buffalo_l pair. Discovery never imports the inference stack."""

from pathlib import Path

from mpm_ai.contracts import Adapter, Model, ModelSpec, Runtime

SPEC = ModelSpec(
    task="facial-recognition",
    model_name="buffalo_l",
    revision="d09715916a0778919a770c343533641e250b8699",
    preprocessing="rgb-scrfd640-arcface112-v1",
    dimension=512,
    normalization="none",
    devices=("cpu", "directml", "cuda"),
)


def _load(directory: Path, runtime: Runtime) -> Model:
    from .inference import FaceModel

    return FaceModel(directory, runtime)


def adapters() -> tuple[Adapter, ...]:
    return (Adapter(SPEC, _load),)
