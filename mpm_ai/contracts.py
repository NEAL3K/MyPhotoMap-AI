"""Stable v1 adapter API. Only installed first-party modules are imported."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from PIL.Image import Image

Task = Literal["clip", "ocr", "facial-recognition"]
Device = Literal["cpu", "directml", "cuda"]
Options = dict[str, dict[str, Any]]


@dataclass(frozen=True)
class ModelSpec:
    task: Task
    model_name: str
    revision: str
    preprocessing: str
    dimension: int | None
    normalization: str
    devices: tuple[Device, ...] = ("cpu",)


class ModelStore(Protocol):
    def ready(self, spec: ModelSpec) -> bool:
        """Cheap local check only. No downloads or loading sessions."""
        ...

    def resolve(self, spec: ModelSpec) -> Path:
        """Return verified local directory or raise FileNotFoundError."""
        ...


class Runtime(Protocol):
    @property
    def device(self) -> Device: ...

    def session(self, model: Path | bytes, *, options: Any = None) -> Any:
        """Create checked ONNX Runtime InferenceSession on this device."""
        ...


class Model(Protocol):
    def predict(self, payload: Image | str, options: Options) -> Any:
        """Return just the task value in Immich wire form."""
        ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class Adapter:
    spec: ModelSpec
    load: Callable[[Path, Runtime], Model]


def _optional(name: str) -> Any:
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None


def discover() -> Iterable[Adapter]:
    for name in ("search", "ocr", "face"):
        module = _optional(f"mpm_ai.adapters.{name}")
        if module is not None:
            yield from module.adapters()


class Unavailable:
    def ready(self, spec: ModelSpec) -> bool:
        return False

    def resolve(self, spec: ModelSpec) -> Path:
        raise FileNotFoundError


def open_store(root: Path) -> ModelStore:
    module = _optional("mpm_ai.model_store")
    return Unavailable() if module is None else cast(ModelStore, module.create_store(root))
