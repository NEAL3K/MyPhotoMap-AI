"""Serialize inference until there is measured headroom for parallel execution."""

import asyncio
from collections.abc import Iterable
from typing import Any

from . import __version__
from .config import Settings
from .contracts import Adapter, Device, ModelSpec, ModelStore, discover
from .errors import Failure
from .pipeline import Entry
from .runtime import available, probe_cuda
from .schemas import InferenceResponse
from .worker import Worker

FALLBACK_REASONS = {
    "out_of_memory": "oom",
    "worker_exited": "worker-exit",
    "device_unavailable": "device-unavailable",
}


class Residency:
    """Report a downgrade only when the entire request succeeds."""

    def __init__(self, requested: bool):
        self.requested = requested
        self.shared = False
        self.fallback_reason: str | None = None


class Scheduler:
    def __init__(self, settings: Settings, store: ModelStore, adapters: Iterable[Adapter] | None):
        self.settings = settings
        self.store = store
        self.injected = adapters is not None
        self.registry: dict[tuple[str, str], Adapter] = {}
        for adapter in discover() if adapters is None else adapters:
            spec = adapter.spec
            key = (spec.task, spec.model_name)
            if (
                key in self.registry
                or spec.task not in ("clip", "ocr", "facial-recognition")
                or not all((spec.model_name, spec.revision, spec.preprocessing, spec.normalization, spec.devices))
                or (spec.task == "ocr" and (spec.dimension is not None or spec.normalization != "none"))
                or (spec.task != "ocr" and (spec.dimension is None or spec.dimension <= 0))
            ):
                raise ValueError("invalid or duplicate model specification")
            self.registry[key] = adapter
        self.supported = available(settings.device)
        self.gpu_memory: float | None = None
        if self.supported and settings.device == "cuda":
            self.supported, self.gpu_memory = probe_cuda()
        self.lock = asyncio.Lock()
        self.resident: dict[ModelSpec, Worker] = {}
        self.actual: dict[ModelSpec, Device | None] = {}
        self.expiry: dict[ModelSpec, asyncio.TimerHandle] = {}
        self.closing: set[asyncio.Task[None]] = set()
        self.failed_devices: set[ModelSpec] = set()

    def _ready(self, spec: ModelSpec) -> bool:
        try:
            return self.store.ready(spec)
        except Exception:
            return False

    def capabilities(self) -> dict[str, Any]:
        device = self.settings.device
        return {
            "protocolVersion": 1,
            "gpuResidency": self.supported and device == "cuda",
            **({"gpuMemoryGb": self.gpu_memory} if self.gpu_memory is not None else {}),
            "serviceVersion": __version__,
            "features": sorted({task for task, _ in self.registry}),
            "models": [
                {
                    "task": spec.task,
                    "modelName": spec.model_name,
                    "revision": spec.revision,
                    "preprocessing": spec.preprocessing,
                    "dimension": spec.dimension,
                    "normalization": spec.normalization,
                    "device": device,
                    "ready": self.supported
                    and device in spec.devices
                    and spec not in self.failed_devices
                    and self._ready(spec),
                    "loaded": spec in self.actual,
                    "actualDevice": self.actual.get(spec),
                }
                for spec in (item.spec for item in self.registry.values())
            ],
        }

    def _expire(self, spec: ModelSpec, *, force: bool = False) -> None:
        self.actual.pop(spec, None)
        if handle := self.expiry.pop(spec, None):
            handle.cancel()
        if worker := self.resident.pop(spec, None):
            closing = asyncio.create_task(asyncio.to_thread(worker.close, force))
            self.closing.add(closing)
            closing.add_done_callback(self.closing.discard)

    async def _drain(self) -> None:
        if self.closing:
            await asyncio.shield(asyncio.gather(*self.closing))

    async def close(self) -> None:
        for spec in list(self.resident):
            self._expire(spec)
        await self._drain()

    async def release(self) -> None:
        async with self.lock:
            await self.close()

    async def _run(
        self, adapter: Adapter, entry: Entry, payload: bytes | str, shared: bool, interactive: bool
    ) -> dict[str, Any]:
        spec = adapter.spec
        device = self.settings.device
        if not self.supported or device not in spec.devices:
            raise Failure(503, "device_unavailable")
        if not await asyncio.to_thread(self._ready, spec):
            self._expire(spec)
            raise Failure(503, "model_missing")

        if shared:
            # A missing task may already be indexed on this image. Keep one model per task.
            for other in list(self.resident):
                if other.task == spec.task and other != spec:
                    self._expire(other)
        elif device != "cpu" and not (interactive and spec in self.resident):
            for other in self.resident.keys() - {spec}:
                self._expire(other)
        if handle := self.expiry.pop(spec, None):
            handle.cancel()
        await self._drain()
        if spec not in self.resident:
            if not shared and device == "cpu" and len(self.resident) >= 2:
                self._expire(next(iter(self.resident)))
                await self._drain()
            try:
                directory = await asyncio.to_thread(self.store.resolve, spec)
            except FileNotFoundError:
                raise Failure(503, "model_missing") from None
            except Exception:
                raise Failure(503, "model_unavailable") from None
            self.resident[spec] = Worker(spec, directory, device, adapter if self.injected else None)

        worker = self.resident.pop(spec)
        self.resident[spec] = worker
        try:
            result = await asyncio.to_thread(worker.exchange, payload, entry.options)
        except BaseException:
            # Never reuse a failed or cancelled native session.
            self._expire(spec, force=True)
            raise
        self.expiry[spec] = asyncio.get_running_loop().call_later(self.settings.idle_seconds, self._expire, spec)
        if "input_error" in result:
            # The decoder rejected this request. Preserve the prior loaded/device state.
            raise Failure(result["status"], result["input_error"])
        self.failed_devices.discard(spec)
        self.actual[spec] = result["device"]
        return result

    async def predict(
        self, entries: list[Entry], payload: bytes | str, mode: Residency
    ) -> tuple[InferenceResponse, Device | None]:
        try:
            adapters = [self.registry[(entry.task, entry.model_name)] for entry in entries]
        except KeyError:
            raise Failure(422, "unknown_model") from None
        response: InferenceResponse = {}
        verified = True
        async with self.lock:
            mode.shared = mode.requested and isinstance(payload, bytes) and self.settings.device == "cuda"
            interactive = len(entries) == 1 and entries[0].task in {"clip", "ocr"}
            for entry, adapter in zip(entries, adapters, strict=True):
                for attempt in range(2):
                    try:
                        result = await self._run(adapter, entry, payload, mode.shared, interactive)
                        break
                    except Failure as exc:
                        if mode.shared and exc.code in FALLBACK_REASONS:
                            mode.shared = False
                            mode.fallback_reason = FALLBACK_REASONS[exc.code]
                            await self.close()
                            continue
                        if exc.code == "device_unavailable":
                            self.failed_devices.add(adapter.spec)
                        if exc.code != "out_of_memory" or attempt:
                            raise
                        await self.close()  # Reclaim all idle allocations and retry the same model once.
                response[entry.task] = result["value"]
                verified &= result["device"] == self.settings.device
                if isinstance(payload, bytes):
                    response.update(imageWidth=result["width"], imageHeight=result["height"])
        return response, self.settings.device if verified else None
