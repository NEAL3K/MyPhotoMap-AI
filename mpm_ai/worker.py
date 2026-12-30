"""One spawned process per resident model. Process exit also frees provider arenas."""

import json
import multiprocessing as mp
import os
from contextlib import suppress
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from .contracts import Adapter, Device, Model, ModelSpec, Options, discover
from .errors import DeviceUnavailable, Failure
from .outputs import validate
from .runtime import OrtRuntime
from .transforms import decode_pil


def _failure(exc: Exception) -> Failure:
    if isinstance(exc, Failure):
        return exc
    if isinstance(exc, FileNotFoundError):
        return Failure(503, "model_missing")
    if isinstance(exc, DeviceUnavailable):
        return Failure(503, "device_unavailable")
    if isinstance(exc, MemoryError) or any(
        marker in str(exc).lower()
        for marker in ("out of memory", "out_of_memory", "e_outofmemory", "failed to allocate memory", "bad_alloc")
    ):
        return Failure(503, "out_of_memory")
    return Failure(500, "inference_failed")


def _serve(pipe: Connection, spec: ModelSpec, directory: Path, device: Device, supplied: Adapter | None) -> None:
    # Never forward third-party provider diagnostics, stderr, or arbitrary exceptions.
    os.environ.pop("PHOTOMAP_AI_TOKEN", None)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            with suppress(OSError):
                os.dup2(sink.fileno(), fd)
    model: Model | None = None
    runtime = OrtRuntime(device)
    try:
        while (request := pipe.recv()) is not None:
            raw, options = request
            try:
                try:
                    payload = decode_pil(raw) if isinstance(raw, bytes) else raw
                except Failure as exc:
                    # Only these decoder rejections occur before touching the model.
                    if (exc.status, exc.code) not in {(400, "invalid_image"), (413, "image_too_large")}:
                        raise
                    pipe.send_bytes(json.dumps({"input_error": exc.code, "status": exc.status}).encode())
                    del raw, request
                    continue
                width, height = (0, 0) if isinstance(payload, str) else payload.size
                if model is None:
                    adapter = supplied or next(item for item in discover() if item.spec == spec)
                    model = adapter.load(directory, runtime)
                value = model.predict(payload, options)
                validate(value, spec, width, height)
                reply = {"value": value, "width": width, "height": height, "device": runtime.verified}
                pipe.send_bytes(json.dumps(reply, ensure_ascii=False, allow_nan=False).encode())
                del payload, raw, request, reply, value
            except Exception as exc:
                error = _failure(exc)
                pipe.send_bytes(json.dumps({"error": error.code, "status": error.status}).encode())
                return
    except (EOFError, OSError):
        pass
    finally:
        if model is not None:
            with suppress(Exception):
                model.close()
        pipe.close()


class Worker:
    def __init__(self, spec: ModelSpec, directory: Path, device: Device, supplied: Adapter | None):
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, spec, directory, device, supplied), daemon=True)
        try:
            self.process.start()
        except Exception:
            self.pipe.close()
            raise
        finally:
            child.close()

    def exchange(self, payload: str | bytes, options: Options) -> dict[str, Any]:
        try:
            self.pipe.send((payload, options))
            message: dict[str, Any] = json.loads(self.pipe.recv_bytes(9 * 1024 * 1024))
        except (EOFError, OSError, ValueError):
            raise Failure(503, "worker_exited") from None
        if "error" in message:
            raise Failure(message["status"], message["error"])
        return message

    def close(self, force: bool = False) -> None:
        if not force and self.process.is_alive():
            with suppress(OSError):
                self.pipe.send(None)
            self.process.join(2)
        if self.process.is_alive():
            self.process.terminate()
        self.process.join()
        self.pipe.close()
        self.process.close()
