"""Mount with the service's bearer authentication dependency at /v1/models."""

from concurrent.futures import Future
from threading import Thread
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, ValidationError

from mpm_ai.contracts import ModelStore

from . import Store, StoreError
from .store import Installation, io_code


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task: str
    modelName: str
    revision: str
    accepted: bool = False


async def _selection(request: Request) -> Selection:
    # Cap streamed bodies and avoid echoing attacker-provided data in validation errors.
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "invalid_content_type")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 16 * 1024:
            raise HTTPException(413, "request_too_large")
        data.extend(chunk)
    try:
        return Selection.model_validate_json(data)
    except ValidationError:
        raise HTTPException(422, "invalid_input") from None


SelectionBody = Annotated[Selection, Depends(_selection)]


def _start(item: Installation, accepted: bool) -> None:
    # Return only after the OS lock is held and the cancellation marker is in
    # place. Hashing and network operations run entirely in the worker thread.
    started: Future[None] = Future()

    def run() -> None:
        try:
            item.install(accepted=accepted, started=lambda: started.set_result(None))
        except (StoreError, OSError) as exc:
            # Failure after startup is already reflected by the store. Never
            # log upstream exceptions (including signed CDN locations).
            if not started.done():
                started.set_exception(exc)
        finally:
            if not started.done():
                started.set_exception(StoreError("io_error"))

    Thread(target=run, daemon=True, name="model-download").start()
    started.result()


def router(store: ModelStore) -> APIRouter:
    api = APIRouter()

    @api.get("")
    def models() -> dict[str, Any]:
        items = store.models.values() if isinstance(store, Store) else ()
        return {"models": [item.status() for item in items]}

    def manage(request: Selection, *, cancel: bool) -> dict[str, Any]:
        if not isinstance(store, Store):
            raise HTTPException(422, "unknown_model")
        try:
            item = store.find(request.task, request.modelName, request.revision)
            if cancel:
                item.cancel()
            else:
                _start(item, request.accepted)
            return item.status()
        except StoreError as exc:
            code = str(exc)
            status = {
                "busy": 429,
                "unknown_model": 422,
                "license_required": 409,
                "offline_only": 409,
            }
            raise HTTPException(status.get(code, 503), code) from None
        except OSError as exc:
            raise HTTPException(503, io_code(exc)) from None

    @api.post("/download", status_code=202)
    def download(request: SelectionBody) -> dict[str, Any]:
        return manage(request, cancel=False)

    @api.post("/cancel", status_code=202)
    def cancel(request: SelectionBody) -> dict[str, Any]:
        return manage(request, cancel=True)

    return api
