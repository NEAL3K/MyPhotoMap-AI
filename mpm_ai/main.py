"""Immich ML endpoints adapted 2026-12-30 for authenticated loopback use. See NOTICE.md."""

import asyncio
import hmac
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.datastructures import Headers, UploadFile
from starlette.formparsers import FormParser, MultiPartException, MultiPartParser
from starlette.types import ASGIApp, Receive, Scope, Send

from .config import Settings
from .contracts import Adapter, ModelStore, _optional, open_store
from .errors import Failure
from .pipeline import get_entries
from .scheduler import Residency, Scheduler

RESIDENCY = "X-PhotoMap-AI-Residency"
MAX_BODY = 16 * 1024 * 1024
MAX_FIELD = 16 * 1024


class PreviewParser(MultiPartParser):
    # The streaming body cap always fires before a file would reach disk.
    spool_max_size = MAX_BODY + 1
    complete = False

    def on_end(self) -> None:
        self.complete = True


class LocalAccess:
    def __init__(self, app: ASGIApp, settings: Settings):
        self.app = app
        self.expected = f"Bearer {settings.token}".encode()
        self.authority = f"127.0.0.1:{settings.port}"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host = headers.getlist("host")
        auth = headers.getlist("authorization")
        if (
            not scope.get("client")
            or scope["client"][0] != "127.0.0.1"
            or host != [self.authority]
            or "origin" in headers
            or "sec-fetch-site" in headers
        ):
            await JSONResponse({"detail": "forbidden"}, 403)(scope, receive, send)
            return
        if not (scope["method"] == "GET" and scope["path"] == "/ping"):
            if len(auth) != 1 or not hmac.compare_digest(auth[0].encode("latin1"), self.expected):
                await JSONResponse({"detail": "unauthorized"}, 401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


async def _inputs(request: Request) -> tuple[str, bytes | str]:
    content = request.headers.get("content-type", "").partition(";")[0].lower()
    limit = MAX_BODY if content == "multipart/form-data" else 2 * MAX_FIELD
    try:
        if int(request.headers.get("content-length", "0")) > limit:
            raise Failure(413, "request_too_large")

        async def stream() -> AsyncGenerator[bytes]:
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise Failure(413, "request_too_large")
                yield chunk

        if content == "multipart/form-data":
            parser = PreviewParser(request.headers, stream(), max_fields=2, max_files=1, max_part_size=MAX_FIELD)
            form = await parser.parse()
            if not parser.complete:
                await form.close()
                raise Failure(400, "invalid_form")
        elif content == "application/x-www-form-urlencoded":
            form = await FormParser(request.headers, stream(), max_fields=2).parse()
        else:
            raise Failure(415, "invalid_content_type")
    except (MultiPartException, ValueError, KeyError):
        raise Failure(400, "invalid_form") from None

    try:
        entries, image, text = form.get("entries"), form.get("image"), form.get("text")
        if len(form.multi_items()) != 2 or not isinstance(entries, str) or len(entries.encode()) > MAX_FIELD:
            raise Failure(422, "invalid_entries")
        if isinstance(image, UploadFile):
            return entries, await image.read()
        if isinstance(text, str) and text.strip() and len(text.encode()) <= MAX_FIELD:
            return entries, text
        raise Failure(400, "invalid_input")
    finally:
        await form.close()


def create_app(
    settings: Settings, *, adapters: Iterable[Adapter] | None = None, store: ModelStore | None = None
) -> FastAPI:
    store = store if store is not None else open_store(settings.home)
    scheduler = Scheduler(settings, store, adapters)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await scheduler.close()

    app = FastAPI(lifespan=lifespan, openapi_url=None, redirect_slashes=False)
    app.add_middleware(LocalAccess, settings=settings)
    management = _optional("mpm_ai.model_store.management") if _optional("mpm_ai.model_store") else None
    if management is not None:
        app.include_router(management.router(store), prefix="/v1/models")

    @app.get("/ping")
    async def ping() -> PlainTextResponse:
        return PlainTextResponse("pong")

    @app.get("/v1/capabilities")
    def capabilities() -> dict[str, Any]:
        return scheduler.capabilities()

    @app.post("/v1/release")
    async def release() -> dict[str, bool]:
        await scheduler.release()
        return {"released": True}

    active = 0

    @app.post("/predict")
    async def predict(request: Request) -> JSONResponse:
        nonlocal active
        if active >= settings.max_requests:
            return JSONResponse({"detail": "busy"}, 429)
        active += 1
        mode = Residency(request.headers.get(RESIDENCY) == "shared")
        try:
            async with asyncio.timeout(settings.timeout_seconds):
                raw, payload = await _inputs(request)
                entries = get_entries(raw, text=isinstance(payload, str))
                # Once the full body is consumed the next ASGI event is disconnect.
                job = asyncio.create_task(scheduler.predict(entries, payload, mode))
                disconnect = asyncio.ensure_future(request.receive())
                try:
                    await asyncio.wait((job, disconnect), return_when=asyncio.FIRST_COMPLETED)
                    if not job.done():
                        raise Failure(499, "cancelled")
                    result, device = job.result()
                finally:
                    disconnect.cancel()
                    job.cancel()
                    await asyncio.gather(job, disconnect, return_exceptions=True)
                headers = {"Cache-Control": "no-store"}
                if mode.fallback_reason:
                    headers[RESIDENCY] = "fallback"
                    headers["X-PhotoMap-AI-Fallback-Reason"] = mode.fallback_reason
                elif mode.shared:
                    headers[RESIDENCY] = "shared"
                if device is not None:
                    headers["X-PhotoMap-AI-Device"] = device
                return JSONResponse(result, headers=headers)
        except Failure as exc:
            return JSONResponse({"detail": exc.code}, exc.status)
        except TimeoutError:
            return JSONResponse({"detail": "timeout"}, 504)
        except Exception:
            return JSONResponse({"detail": "inference_failed"}, 500)
        finally:
            active -= 1

    return app
