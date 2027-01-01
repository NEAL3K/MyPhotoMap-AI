"""Local socket integration. Fixtures are never installed or discovered as models."""

import io
import json
import os
import secrets
import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnx
import pytest
import uvicorn
from onnx import TensorProto, helper
from PIL import Image

from mpm_ai.config import Settings
from mpm_ai.contracts import Adapter, Device, ModelSpec, Options, Runtime
from mpm_ai.main import MAX_BODY, create_app
from mpm_ai.runtime import PROVIDERS

DEVICES: tuple[Device, ...] = ("cpu", "directml", "cuda")
SEARCH = ModelSpec("clip", "rgb", "1", "pixel", 3, "none", DEVICES)
OCR = ModelSpec("ocr", "lines", "1", "upright", None, "none", DEVICES)
FACE = ModelSpec("facial-recognition", "faces", "1", "upright", 3, "none", DEVICES)
TEXT = '{"clip":{"textual":{"modelName":"rgb"}}}'
VISUAL = '{"clip":{"visual":{"modelName":"rgb"}}}'
READ = '{"ocr":{"detection":{"modelName":"lines"},"recognition":{"modelName":"lines"}}}'
FACES = '{"facial-recognition":{"detection":{"modelName":"faces"},"recognition":{"modelName":"faces"}}}'


def graph() -> bytes:
    # Compute twice the RGB channels with a real ONNX kernel.
    node = helper.make_node("Add", ["in", "in"], ["out"])
    tensors = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3]) for name in ("in", "out")]
    network = helper.make_graph([node], "channel_add", tensors[:1], tensors[1:])
    model = helper.make_model(network, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    return bytes(model.SerializeToString())


class Store:
    def __init__(self, root: Path):
        self.root = root

    def ready(self, spec: ModelSpec) -> bool:
        return (self.root / "ok").exists()

    def resolve(self, spec: ModelSpec) -> Path:
        if not self.ready(spec) or (self.root / "broken").exists():
            raise FileNotFoundError
        return self.root


class Probe:
    def __init__(self, directory: Path, runtime: Runtime):
        self.root = directory
        import onnxruntime as ort

        options = ort.SessionOptions()
        if runtime.device != "cpu":
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        self.session = runtime.session(graph(), options=options)
        assert self.session.get_providers()[0] == PROVIDERS[runtime.device]
        with (self.root / "loads").open("a") as loads:
            loads.write("load\n")

    def predict(self, payload: Image.Image | str, options: Options) -> Any:
        if isinstance(payload, str):
            if payload == "exit":
                os._exit(3)
            if payload == "error":
                raise RuntimeError("private")
            if payload == "oom" and not (self.root / "retried").exists():
                (self.root / "retried").touch()
                raise MemoryError
            if payload == "bad":
                return "[1,2]"
            if payload in ("slow", "hang"):
                (self.root / "active").touch()
                time.sleep(0.65 if payload == "slow" else 30)
            values = [len(payload), 2, 3]
        else:
            assert payload.mode == "RGB" and not payload.info
            values = list(payload.getpixel((0, 0)))  # type: ignore[arg-type]
        result = self.session.run(None, {"in": np.array([values], dtype=np.float32)})
        return json.dumps(result[0][0].tolist())

    def close(self) -> None:
        self.session = None
        (self.root / "closed").touch()


class EmptyOcr:
    def __init__(self, directory: Path, runtime: Runtime):
        pass

    def predict(self, payload: Image.Image | str, options: Options) -> Any:
        return {"text": [], "box": [], "boxScore": [], "textScore": []}

    def close(self) -> None:
        pass


class EmptyFaces(EmptyOcr):
    def predict(self, payload: Image.Image | str, options: Options) -> Any:
        return []


def preview() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (12, 8), (175, 33, 11)).save(buffer, "PNG")
    return buffer.getvalue()


def wait_for(condition: Any, timeout: float = 10) -> None:
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= end:
            pytest.fail("timed out")
        time.sleep(0.02)


@contextmanager
def running(root: Path, **limits: Any) -> Iterator[httpx.Client]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        config = Settings(secrets.token_urlsafe(32), root, port, **limits)
        app = create_app(
            config,
            adapters=[Adapter(SEARCH, Probe), Adapter(OCR, EmptyOcr), Adapter(FACE, EmptyFaces)],
            store=Store(root),
        )
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False, proxy_headers=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            wait_for(lambda: server.started)
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}",
                trust_env=False,
                timeout=20,
                headers={"Authorization": "Bearer " + config.token},
            ) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive()


def post(client: httpx.Client, text: str = "文字") -> httpx.Response:
    return client.post("/predict", files={"entries": (None, TEXT), "text": (None, text)})


def image(client: httpx.Client, entries: str = VISUAL, raw: bytes | None = None) -> httpx.Response:
    return client.post(
        "/predict",
        data={"entries": entries},
        files={"image": ("test.png", raw if raw is not None else preview(), "image/png")},
    )


def status(client: httpx.Client) -> dict[str, Any]:
    result: dict[str, Any] = client.get("/v1/capabilities").json()["models"][0]
    return result


def test_access_limits_and_availability(tmp_path: Path) -> None:
    with running(tmp_path) as client:
        wrong = {"Authorization": "Bearer invalid"}
        assert client.get("/ping", headers=wrong).text == "pong"
        assert client.get("/v1/capabilities", headers=wrong).status_code == 401
        assert client.post("/predict", headers=wrong).status_code == 401
        assert client.get("/v1/models", headers=wrong).status_code == 401
        assert client.get("/v1/capabilities/").status_code == 404
        assert client.get("/ping", headers={"Host": "elsewhere"}).status_code == 403
        assert client.get("/ping", headers={"Origin": "https://example.invalid"}).status_code == 403
        assert not status(client)["ready"]
        assert post(client).json() == {"detail": "model_missing"}
        (tmp_path / "ok").touch()
        assert status(client)["ready"] and not status(client)["loaded"]
        assert not (tmp_path / "loads").exists()
        assert image(client, VISUAL.replace("rgb", "../model")).json() == {"detail": "unknown_model"}
        assert image(client, TEXT).status_code == 422
        assert image(client, "{}").status_code == 422
        assert (
            client.post(
                "/predict", files={"text": (None, "x"), "entries": (None, TEXT), "image": ("x", preview())}
            ).status_code
            == 422
        )
        assert image(client, raw=b"0" * MAX_BODY).status_code == 413
        (tmp_path / "broken").touch()
        assert post(client).status_code == 503
        (tmp_path / "broken").unlink()
        assert image(client).status_code == 200
        rejected = image(client, raw=b"truncated")
        assert rejected.status_code == 400 and rejected.json() == {"detail": "invalid_image"}
        assert image(client).status_code == 200
        assert (tmp_path / "loads").read_text().splitlines() == ["load"]
        (tmp_path / "ok").unlink()
        assert post(client).status_code == 503
        assert not status(client)["loaded"]


def test_device_and_wire(tmp_path: Path) -> None:
    (tmp_path / "ok").touch()
    device = os.getenv("TEST_DEVICE", "cpu")
    with running(tmp_path, device=device) as client:
        assert status(client)["device"] == device
        assert status(client)["actualDevice"] is None
        result = image(client)
        assert result.status_code == 200, result.text
        assert result.headers["X-PhotoMap-AI-Device"] == device
        assert status(client)["actualDevice"] == device
        assert result.json() == {"clip": "[350.0, 66.0, 22.0]", "imageWidth": 12, "imageHeight": 8}
        assert post(client).json() == {"clip": "[4.0, 4.0, 6.0]"}
        assert client.post("/predict", data={"entries": TEXT, "text": "abc"}).json()["clip"] == "[6.0, 4.0, 6.0]"
        assert (tmp_path / "loads").read_text().splitlines() == ["load"]
        combined = json.dumps(json.loads(READ) | json.loads(FACES))
        no_sessions = image(client, combined)
        assert "X-PhotoMap-AI-Device" not in no_sessions.headers
        result = no_sessions.json()
        assert result["ocr"] == {"text": [], "box": [], "boxScore": [], "textScore": []}
        assert result["facial-recognition"] == []
        assert not status(client)["loaded"]
        assert status(client)["actualDevice"] is None
    assert (tmp_path / "closed").exists()


def test_concurrency_expiry_and_reload(tmp_path: Path) -> None:
    (tmp_path / "ok").touch()
    with running(tmp_path, idle_seconds=0.3, max_requests=2) as client, ThreadPoolExecutor(2) as pool:
        assert post(client).status_code == 200
        first = pool.submit(post, client, "slow")
        wait_for((tmp_path / "active").exists)
        second = pool.submit(post, client)
        time.sleep(0.4)
        assert status(client)["loaded"]
        assert post(client).status_code == 429
        assert first.result().status_code == second.result().status_code == 200
        assert (tmp_path / "loads").read_text().splitlines() == ["load"]
        wait_for((tmp_path / "closed").exists)
        assert not status(client)["loaded"]
        assert post(client).status_code == 200
        assert len((tmp_path / "loads").read_text().splitlines()) == 2


def test_recovery(tmp_path: Path) -> None:
    (tmp_path / "ok").touch()
    with running(tmp_path, timeout_seconds=4) as client:
        assert post(client, "bad").json() == {"detail": "invalid_result"}
        assert post(client, "exit").json() == {"detail": "worker_exited"}
        assert post(client, "error").json() == {"detail": "inference_failed"}
        assert post(client, "hang").status_code == 504
        assert post(client, "oom").status_code == 200
        assert (tmp_path / "retried").exists()
        assert post(client).status_code == 200


def test_disconnect_cancels_inference(tmp_path: Path) -> None:
    (tmp_path / "ok").touch()
    with running(tmp_path) as client:
        assert post(client).status_code == 200
        with pytest.raises(httpx.ReadTimeout):
            client.post("/predict", data={"entries": TEXT, "text": "hang"}, timeout=0.5)
        assert (tmp_path / "active").exists()
        wait_for(lambda: not status(client)["loaded"])
        assert post(client).status_code == 200


RESIDENCY = "X-PhotoMap-AI-Residency"
REASON = "X-PhotoMap-AI-Fallback-Reason"
ALL_TASKS = json.dumps(json.loads(VISUAL) | json.loads(READ) | json.loads(FACES))


class CudaProbe:
    def __init__(self) -> None:
        self.loads: list[str] = []
        self.active: set[str] = set()
        self.calls: list[str] = []
        self.errors: list[str] = []
        self.started = threading.Event()
        self.resume = threading.Event()
        self.resume.set()


@pytest.fixture
def cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CudaProbe:
    from mpm_ai.errors import Failure

    probe = CudaProbe()

    class FakeWorker:
        def __init__(self, spec: ModelSpec, *args: Any):
            self.task = spec.task
            probe.active.add(self.task)
            probe.loads.append(self.task)

        def exchange(self, *args: Any) -> dict[str, Any]:
            probe.calls.append(self.task)
            probe.started.set()
            assert probe.resume.wait(5)
            if self.task == "ocr" and probe.errors:
                code = probe.errors.pop(0)
                raise Failure(500 if code == "inference_failed" else 503, code)
            return dict(device="cuda", width=12, height=8, value=[])

        def close(self, force: bool = False) -> None:
            probe.active.remove(self.task)

    monkeypatch.setattr("mpm_ai.scheduler.available", lambda device: True)
    monkeypatch.setattr("mpm_ai.scheduler.probe_cuda", lambda: (True, 15.875))
    monkeypatch.setattr("mpm_ai.scheduler.Worker", FakeWorker)
    (tmp_path / "ok").touch()
    return probe


def test_shared_cuda_residency(tmp_path: Path, cuda: CudaProbe) -> None:
    without_ocr = json.dumps(json.loads(VISUAL) | json.loads(FACES))
    with running(tmp_path, device="cuda", idle_seconds=1) as client:
        caps = client.get("/v1/capabilities").json()
        assert caps["gpuResidency"] and caps["gpuMemoryGb"] == 15.875 and not cuda.active
        client.headers[RESIDENCY] = "shared"
        for i in range(10):
            result = image(client, without_ocr if i % 2 else ALL_TASKS)
            assert result.headers[RESIDENCY] == "shared" and REASON not in result.headers
            assert ("ocr" in result.json()) == (i % 2 == 0)
        assert cuda.calls.count("ocr") == 5
        del client.headers[RESIDENCY]
        for response in (post(client), image(client, VISUAL), image(client, READ)):
            assert response.is_success and RESIDENCY not in response.headers
        client.headers[RESIDENCY] = "shared"
        assert image(client, ALL_TASKS).is_success
        assert cuda.loads == ["clip", "ocr", "facial-recognition"]
        assert client.post("/v1/release").json() == {"released": True} and not cuda.active
        del client.headers[RESIDENCY]
        assert image(client, VISUAL).is_success and cuda.active == {"clip"}
        assert image(client, READ).is_success and cuda.active == {"ocr"}
        client.headers[RESIDENCY] = "shared"
        assert image(client, ALL_TASKS).is_success
        wait_for(lambda: not cuda.active)


@pytest.mark.parametrize(
    "code,reason",
    [("out_of_memory", "oom"), ("worker_exited", "worker-exit"), ("device_unavailable", "device-unavailable")],
)
def test_shared_fallback(tmp_path: Path, cuda: CudaProbe, code: str, reason: str) -> None:
    with running(tmp_path, device="cuda") as client:
        client.headers[RESIDENCY] = "shared"
        cuda.errors = [code]
        result = image(client, ALL_TASKS)
        assert result.is_success and result.headers[RESIDENCY] == "fallback"
        assert result.headers[REASON] == reason
        assert cuda.calls == ["clip", "ocr", "ocr", "facial-recognition"]
        assert cuda.active == {"facial-recognition"}


def test_shared_errors(tmp_path: Path, cuda: CudaProbe) -> None:
    with running(tmp_path, device="cuda") as client:
        client.headers[RESIDENCY] = "shared"
        text = post(client)
        assert text.is_success and RESIDENCY not in text.headers and REASON not in text.headers
        for errors, status_code in [
            ([], 422),
            (["inference_failed"], 500),
            (["model_missing"], 503),
            (["worker_exited", "out_of_memory"], 503),
        ]:
            cuda.errors = errors.copy()
            result = image(client, ALL_TASKS if errors else "{}")
            assert result.status_code == status_code and set(result.json()) == {"detail"}
            assert RESIDENCY not in result.headers and REASON not in result.headers
            assert not cuda.errors


def test_release_waits_for_shared_inference(tmp_path: Path, cuda: CudaProbe, monkeypatch: pytest.MonkeyPatch) -> None:
    from mpm_ai.scheduler import Scheduler

    entered = threading.Event()
    release = Scheduler.release

    async def observed(self: Scheduler) -> None:
        entered.set()
        await release(self)

    monkeypatch.setattr(Scheduler, "release", observed)
    with running(tmp_path, device="cuda") as client, ThreadPoolExecutor(2) as pool:
        client.headers[RESIDENCY] = "shared"
        cuda.resume.clear()
        prediction = pool.submit(image, client, ALL_TASKS)
        try:
            assert cuda.started.wait(3)
            unloading = pool.submit(client.post, "/v1/release")
            assert entered.wait(3) and not unloading.done() and cuda.active == {"clip"}
        finally:
            cuda.resume.set()
        assert prediction.result().is_success and unloading.result().is_success
        assert not cuda.active


def test_cuda_provider_without_device(tmp_path: Path, cuda: CudaProbe, monkeypatch: pytest.MonkeyPatch) -> None:
    probes = []

    def no_device() -> tuple[bool, None]:
        probes.append(True)
        return False, None

    monkeypatch.setattr("mpm_ai.scheduler.probe_cuda", no_device)
    with running(tmp_path, device="cuda") as client:
        for _ in range(2):
            caps = client.get("/v1/capabilities").json()
            assert not caps["gpuResidency"] and "gpuMemoryGb" not in caps
            assert not any(model["ready"] for model in caps["models"])
        assert probes == [True] and not cuda.loads
