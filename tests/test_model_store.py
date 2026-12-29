"""Small synthetic artifacts. No public downloads, service ports or real home directory."""

import errno
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from mpm_ai.config import Settings
from mpm_ai.contracts import ModelSpec, open_store
from mpm_ai.main import create_app
from mpm_ai.model_store import Store, StoreError, create_store, manifest, network
from mpm_ai.model_store.__main__ import main
from mpm_ai.model_store.manifest import parse
from mpm_ai.model_store.store import Installation

SPEC = ModelSpec("ocr", "fixture", "r1", "test", None, "none")
IDENTITY = {"task": "ocr", "modelName": "fixture", "revision": "r1"}
FILE: dict[str, Any] = {
    "path": "det/model.onnx",
    "size": 3,
    "sha256": hashlib.sha256(b"abc").hexdigest(),
    "url": "https://example.org/models/r1/file",
}
DATA = {
    **IDENTITY,
    "source": "https://example.org/card",
    "license": "Test only",
    "requiresAcceptance": True,
    "files": [FILE],
    "redirectHosts": ["cdn.example.org"],
}


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    (catalog / "item.json").write_text(json.dumps(DATA), "utf-8")
    monkeypatch.setattr(manifest, "CATALOG", catalog)
    monkeypatch.setenv("PHOTOMAP_AI_HOME", str(tmp_path))
    monkeypatch.setattr(network, "HTTPSConnection", Mock(side_effect=AssertionError("unexpected network")))
    return create_store(tmp_path / "models")


@pytest.fixture
def item(cache: Store) -> Installation:
    return cache.find("ocr", "fixture")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    folder = tmp_path / "src"
    (folder / "det").mkdir(parents=True)
    (folder / FILE["path"]).write_bytes(b"abc")
    (folder / "unlisted").write_bytes(b"other")
    return folder


def _ocr_catalog_entry(name: str) -> dict[str, Any]:
    variant = name.split("_")[1]
    paddle = f"https://huggingface.co/PaddlePaddle/{name}"
    pin = "/resolve/" + "a" * 40 + "/"
    files = [
        {
            **FILE,
            "path": f"{variant}_{stage}.{ext}",
            "url": f"{paddle}_{stage}_onnx{pin}inference.{ext}",
        }
        for stage in ("det", "rec")
        for ext in ("onnx", "yml")
    ]
    files.append({**FILE, "path": "line_cls.onnx", "url": f"https://huggingface.co/SWHL/RapidOCR{pin}v1/cls.onnx"})
    return {**DATA, "modelName": name, "source": f"{paddle}_rec_onnx", "files": files}


@pytest.mark.parametrize("name", ["PP-OCRv5_server", "PP-OCRv6_medium", "PP-OCRv6_small"])
def test_ocr_display_sources(name: str, cache: Store, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    entry = _ocr_catalog_entry(name)
    (manifest.CATALOG / "item.json").write_text(json.dumps(entry), "utf-8")
    store = create_store(tmp_path / "models")
    item = store.find("ocr", name)
    status = item.status()
    assert status["sources"] == [
        {"role": "detection", "source": f"https://huggingface.co/PaddlePaddle/{name}_det_onnx"},
        {"role": "recognition", "source": entry["source"]},
        {"role": "orientation", "source": "https://huggingface.co/SWHL/RapidOCR"},
    ]
    for field in ("source", "license", "requiresAcceptance", "revision"):
        assert status[field] == entry[field]
    with pytest.raises(StoreError, match="license_required"):
        item.install()
    assert main(["list"]) == 0
    assert json.loads(capsys.readouterr().out) == {"models": [status]}
    settings = Settings("a" * 43, tmp_path)
    app = create_app(settings, adapters=[], store=store)
    with TestClient(app, base_url="http://127.0.0.1:5321", client=("127.0.0.1", 40123)) as client:
        result = client.get("/v1/models", headers={"Authorization": "Bearer " + settings.token})
        assert result.json() == {"models": [status]}


def test_ocr_sources_fallback_and_cache_identity(tmp_path: Path) -> None:
    entry = _ocr_catalog_entry("PP-OCRv6_small")
    original = parse(json.dumps(entry))
    files = entry["files"]
    for replacement in (
        files[:-1],  # one publisher
        [*files[:-1], {**files[-1], "url": None}],
        [*files[:-1], {**files[-1], "url": files[-1]["url"].replace("huggingface.co", "huggingface.co.example.org")}],
        [*files[:-1], {**files[-1], "url": files[-1]["url"].replace("RapidOCR", "other")}],
        [*files, {**FILE, "path": "extra.yml"}],
    ):
        m = parse(json.dumps({**entry, "files": replacement}))
        if len(replacement) == len(files):
            assert m.key == original.key
        status = Installation(tmp_path, m).status()
        assert "sources" not in status
        assert status["source"] == entry["source"]
    assert "sources" not in Installation(tmp_path, parse(json.dumps(DATA))).status()


@pytest.mark.parametrize(
    "path",
    [
        "",
        "..",
        "../escape",
        r"..\escape",
        "/abs",
        "C:/bad",
        "a/nul",
        "com1.txt",
        "file:stream",
        "file.",
        "a//b",
        "a/./b",
    ],
)
def test_manifest_rejects_paths(path: str) -> None:
    with pytest.raises(StoreError, match="invalid_manifest"):
        parse(json.dumps({**DATA, "files": [{**FILE, "path": path}]}))


@pytest.mark.parametrize(
    "field",
    [
        {"size": True},
        {"size": 0},
        {"size": -1},
        {"sha256": "abc"},
        {"url": "http://example.org/file"},
        {"url": "https://127.0.0.1/x"},
        {"url": "https://example.org:8080/x"},
        {"url": "https://key@example.org"},
        {"url": "https://example.org/file?private=value"},
        {"url": "file:///local"},
    ],
)
def test_invalid_file(field: dict[str, Any]) -> None:
    with pytest.raises(StoreError, match="invalid_manifest"):
        parse(json.dumps({**DATA, "files": [{**FILE, **field}]}))


def test_collisions_and_bad_terms() -> None:
    for path in ("det", "det/MODEL.onnx", "det/model.onnx/config"):
        with pytest.raises(StoreError, match="invalid_manifest"):
            parse(json.dumps({**DATA, "files": [FILE, {**FILE, "path": path}]}))
    with pytest.raises(StoreError):
        parse(json.dumps({**DATA, "requiresAcceptance": "false"}))
    with pytest.raises(StoreError):
        parse('{"task":"ocr","task":"clip"}')


def test_import_restart_verify_and_clean(cache: Store, item: Installation, source: Path, tmp_path: Path) -> None:
    assert not cache.ready(SPEC)
    assert not (tmp_path / "models").exists()
    with pytest.raises(StoreError, match="license_required"):
        item.install(source=source)
    item.install(source=source, accepted=True)
    reopened = open_store(tmp_path / "models")
    assert reopened.ready(SPEC)
    folder = reopened.resolve(SPEC)
    assert (folder / FILE["path"]).read_bytes() == b"abc"
    assert not (folder / "unlisted").exists()
    assert not cache.ready(replace(SPEC, revision="r2"))
    with pytest.raises(FileNotFoundError):
        cache.resolve(replace(SPEC, model_name="../unknown"))
    item.clean()
    assert item.ready()
    path = folder / FILE["path"]
    before = path.stat()
    path.write_bytes(b"bad")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(FileNotFoundError):
        reopened.resolve(SPEC)  # same size and timestamp must not fool the full check
    assert not reopened.ready(SPEC)
    item.install(source=source, accepted=True)
    assert cache.resolve(SPEC) == folder
    (folder / "extra").write_bytes(b"unknown")
    assert not item.ready()
    with pytest.raises(FileNotFoundError):
        item.resolve()
    (folder / "extra").unlink()
    item.clean(remove_installed=True)
    assert not item.ready()
    assert (source / FILE["path"]).read_bytes() == b"abc"


def test_failed_upgrade_preserves_old_version(item: Installation, source: Path, tmp_path: Path) -> None:
    item.install(source=source, accepted=True)
    original = (item.resolve() / FILE["path"]).stat().st_ino
    item.install(source=source, accepted=True)
    assert (item.resolve() / FILE["path"]).stat().st_ino == original
    other = Installation(tmp_path / "models", parse(json.dumps({**DATA, "revision": "r2"})))
    (source / FILE["path"]).write_bytes(b"BAD")
    with pytest.raises(StoreError, match="checksum_mismatch"):
        item.install(source=source, accepted=True)
    assert (item.resolve() / FILE["path"]).stat().st_ino == original
    with pytest.raises(StoreError, match="checksum_mismatch"):
        other.install(source=source, accepted=True)
    assert other.status()["error"] == "checksum_mismatch"
    assert not other.ready()
    assert (item.resolve() / FILE["path"]).read_bytes() == b"abc"
    other.clean()
    assert other.status()["status"] == "missing"
    assert item.ready()


def test_disk_full_and_missing_import(item: Installation, source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr("shutil.disk_usage", lambda _: Mock(free=2))
        with pytest.raises(StoreError, match="disk_full"):
            item.install(accepted=True)
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", Mock(side_effect=OSError(errno.ENOSPC, "disk")))
        with pytest.raises(StoreError, match="disk_full"):
            item.install(accepted=True, source=source)
    assert not item.ready()
    assert item.status()["error"] == "disk_full"
    with pytest.raises(StoreError, match="source_missing"):
        item.install(accepted=True, source=source / "absent")


def test_protect_hardlink(item: Installation, source: Path) -> None:
    path = item.stage / "files" / FILE["path"]
    path.parent.mkdir(parents=True)
    path.hardlink_to(source / FILE["path"])
    with pytest.raises(StoreError, match="unsafe_path"):
        item.install(source=source, accepted=True)
    with pytest.raises(StoreError, match="unsafe_path"):
        item.clean()
    assert (source / FILE["path"]).read_bytes() == b"abc"


def test_protect_directory_link(item: Installation, source: Path) -> None:
    link = item.stage / "files" / "det"
    link.parent.mkdir(parents=True)
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(source / "det"), str(link))
    else:
        link.symlink_to(source / "det", target_is_directory=True)
    with pytest.raises(StoreError, match="unsafe_path"):
        item.install(source=source, accepted=True)
    with pytest.raises(StoreError, match="unsafe_path"):
        item.clean()
    assert (source / FILE["path"]).read_bytes() == b"abc"


def test_cli_offline_only(cache: Store, source: Path, capsys: pytest.CaptureFixture[str]) -> None:
    entry = {**DATA, "files": [{k: v for k, v in FILE.items() if k != "url"}]}
    (manifest.CATALOG / "item.json").write_text(json.dumps(entry), "utf-8")
    args = ["ocr", "fixture"]
    assert main(["list"]) == 0
    assert not json.loads(capsys.readouterr().out)["models"][0]["downloadable"]
    assert main(["download", *args, "--accept-license"]) == 1
    assert json.loads(capsys.readouterr().out) == {"detail": "offline_only"}
    assert main(["import", *args, str(source), "--accept-license"]) == 0
    progress, final = map(json.loads, capsys.readouterr().out.splitlines())
    assert progress == {"downloadedBytes": 3, "bytes": 3}
    assert final["ready"]
    assert main(["verify", *args]) == 0
    assert main(["clean", *args, "--remove"]) == 0
    assert main(["verify", *args]) == 1
    assert str(source) not in capsys.readouterr().out


class Response(BytesIO):
    def __init__(self, data: bytes, status: int = 200, **headers: str):
        super().__init__(data)
        self.status = status
        self.headers = headers

    def getheader(self, name: str, default: str | None = None) -> str | None:
        return self.headers.get(name, default)


def respond(monkeypatch: pytest.MonkeyPatch, *responses: Response) -> Mock:
    connection = Mock()
    connection.return_value.getresponse.side_effect = responses
    monkeypatch.setattr(network, "HTTPSConnection", connection)
    return connection


@pytest.mark.parametrize("respect_range", [True, False])
def test_interruption_resume(item: Installation, monkeypatch: pytest.MonkeyPatch, respect_range: bool) -> None:
    reply = Response(b"bc", 206, **{"Content-Range": "bytes 1-2/3"}) if respect_range else Response(b"abc")
    connection = respond(monkeypatch, Response(b"a"), reply)
    with pytest.raises(StoreError, match="size_mismatch"):
        item.install(accepted=True)
    assert item.status()["downloadedBytes"] == 1
    assert not item.ready()
    item.install(accepted=True)
    assert connection.return_value.request.call_args.kwargs["headers"]["Range"] == "bytes=1-"
    assert (item.resolve() / FILE["path"]).read_bytes() == b"abc"


@pytest.mark.parametrize(
    "location",
    [
        "http://example.org/x",
        "https://cdn.example.org.evil.org/x",
        "//127.0.0.1/x",
        "file:///file",
        "https://user@cdn.example.org/x",
        "https://example.org:8080/data",
        "https://[::1]/",
    ],
)
def test_redirect_boundary(item: Installation, monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    connection = respond(monkeypatch, Response(b"", 302, Location=location))
    with pytest.raises(StoreError, match="unsafe_redirect"):
        item.install(accepted=True)
    connection.assert_called_once()
    assert not item.ready()


def test_bad_range_corrupt_and_oversized(item: Installation, monkeypatch: pytest.MonkeyPatch) -> None:
    connection = respond(
        monkeypatch,
        Response(b"a"),
        Response(b"bc", 206, **{"Content-Range": "bytes 0-1/3"}),
        Response(b"BAD"),
        Response(b"abcd"),
        Response(b"", 302, Location="https://cdn.example.org/file?q=1"),
        Response(b"abc"),
    )
    for code in ("size_mismatch", "invalid_range", "checksum_mismatch", "size_mismatch"):
        with pytest.raises(StoreError, match=code):
            item.install(accepted=True)
        assert not item.ready()
    item.install(accepted=True)
    assert item.ready()
    assert connection.call_count == 6
    assert connection.call_args.args == ("cdn.example.org",)


def test_process_lock_and_cancel(item: Installation, source: Path) -> None:
    def progress(done: int, total: int) -> None:
        assert done == total == 3
        assert item.status()["status"] == "downloading"
        with pytest.raises(StoreError, match="busy"):
            item.clean()
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from pathlib import Path;from mpm_ai.model_store.filesystem import locked;"
                "import sys; sys.exit(0 if locked(Path(sys.argv[1])) else 1)",
                str(item.lock),
            ],
            timeout=10,
        )
        assert result.returncode == 0
        item.cancel()

    with pytest.raises(StoreError, match="cancelled"):
        item.install(source=source, accepted=True, progress=progress)
    assert item.status()["status"] == "paused"
    item.install(accepted=True)  # all bytes staged, only verification is needed
    assert item.ready()


def test_authenticated_management(
    cache: Store, item: Installation, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = Event()
    reading = Event()

    class Slow(Response):
        def read(self, size: int | None = -1) -> bytes:
            reading.set()
            assert release.wait(5)
            return super().read(size)

    respond(monkeypatch, Slow(b"abc"))
    settings = Settings("a" * 43, tmp_path)
    app = create_app(settings, adapters=[], store=cache)
    endpoint = "/v1/models"
    download = endpoint + "/download"
    with TestClient(app, base_url="http://127.0.0.1:5321", client=("127.0.0.1", 40123)) as client:
        assert client.get(endpoint).status_code == 401
        assert client.post(download, json=IDENTITY).status_code == 401
        client.headers["Authorization"] = "Bearer " + settings.token
        assert client.get(endpoint).json() == {"models": [item.status()]}
        assert client.post(download, json=IDENTITY).status_code == 409
        assert client.post(download, json={**IDENTITY, "revision": "r0"}).status_code == 422
        rejected = client.post(download, json={**IDENTITY, "url": "https://example.org"})
        assert rejected.status_code == 422 and rejected.json() == {"detail": "invalid_input"}
        assert client.post(download, json={"modelName": "X" * 16384}).status_code == 413
        assert client.post(download, content=b"{}").status_code == 415
        assert client.post(download, json={**IDENTITY, "accepted": "true"}).status_code == 422
        payload = {**IDENTITY, "accepted": True}
        try:
            response = client.post(download, json=payload)
            assert response.status_code == 202
            assert response.json()["status"] == "downloading"
            assert reading.wait(2)
            assert client.post(download, json=payload).status_code == 429
            assert client.post(endpoint + "/cancel", json=IDENTITY).status_code == 202
        finally:
            release.set()
        for _ in range(100):
            if item.status()["status"] != "downloading":
                break
            time.sleep(0.01)
        assert item.status()["status"] == "paused"
        assert client.post(download, json=payload).status_code == 202
        for _ in range(100):
            if item.ready():
                break
            time.sleep(0.01)
        assert client.get(endpoint).json()["models"][0]["ready"]


def test_cancel_restart_with_local_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a real socket and HTTP parser. Only the test transport maps HTTPS to loopback."""
    requests: list[tuple[str, str | None]] = []
    sidecar = {
        **FILE,
        "path": "config",
        "size": 2,
        "sha256": hashlib.sha256(b"xy").hexdigest(),
        "url": "https://example.org/config",
    }
    pinned = parse(json.dumps({**DATA, "files": [FILE, sidecar]}))
    item = Installation(tmp_path, pinned)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            span = self.headers.get("Range")
            requests.append((self.path, span))
            payload = b"xy" if self.path == "/config" else b"abc"
            if span:
                self.send_response(206)
                self.send_header("Content-Range", "bytes 2-2/3")
                payload = payload[2:]
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def progress(done: int, total: int) -> None:
        assert total == 5 and not item.ready()
        if done == 4:
            assert item.status()["downloadedBytes"] == 4
            item.cancel()

    with HTTPServer(("127.0.0.1", 0), Handler) as server:

        def connect(host: str, timeout: int) -> HTTPConnection:
            assert host == "example.org"
            return HTTPConnection("127.0.0.1", server.server_port, timeout=timeout)

        monkeypatch.setattr(network, "HTTPSConnection", connect)
        monkeypatch.setattr("mpm_ai.model_store.store.CHUNK", 2)
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            with pytest.raises(StoreError, match="cancelled"):
                item.install(accepted=True, progress=progress)
            restart = Installation(tmp_path, pinned)
            assert restart.status()["status"] == "paused"
            assert restart.status()["downloadedBytes"] == 4
            restart.install(accepted=True)
            assert requests == [("/config", None), ("/models/r1/file", None), ("/models/r1/file", "bytes=2-")]
            assert (restart.resolve() / "config").read_bytes() == b"xy"
            assert (restart.resolve() / FILE["path"]).read_bytes() == b"abc"
        finally:
            server.shutdown()
            thread.join(2)


def test_redirect_limit_and_wrong_length(item: Installation, monkeypatch: pytest.MonkeyPatch) -> None:
    connection = respond(monkeypatch, *(Response(b"", 302, Location="/loop") for _ in range(6)))
    with pytest.raises(StoreError, match="unsafe_redirect"):
        item.install(accepted=True)
    assert connection.call_count == 6
    respond(monkeypatch, Response(b"abc", 200, **{"Content-Length": "100"}))
    with pytest.raises(StoreError, match="size_mismatch"):
        item.install(accepted=True)
    assert item.status()["downloadedBytes"] == 0


def test_cleanup_leaves_unowned_paths(item: Installation, source: Path) -> None:
    item.install(source=source, accepted=True)
    stray = item.stage / "files" / "private"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"not model data")
    with pytest.raises(OSError):
        item.clean()
    assert stray.read_bytes() == b"not model data"
    assert item.ready()
