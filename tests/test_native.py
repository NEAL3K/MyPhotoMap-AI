"""Launch the installed module with a private home and an ephemeral loopback port."""

import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from mpm_ai.config import Settings
from mpm_ai.credentials import local_token


def test_native_restart_and_lock(tmp_path: Path) -> None:
    env = {key: value for key, value in os.environ.items() if not key.startswith("PHOTOMAP_AI_")}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    env.update(PHOTOMAP_AI_HOME=str(tmp_path), PHOTOMAP_AI_URL=url)
    if os.name != "nt":
        env["PHOTOMAP_AI_TOKEN"] = secrets.token_urlsafe(32)
    command = [sys.executable, "-m", "mpm_ai"]
    previous: str | None = None
    with httpx.Client(base_url=url, trust_env=False, timeout=2) as client:
        for _ in range(2):
            proc = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                for _ in range(150):
                    assert proc.poll() is None
                    try:
                        assert client.get("/ping").text == "pong"
                        break
                    except httpx.TransportError:
                        time.sleep(0.1)
                else:
                    pytest.fail("native launch timed out")

                if os.name == "nt":
                    assert (tmp_path / "token.dpapi").exists()
                    token = local_token(tmp_path)
                    assert token.encode() not in (tmp_path / "token.dpapi").read_bytes()
                else:
                    token = env["PHOTOMAP_AI_TOKEN"]
                assert previous in (None, token)
                previous = token
                assert client.get("/v1/capabilities").status_code == 401
                auth = {"Authorization": "Bearer " + token}
                capabilities = client.get("/v1/capabilities", headers=auth).json()
                assert capabilities["protocolVersion"] == 1
                assert not any(model["loaded"] for model in capabilities["models"])
                assert (
                    client.post("/predict", data={"entries": "{}", "text": "private"}, headers=auth).status_code == 422
                )
                other = subprocess.run(command, env=env, capture_output=True, timeout=15)
                assert other.returncode != 0 and b"service lock" in other.stderr
                assert client.get("/ping").text == "pong"
            finally:
                proc.terminate()
                logs, _ = proc.communicate(timeout=10)
                assert b"private" not in logs
                if previous:
                    assert previous.encode() not in logs


def test_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PHOTOMAP_AI_TOKEN", secrets.token_urlsafe(32))
    monkeypatch.setenv("PHOTOMAP_AI_HOME", str(tmp_path))
    monkeypatch.setenv("PHOTOMAP_AI_URL", "http://127.0.0.1:7654")
    config = Settings.from_env()
    assert config.port == 7654 and config.token not in repr(config)
    assert not (tmp_path / "token.dpapi").exists()
    for url in ["http://localhost:1", "http://0.0.0.0:8888", "http://127.0.0.1:1/path"]:
        monkeypatch.setenv("PHOTOMAP_AI_URL", url)
        with pytest.raises(ValueError):
            Settings.from_env()


@pytest.mark.skipif(os.name != "nt", reason="Windows current-user DPAPI")
def test_corrupt_secret_is_never_replaced(tmp_path: Path) -> None:
    path = tmp_path / "token.dpapi"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        local_token(tmp_path)
    assert path.read_bytes() == b"invalid"
