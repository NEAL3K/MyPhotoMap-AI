"""Offline acceptance test for the actual x64 kit. All paths are temporary."""

import argparse
import json
import os
import socket
import subprocess
import tempfile
import zipfile
from pathlib import Path


def check_materials(runtime):
    materials = json.loads((runtime / "third-party.json").read_bytes())
    if materials.keys() != json.loads((runtime / "sources.json").read_bytes()).keys():
        raise ValueError("Incomplete third-party inventory")
    indexed = set()
    for item in materials.values():
        root = runtime / item["directory"]
        if not item["notices"] or not all((root / p).stat().st_size for p in item["notices"]):
            raise ValueError("Missing notices")
        indexed.update(root / p for p in item["native"])
    actual = {p for p in runtime.rglob("*") if p.suffix.lower() in {".exe", ".dll", ".pyd"}}
    if actual != indexed or any(p.match("opencv_videoio_ffmpeg*.dll") for p in actual):
        raise ValueError("Unexpected native libraries")


def smoke(archive):
    with tempfile.TemporaryDirectory(prefix="mpm-win-") as tmp:
        base = Path(tmp)
        home = base / "test home"
        local = base / "local"
        root = local / "Programs/MyPhotoMap-AI"
        home.mkdir()
        local.mkdir()
        sentinel = home / "settings"
        sentinel.write_bytes(b"preserve")
        kit = base / "MyPhotoMap-AI"
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.lower().endswith((".onnx", ".pb", ".safetensors", ".onnx_data", ".pt", ".xml", ".bin")):
                    raise ValueError(name)
            z.extractall(base)
        check_materials(kit / "files/runtime")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if not k.startswith("PHOTOMAP_AI_")}
        env.update(
            LOCALAPPDATA=str(local),
            APPDATA=str(base / "roaming"),
            TEMP=tmp,
            TMP=tmp,
            PHOTOMAP_AI_HOME=str(home),
            PHOTOMAP_AI_URL=f"http://127.0.0.1:{port}",
            PATH=env["SYSTEMROOT"] + "\\System32",
        )

        def check(exe, *args, code=0):
            result = subprocess.run([exe, *args], cwd=base, env=env, timeout=120)
            print(exe.name, *args, "=>", result.returncode, flush=True)
            if result.returncode != code:
                raise RuntimeError("Unexpected result")

        setup = kit / "Setup.exe"
        tray = root / "current/MyPhotoMap AI.exe"
        programs = base / "roaming/Microsoft/Windows/Start Menu/Programs"
        shortcut = programs / "MyPhotoMap AI.lnk"
        startup = programs / "Startup/MyPhotoMap AI.lnk"
        check(setup, "install")
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", port))
            occupied.listen()
            check(tray, "--smoke", code=5)
        check(tray, "--smoke")
        token = (home / "token.dpapi").read_bytes()
        if len(token) <= 43:
            raise RuntimeError("Expected a DPAPI blob")
        check(tray, "--compact", "--smoke")
        check(setup, "install")
        startup.parent.mkdir()
        startup.write_bytes(shortcut.read_bytes())
        check(setup, "rollback")
        if startup.exists() or not shortcut.exists():
            raise RuntimeError("Unexpected shortcuts after rollback")
        startup.write_bytes(shortcut.read_bytes())
        (kit / "files/revision.txt").write_text("damaged", "ascii")
        check(setup, "install", code=4)
        check(tray, "--smoke")
        extra = root / "current/unknown.txt"
        extra.write_bytes(b"preserve")
        check(setup, "uninstall", code=4)
        if extra.read_bytes() != b"preserve":
            raise RuntimeError("Unexpected deletion")
        extra.unlink()
        check(setup, "uninstall")
        if shortcut.exists() or startup.exists():
            raise RuntimeError("Unexpected shortcuts after uninstall")
        if root.exists() or token != (home / "token.dpapi").read_bytes() or sentinel.read_bytes() != b"preserve":
            raise RuntimeError("Unexpected uninstall result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    smoke(parser.parse_args().archive)
