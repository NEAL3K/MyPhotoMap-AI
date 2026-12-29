"""Small private bootstrap. The core remains responsible for credentials and inference."""

import _thread
import argparse
import ctypes
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

from packages import HERE, LOCK, obtain, plain, seal, unpack

COMPONENTS = HERE.parent.parent / "components"


def wheels(device):
    return {k: v for k, v in LOCK.items() if v["group"] == device}


def configure(device, profile):
    if device != "cpu":
        sys.path.insert(0, str(profile))
    if device == "cuda":
        dirs = sorted({str(p.parent) for p in (profile / "nvidia").rglob("*.dll")})
        if not dirs:
            raise RuntimeError("Missing libraries")
        # ORT loads providers dynamically in the spawned workers. They inherit this path.
        os.environ["PATH"] = os.pathsep.join([*dirs, os.environ["PATH"]])
        for folder in dirs:
            os.add_dll_directory(folder)
        cuda = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
        if cuda.cuInit(0) != 0:
            raise RuntimeError("Driver unavailable")
        ctypes.WinDLL(str(profile / "onnxruntime/capi/onnxruntime_providers_cuda.dll"))
    elif device == "directml":
        d3d = ctypes.WinDLL("d3d12.dll", winmode=0x800)
        # Feature level 11_0, ID3D12Device. A null output only checks support.
        import uuid

        iid = uuid.UUID("189819f1-1db6-4b57-be54-1821339b85f7").bytes_le
        if d3d.D3D12CreateDevice(None, 0xB000, iid, None) < 0:
            raise RuntimeError("DirectX 12 unavailable")
    import onnxruntime as ort

    from mpm_ai.runtime import available

    if not Path(ort.__file__).is_relative_to(profile) or not available(device):
        raise RuntimeError("Provider mismatch")


def component(device, accepted, source=None):
    if not accepted or device not in ("cuda", "directml"):
        raise ValueError("Explicit license confirmation required")
    COMPONENTS.mkdir(exist_ok=True)
    dest = plain(COMPONENTS) / device
    if dest.exists():
        raise FileExistsError("Component already installed")
    with tempfile.TemporaryDirectory(dir=COMPONENTS) as tmp:
        stage = Path(tmp) / "profile"
        stage.mkdir()
        items = wheels(device)
        for item in items.values():
            wheel = obtain(item, source or Path(tmp), offline=source is not None)
            unpack(wheel, stage)
            if source is None:
                wheel.unlink()
        (stage / "sources.json").write_text(json.dumps(items, sort_keys=True), "utf-8")
        seal(stage)
        stage.rename(dest)


def supervise():
    # A closed pipe also stops the service if the UI goes away unexpectedly.
    sys.stdin.buffer.read(1)
    _thread.interrupt_main()


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["component", "serve", "probe"])
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    device = os.environ.get("PHOTOMAP_AI_DEVICE", "cpu")
    if args.action == "component":
        component(device, args.accept_license, args.source)
        return
    if device not in {"cpu", "directml", "cuda"}:
        raise ValueError("Invalid device")
    profile = HERE / "cpu"
    if device != "cpu":
        profile = plain(plain(COMPONENTS) / device)
        if json.loads((profile / "sources.json").read_bytes()) != wheels(device):
            raise ValueError("Component version mismatch")
    configure(device, profile)
    from mpm_ai.__main__ import main
    from mpm_ai.config import Settings
    from mpm_ai.main import create_app

    if args.action == "probe":
        create_app(Settings.from_env())
        return
    threading.Thread(target=supervise, daemon=True).start()
    main()


if __name__ == "__main__":
    try:
        run()
    except OSError as error:
        sys.exit(28 if error.errno == 28 else 2)
    except Exception:
        sys.exit(3)
