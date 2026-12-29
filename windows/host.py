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

from packages import HERE, LOCK, obtain, plain, profile_name, seal, unpack

COMPONENTS = HERE.parent.parent / "components"


def wheels(device):
    return {k: v for k, v in LOCK.items() if v["group"] == device}


def configure(device, profile):
    if device != "cpu":
        sys.path[:] = [p for p in sys.path if Path(p) != HERE / "cpu"]
        sys.path.insert(0, str(profile))
    if device == "cuda":
        dirs = sorted({str(p.parent) for p in (profile / "nvidia").rglob("*.dll")})
        if not dirs:
            raise RuntimeError("Missing libraries")
        # ORT loads providers dynamically in the spawned workers. They inherit this path.
        os.environ["PATH"] = os.pathsep.join([*dirs, os.environ["PATH"]])
        # Let OrtRuntime preload its own DLLs only when creating a session.
        # Loading the CUDA provider directly skips ORT initialization.
        cuda = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
        version = ctypes.c_int()
        if cuda.cuDriverGetVersion(ctypes.byref(version)) != 0 or version.value < 13000:
            raise RuntimeError("Driver unavailable")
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
    dest = plain(COMPONENTS) / profile_name(device)
    if dest.exists():
        raise FileExistsError("Component already installed")
    with tempfile.TemporaryDirectory(dir=COMPONENTS) as tmp:
        stage = Path(tmp) / "profile"
        stage.mkdir()
        items = wheels(device)
        total = sum(item["size"] for item in items.values())
        done = 0

        def report(count):
            print(json.dumps({"downloadedBytes": done + count, "bytes": total}), flush=True)

        for item in items.values():
            wheel = obtain(item, source or Path(tmp), offline=source is not None, progress=report)
            unpack(wheel, stage)
            done += item["size"]
            report(0)
            if source is None:
                wheel.unlink()
        (stage / "sources.json").write_text(json.dumps(items, sort_keys=True), "utf-8")
        seal(stage)
        stage.rename(dest)


def supervise():
    # A blocking CRT read on fd 0 can stall Windows multiprocessing spawn.
    # Detach stdin before starting the reader. Only the monitor owns the pipe.
    pipe = os.dup(0)

    def watch():
        try:
            os.read(pipe, 1)
        except OSError:
            pass  # Treat a broken pipe like EOF when the tray disappears.
        finally:
            os.close(pipe)
        _thread.interrupt_main()

    try:
        with open(os.devnull, "rb") as sink:
            os.dup2(sink.fileno(), 0)
        threading.Thread(target=watch, daemon=True).start()
    except Exception:
        os.close(pipe)
        raise


def contain_workers():
    """Tie even a stuck inference child to this service's lifetime on Windows x64."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on this ABI has two LARGE_INTEGERs
    # followed by DWORD LimitFlags and 124 bytes of unused fields/padding.
    limits = (ctypes.c_uint32 * 36)()
    limits[4] = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.AssignProcessToJobObject(handle, ctypes.c_void_p(-1)):
        raise ctypes.WinError(ctypes.get_last_error())
    # Intentionally keep the sole non-inheritable handle open until process exit.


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
        profile = plain(plain(COMPONENTS) / profile_name(device))
        if json.loads((profile / "sources.json").read_bytes()) != wheels(device):
            raise ValueError("Component version mismatch")
    configure(device, profile)
    from mpm_ai.__main__ import main
    from mpm_ai.config import Settings
    from mpm_ai.main import create_app

    if args.action == "probe":
        create_app(Settings.from_env())
        return
    contain_workers()
    supervise()
    main()


if __name__ == "__main__":
    try:
        run()
    except OSError as error:
        sys.exit(28 if error.errno == 28 else 2)
    except Exception:
        sys.exit(3)
