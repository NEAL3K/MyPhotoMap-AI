from pathlib import Path
from typing import Any

from .contracts import Device
from .errors import DeviceUnavailable

PROVIDERS = {"cpu": "CPUExecutionProvider", "directml": "DmlExecutionProvider", "cuda": "CUDAExecutionProvider"}


def available(device: Device) -> bool:
    try:
        import onnxruntime as ort

        return PROVIDERS[device] in ort.get_available_providers()
    except (ImportError, OSError):
        return False


def probe_cuda() -> tuple[bool, float | None]:
    """Query ORT's default visible CUDA ordinal without creating a model session."""
    import ctypes
    import sys

    try:
        driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        device = ctypes.c_int()
        size = ctypes.c_size_t()
        if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
            return False, None
    except (AttributeError, OSError):
        return False, None

    try:
        if driver.cuDeviceTotalMem_v2(ctypes.byref(size), device) or not size.value:
            return True, None
        return True, size.value / (1 << 30)
    except (AttributeError, OSError):
        return True, None


class OrtRuntime:
    def __init__(self, device: Device):
        self.device = device
        self.verified: Device | None = None

    def session(self, model: Path | bytes, *, options: Any = None) -> Any:
        if not available(self.device):
            raise DeviceUnavailable
        import onnxruntime as ort

        provider = PROVIDERS[self.device]
        options = options or ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 4
        options.enable_profiling = False
        provider_options = {}
        if self.device == "directml":
            options.enable_mem_pattern = False
        elif self.device == "cuda":
            ort.preload_dlls(directory="")
            provider_options["use_tf32"] = "0"

        # ORT can silently create a CPU-only session on driver/DLL errors.
        session = ort.InferenceSession(
            str(model) if isinstance(model, Path) else model,
            sess_options=options,
            providers=[provider],
            provider_options=[provider_options],
            enable_fallback=0,
        )
        session.disable_fallback()
        if session.get_providers()[:1] != [provider]:
            raise DeviceUnavailable
        self.verified = self.device
        return session
