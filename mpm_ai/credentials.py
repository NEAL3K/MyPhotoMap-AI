"""The file contains only a user-scoped DPAPI blob. No optional entropy."""

import ctypes
import os
import secrets
import tempfile
from pathlib import Path


class Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]


def _dpapi(data: bytes, *, protect: bool) -> bytes:
    # CRYPTPROTECT_UI_FORBIDDEN, never CRYPTPROTECT_LOCAL_MACHINE.
    raw = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.addressof(raw))
    dest = Blob()
    crypto = ctypes.WinDLL("crypt32", use_last_error=True)
    operation = crypto.CryptProtectData if protect else crypto.CryptUnprotectData
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(dest)):
        raise ValueError("DPAPI credential unavailable")
    try:
        return ctypes.string_at(dest.data, dest.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dest.data))


def local_token(home: Path) -> str:
    if os.name != "nt" or not home.is_absolute():
        raise ValueError("PHOTOMAP_AI_TOKEN required")
    path = home / "token.dpapi"
    if not path.exists():
        home.mkdir(parents=True, exist_ok=True)
        blob = _dpapi(secrets.token_urlsafe(32).encode("ascii"), protect=True)
        with tempfile.NamedTemporaryFile(dir=home, delete=False) as tmp:
            tmp.write(blob)
        try:
            # Windows rename fails if another launcher has already won.
            Path(tmp.name).rename(path)
        except FileExistsError:
            pass
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return _dpapi(path.read_bytes(), protect=False).decode("ascii")
