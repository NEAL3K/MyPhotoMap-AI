import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from .contracts import Device
from .credentials import local_token


@dataclass(frozen=True)
class Settings:
    token: str = field(repr=False)
    home: Path
    port: int = 5321
    device: Device = "cpu"
    idle_seconds: float = 60
    timeout_seconds: float = 120
    max_requests: int = 4

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", self.token):
            raise ValueError("invalid PHOTOMAP_AI_TOKEN")
        if self.device not in ("cpu", "directml", "cuda"):
            raise ValueError("invalid PHOTOMAP_AI_DEVICE")
        if not 1 <= self.port <= 65535 or not self.home.is_absolute():
            raise ValueError("invalid port or service home")
        for value in (self.idle_seconds, self.timeout_seconds, self.max_requests):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("invalid limits")

    @classmethod
    def from_env(cls) -> "Settings":
        url = os.getenv("PHOTOMAP_AI_URL", "http://127.0.0.1:5321")
        match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/?", url)
        if not match:
            raise ValueError("expected http://127.0.0.1:<port>")
        default = Path(os.getenv("LOCALAPPDATA", Path.home())) / "MyPhotoMap-AI"
        home = Path(os.getenv("PHOTOMAP_AI_HOME", default))
        token = os.getenv("PHOTOMAP_AI_TOKEN")
        return cls(
            token=local_token(home) if token is None else token,
            home=home,
            port=int(match[1]),
            device=cast(Device, os.getenv("PHOTOMAP_AI_DEVICE", "cpu")),
            idle_seconds=float(os.getenv("PHOTOMAP_AI_IDLE_SECONDS", "60")),
            timeout_seconds=float(os.getenv("PHOTOMAP_AI_TIMEOUT_SECONDS", "120")),
        )
