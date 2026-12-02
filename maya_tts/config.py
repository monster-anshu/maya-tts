"""Settings, read once from the environment."""

import os
import platform
import sys
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _auto_backend() -> str:
    # Apple Silicon runs the model in-process with MLX; anything else (NVIDIA GPU boxes) talks to maya3.server.
    return "mlx" if sys.platform == "darwin" and platform.machine() == "arm64" else "maya3"


@dataclass
class Settings:
    backend: str = _env("MAYA_BACKEND", "auto")  # auto | mlx | maya3
    # mlx: Hugging Face repo or local path of the MLX weights.
    mlx_model: str = _env("MAYA_MLX_MODEL", "aruntemme/maya2-native-mlx-8bit")
    # maya3: the official engine's WebSocket endpoint (python -m maya3.server ...).
    maya3_url: str = _env("MAYA3_URL", "ws://127.0.0.1:8080/v1/tts/stream")
    host: str = _env("HOST", "127.0.0.1")
    port: int = int(_env("PORT", "8000"))
    # Server processes. maya3 backend only: the adapter keeps no state. mlx is always 1 (the model is in-process).
    workers: int = int(_env("MAYA_WORKERS", "1"))
    # Required "Authorization: Bearer <key>" on every endpoint when set.
    api_key: str = _env("MAYA_API_KEY", "")
    # Requests per WebSocket generated ahead of the one being sent, so the next sentence is ready
    # when the current one ends. maya3.server allows 8 contexts per socket by default.
    max_inflight: int = int(_env("MAYA_MAX_INFLIGHT", "4"))
    # Audio held back before a request's first chunk; absorbs stalls on barely-real-time hardware.
    prebuffer_ms: int = int(_env("MAYA_PREBUFFER_MS", "0"))
    max_chars: int = int(_env("MAYA_MAX_CHARS", "4000"))  # maya3.server's own limit
    warmup: bool = _env("MAYA_WARMUP", "1") == "1"

    def __post_init__(self):
        if self.backend == "auto":
            self.backend = _auto_backend()
        if self.backend not in ("mlx", "maya3"):
            raise ValueError(f"MAYA_BACKEND must be auto, mlx or maya3, not {self.backend!r}")


settings = Settings()
