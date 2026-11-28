"""Runtime options supplied to model adapters."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Device = Literal["cpu", "cuda"]


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Immutable settings used to initialize and cache a model."""

    device: Device = "cpu"
    cache_dir: Path | None = None
    allow_downloads: bool = False

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Model device must be cpu or cuda")

    @classmethod
    def from_env(cls) -> "ModelConfig":
        """Read explicit Tvarita settings from the process environment."""
        device = os.getenv("TVARITA_DEVICE", "cpu").strip().lower()
        if device not in ("cpu", "cuda"):
            raise ValueError("TVARITA_DEVICE must be cpu or cuda")

        downloads = os.getenv("TVARITA_ALLOW_DOWNLOADS", "false").strip().lower()
        if downloads not in ("true", "false"):
            raise ValueError("TVARITA_ALLOW_DOWNLOADS must be true or false")

        cache_dir = os.getenv("TVARITA_MODEL_CACHE_DIR")
        return cls(
            device=device,
            cache_dir=Path(cache_dir).expanduser().resolve() if cache_dir else None,
            allow_downloads=downloads == "true",
        )
