from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_app_root() -> Path:
    """Return the application root directory (next to the exe when frozen, repo root otherwise)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_config_dir() -> Path:
    return get_app_root() / "config"


def get_assets_dir() -> Path:
    return get_app_root() / "assets"


def get_models_dir() -> Path:
    return get_app_root() / "models"


def resolve_app_path(raw_path: str | Path, *, base_dir: Path | None = None) -> Path:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    root = base_dir if base_dir is not None else get_app_root()
    return (root / candidate).resolve()
