from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import requests

from services.paths import get_models_dir, resolve_app_path

HF_BASE_URL = "https://huggingface.co"

# Download specs for automatic setup when models are missing.
MODEL_DOWNLOAD_SPECS: dict[str, dict[str, object]] = {
    "chibi-yomi": {
        "repo": "simulacra-inc/chibi-yomi",
        "files": ("config.json", "model.safetensors", "words.tsv"),
        "default_subdir": "chibi-yomi",
    },
    "chibi-asr": {
        "repo": "simulacra-inc/chibi-asr",
        "files": ("config.json", "model.safetensors"),
        "default_subdir": "chibi-asr",
    },
    "chibi-tts-torano": {
        "repo": "tlano/chibi-tts-torano",
        "files": ("config.json", "model.safetensors"),
        "default_subdir": "tts/chibi-tts-torano",
    },
    "chibi-tts": {
        "repo": "simulacra-inc/chibi-tts",
        "files": ("config.json", "model.safetensors"),
        "default_subdir": "tts/chibi-tts",
    },
}


@dataclass(frozen=True)
class TTSModelEntry:
    model_id: str
    name: str
    path: Path
    voices: tuple[str, ...]
    sample_rate: int = 24000
    license_name: str = ""

    @property
    def display_label(self) -> str:
        if self.name and self.name != self.model_id:
            return f"{self.model_id} ({self.name})"
        return self.model_id


def is_valid_tts_model_dir(model_dir: Path) -> bool:
    return (model_dir / "model.safetensors").is_file() and (model_dir / "config.json").is_file()


def is_valid_yomi_dir(yomi_dir: Path) -> bool:
    return (
        (yomi_dir / "model.safetensors").is_file()
        and (yomi_dir / "config.json").is_file()
        and (yomi_dir / "words.tsv").is_file()
    )


def is_valid_asr_dir(asr_dir: Path) -> bool:
    return (asr_dir / "model.safetensors").is_file() and (asr_dir / "config.json").is_file()


def load_tts_model_entry(model_dir: Path, *, model_id: str | None = None) -> TTSModelEntry | None:
    if not is_valid_tts_model_dir(model_dir):
        return None
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(cfg, dict):
        return None
    raw_voices = cfg.get("voices") or []
    voices = tuple(str(v).strip() for v in raw_voices if str(v).strip())
    if not voices:
        return None
    resolved = model_dir.resolve()
    return TTSModelEntry(
        model_id=model_id or resolved.name,
        name=str(cfg.get("name") or resolved.name),
        path=resolved,
        voices=voices,
        sample_rate=int(cfg.get("sample_rate", 24000) or 24000),
        license_name=str(cfg.get("license") or ""),
    )


def discover_tts_models(tts_models_dir: Path | None = None) -> list[TTSModelEntry]:
    """Scan models/tts/* for valid chibi-tts checkpoints (config.json + model.safetensors)."""
    root = tts_models_dir.resolve() if tts_models_dir is not None else (get_models_dir() / "tts").resolve()
    if not root.is_dir():
        return []

    entries: list[TTSModelEntry] = []
    # Also allow root itself to be a direct checkpoint folder if user points directly to one.
    direct = load_tts_model_entry(root)
    if direct is not None:
        return [direct]

    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        entry = load_tts_model_entry(child)
        if entry is not None:
            entries.append(entry)

    # Put bundled torano model first if present so it becomes the natural default.
    entries.sort(key=lambda e: (0 if "torano" in e.model_id.lower() else 1, e.model_id.lower()))
    return entries


def resolve_tts_selection(
    models: list[TTSModelEntry],
    preferred_model: str | None = None,
    preferred_voice: str | None = None,
) -> tuple[TTSModelEntry | None, str | None]:
    if not models:
        return None, None

    selected_model: TTSModelEntry | None = None
    if preferred_model:
        key = preferred_model.strip().lower()
        for entry in models:
            if entry.model_id.lower() == key or entry.name.lower() == key or str(entry.path).lower() == key:
                selected_model = entry
                break
        if selected_model is None:
            candidate_path = resolve_app_path(preferred_model)
            direct = load_tts_model_entry(candidate_path)
            if direct is not None:
                selected_model = direct

    if selected_model is None:
        selected_model = models[0]

    selected_voice: str | None = None
    if preferred_voice and preferred_voice in selected_model.voices:
        selected_voice = preferred_voice
    elif "torano" in selected_model.voices:
        selected_voice = "torano"
    elif selected_model.voices:
        selected_voice = selected_model.voices[0]

    return selected_model, selected_voice


def download_hf_file(
    repo_id: str,
    filename: str,
    dest_path: Path,
    *,
    timeout_sec: float = 60.0,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> Path:
    """Download a single file from Hugging Face Hub using streaming HTTP and atomic rename."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HF_BASE_URL}/{repo_id}/resolve/main/{filename}"
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    with requests.get(url, stream=True, timeout=timeout_sec) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        with part_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if not chunk:
                    continue
                handle.write(chunk)
                downloaded += len(chunk)
                if on_progress is not None:
                    on_progress(filename, downloaded, total)

    part_path.replace(dest_path)
    return dest_path


def ensure_hf_model(
    spec_key: str,
    target_dir: Path,
    *,
    force: bool = False,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> Path:
    spec = MODEL_DOWNLOAD_SPECS[spec_key]
    repo_id = str(spec["repo"])
    files = tuple(spec["files"])  # type: ignore[arg-type]
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    for filename in files:
        dest = target_dir / filename
        if dest.is_file() and dest.stat().st_size > 0 and not force:
            if on_log is not None:
                on_log(f"[SKIP] {spec_key}/{filename} は既に存在します")
            continue
        if on_log is not None:
            on_log(f"[DL] {repo_id}/{filename} -> {dest}")
        download_hf_file(repo_id, filename, dest, on_progress=on_progress)

    return target_dir
