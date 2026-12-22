from __future__ import annotations

import io
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np
import soundfile as sf

from services.model_manager import (
    TTSModelEntry,
    discover_tts_models,
    is_valid_yomi_dir,
    resolve_tts_selection,
)
from services.paths import resolve_app_path


class ChibiTTSEngine:
    """In-process chibi-tts + chibi-yomi synthesis engine with dynamic model/voice switching."""

    display_name = "chibi-tts"

    def __init__(
        self,
        config: dict[str, Any],
        *,
        model_loader: Callable[[Path, str], Any] | None = None,
        yomi_loader: Callable[[Path, Path, str], Any] | None = None,
        speaker_fn: Callable[..., tuple[Any, Any]] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._synth_lock = threading.Lock()
        self._config = dict(config)
        self._model_loader = model_loader
        self._yomi_loader = yomi_loader
        self._speaker_fn = speaker_fn

        self._yomi: Any = None
        self._loaded_yomi_dir: Path | None = None

        self._model: Any = None
        self._loaded_model_entry: TTSModelEntry | None = None
        self._discovered_models: list[TTSModelEntry] = []

        self._loading = False
        self._last_error: str | None = None
        self._load_time_sec: float = 0.0

        self.refresh_models()

    def _tts_cfg(self) -> dict[str, Any]:
        tts_cfg = self._config.get("tts", {})
        return tts_cfg if isinstance(tts_cfg, dict) else {}

    def _tts_models_dir(self) -> Path:
        raw = str(self._tts_cfg().get("models_dir") or "models/tts")
        return resolve_app_path(raw)

    def _yomi_dir(self) -> Path:
        raw = str(self._tts_cfg().get("yomi_dir") or "models/chibi-yomi")
        return resolve_app_path(raw)

    def _device(self) -> str:
        return str(self._tts_cfg().get("device") or "cpu").strip() or "cpu"

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._model is not None and self._yomi is not None and self._loaded_model_entry is not None

    @property
    def is_loading(self) -> bool:
        with self._lock:
            return self._loading

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def load_time_sec(self) -> float:
        with self._lock:
            return self._load_time_sec

    @property
    def active_model(self) -> TTSModelEntry | None:
        with self._lock:
            return self._loaded_model_entry

    @property
    def active_model_id(self) -> str:
        entry, _voice = self.get_selected_model_and_voice()
        return entry.model_id if entry is not None else ""

    @property
    def active_voice(self) -> str:
        _entry, voice = self.get_selected_model_and_voice()
        return voice or ""

    def list_models(self) -> list[TTSModelEntry]:
        with self._lock:
            return list(self._discovered_models)

    def refresh_models(self) -> list[TTSModelEntry]:
        models = discover_tts_models(self._tts_models_dir())
        with self._lock:
            self._discovered_models = models
        return models

    def get_selected_model_and_voice(
        self,
        options: dict[str, Any] | None = None,
    ) -> tuple[TTSModelEntry | None, str | None]:
        with self._lock:
            tts_cfg = self._tts_cfg()
            preferred_model = str(
                (options.get("model") if options and options.get("model") else None)
                or tts_cfg.get("model")
                or ""
            ).strip() or None
            preferred_voice = str(
                (options.get("voice") if options and options.get("voice") else None)
                or tts_cfg.get("voice")
                or ""
            ).strip() or None
            models = list(self._discovered_models)
        return resolve_tts_selection(models, preferred_model=preferred_model, preferred_voice=preferred_voice)

    def update_config(self, config: dict[str, Any]) -> None:
        with self._lock:
            self._config = dict(config)
        self.refresh_models()

    def _default_load_yomi(self, yomi_dir: Path, words_path: Path, device: str) -> Any:
        from chibi_tts.text import reader as load_reader

        return load_reader(str(yomi_dir), str(words_path), device=device)

    def _default_load_model(self, model_dir: Path, device: str) -> Any:
        import chibi_tts

        return chibi_tts.load(str(model_dir), device=device)

    def _default_speak(self, model: Any, yomi: Any, text: str, voice: str, **kwargs: Any) -> tuple[Any, Any]:
        import chibi_tts

        return chibi_tts.speak(model, yomi, text, voice, **kwargs)

    def ensure_loaded(self, *, target_model: TTSModelEntry | None = None) -> TTSModelEntry:
        """Load chibi-yomi (once) and the selected chibi-tts checkpoint into memory."""
        with self._synth_lock:
            with self._lock:
                if not self._discovered_models:
                    self._discovered_models = discover_tts_models(self._tts_models_dir())
                entry = target_model
                if entry is None:
                    entry, _ = self.get_selected_model_and_voice()
                yomi_dir = self._yomi_dir()
                device = self._device()

            if entry is None:
                msg = f"TTS モデルが見つかりません: {self._tts_models_dir()}"
                with self._lock:
                    self._last_error = msg
                raise FileNotFoundError(msg)

            if self._yomi_loader is None and not is_valid_yomi_dir(yomi_dir):
                msg = f"chibi-yomi モデルが見つかりません: {yomi_dir}"
                with self._lock:
                    self._last_error = msg
                raise FileNotFoundError(msg)

            need_yomi = self._yomi is None or self._loaded_yomi_dir != yomi_dir
            need_model = (
                self._model is None
                or self._loaded_model_entry is None
                or self._loaded_model_entry.path != entry.path
            )
            if not need_yomi and not need_model:
                with self._lock:
                    self._last_error = None
                return entry

            with self._lock:
                self._loading = True
                self._last_error = None

            t0 = time.perf_counter()
            try:
                if need_yomi:
                    loader = self._yomi_loader or self._default_load_yomi
                    yomi_obj = loader(yomi_dir, yomi_dir / "words.tsv", device)
                    with self._lock:
                        self._yomi = yomi_obj
                        self._loaded_yomi_dir = yomi_dir

                if need_model:
                    mloader = self._model_loader or self._default_load_model
                    model_obj = mloader(entry.path, device)
                    with self._lock:
                        self._model = model_obj
                        self._loaded_model_entry = entry

                elapsed = time.perf_counter() - t0
                with self._lock:
                    self._load_time_sec = elapsed
                    self._last_error = None
                return entry
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._last_error = str(exc)
                raise
            finally:
                with self._lock:
                    self._loading = False

    def health_check(self) -> bool:
        return self.is_ready

    def get_models_info(self) -> dict[str, Any]:
        models = self.refresh_models()
        active_entry, active_voice = self.get_selected_model_and_voice()
        return {
            "ready": self.is_ready,
            "loading": self.is_loading,
            "error": self.last_error,
            "active_model": active_entry.model_id if active_entry else None,
            "active_voice": active_voice,
            "models": [
                {
                    "id": m.model_id,
                    "name": m.name,
                    "voices": list(m.voices),
                    "sample_rate": m.sample_rate,
                    "path": str(m.path),
                }
                for m in models
            ],
        }

    def _merged_options(self, options: dict[str, Any] | None = None) -> tuple[TTSModelEntry | None, dict[str, Any]]:
        entry, voice = self.get_selected_model_and_voice(options)
        with self._lock:
            tts_cfg = self._tts_cfg()
            merged: dict[str, Any] = {
                "model": entry.model_id if entry is not None else str(tts_cfg.get("model") or ""),
                "voice": voice or str(tts_cfg.get("voice") or "torano"),
                "speed": float(tts_cfg.get("speed", 1.0)),
                "pitch_shift": float(tts_cfg.get("pitch_shift", 0.0)),
                "pitch_range": float(tts_cfg.get("pitch_range", 1.0)),
                "seed": int(tts_cfg.get("seed", 0)),
            }
        if options:
            for key in ("speed", "pitch_shift", "pitch_range", "seed"):
                if key in options and options[key] is not None:
                    merged[key] = options[key]
        merged["speed"] = round(float(merged["speed"]), 4)
        merged["pitch_shift"] = float(merged["pitch_shift"])
        merged["pitch_range"] = float(merged["pitch_range"])
        merged["seed"] = int(merged["seed"])
        return entry, merged

    def build_cache_key(
        self,
        text: str,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, ...]:
        _entry, merged = self._merged_options(options)
        return (
            "chibi_tts",
            merged["model"],
            merged["voice"],
            text,
            merged["speed"],
            merged["pitch_shift"],
            merged["pitch_range"],
            merged["seed"],
        )

    def synthesize_pcm(
        self,
        text: str,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, int]:
        cleaned = str(text or "").strip()
        if not cleaned:
            raise ValueError("読み上げるテキストが空です")

        entry, merged = self._merged_options(options)
        loaded_entry = self.ensure_loaded(target_model=entry)
        selected_voice = merged["voice"]
        if loaded_entry.voices and selected_voice not in loaded_entry.voices:
            selected_voice = loaded_entry.voices[0]

        speak_fn = self._speaker_fn or self._default_speak
        with self._synth_lock:
            wave, _utterances = speak_fn(
                self._model,
                self._yomi,
                cleaned,
                selected_voice,
                speed=float(merged["speed"]),
                pitch_shift=float(merged["pitch_shift"]),
                pitch_range=float(merged["pitch_range"]),
                seed=int(merged["seed"]),
            )

        if hasattr(wave, "detach"):
            wav_np = wave.detach().cpu().numpy()
        elif hasattr(wave, "numpy"):
            wav_np = wave.numpy()
        else:
            wav_np = np.asarray(wave)
        return np.ascontiguousarray(wav_np, dtype=np.float32), int(loaded_entry.sample_rate)

    def synthesize(
        self,
        text: str,
        options: dict[str, Any] | None = None,
    ) -> bytes:
        wav_np, sample_rate = self.synthesize_pcm(text, options=options)
        buf = io.BytesIO()
        sf.write(buf, wav_np, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def close(self) -> None:
        with self._synth_lock:
            with self._lock:
                self._model = None
                self._yomi = None
                self._loaded_model_entry = None
                self._loaded_yomi_dir = None
