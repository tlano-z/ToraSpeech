from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from services.audio_input import resample_mono_float32
from services.model_manager import is_valid_asr_dir
from services.paths import resolve_app_path


@dataclass(frozen=True)
class ASRResult:
    text: str
    kana: str
    ctc: str = ""
    frames: int = 0
    audio_sec: float = 0.0
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class ASRStreamResult:
    ctc: str
    kana: str = ""
    frames: int = 0
    audio_sec: float = 0.0
    elapsed_ms: float = 0.0


class ChibiASREngine:
    """In-process chibi-asr recognizer with lazy loading and thread-safe inference."""

    def __init__(
        self,
        model_dir: str | Path = "models/chibi-asr",
        *,
        device: str = "cpu",
        loader: Callable[[Path, str], Any] | None = None,
    ) -> None:
        self._state_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._loader = loader

        self._model_dir = resolve_app_path(model_dir)
        self._device = str(device or "cpu").strip() or "cpu"
        self._recognizer: Any = None
        self._loaded_model_dir: Path | None = None
        self._sample_rate = 16000
        self._loading = False
        self._load_time_sec = 0.0
        self._last_error: str | None = None

    @property
    def model_dir(self) -> Path:
        with self._state_lock:
            return self._model_dir

    @model_dir.setter
    def model_dir(self, value: str | Path) -> None:
        resolved = resolve_app_path(value)
        with self._state_lock:
            if resolved != self._model_dir:
                self._model_dir = resolved

    @property
    def device(self) -> str:
        with self._state_lock:
            return self._device

    @device.setter
    def device(self, value: str) -> None:
        normalized = str(value or "cpu").strip() or "cpu"
        with self._state_lock:
            self._device = normalized

    @property
    def is_loaded(self) -> bool:
        with self._state_lock:
            return self._recognizer is not None and self._loaded_model_dir == self._model_dir

    @property
    def is_loading(self) -> bool:
        with self._state_lock:
            return self._loading

    @property
    def last_error(self) -> str | None:
        with self._state_lock:
            return self._last_error

    @property
    def load_time_sec(self) -> float:
        with self._state_lock:
            return self._load_time_sec

    def has_model_files(self) -> bool:
        if self._loader is not None:
            return True
        return is_valid_asr_dir(self.model_dir)

    def health_check(self) -> bool:
        return self.is_loaded or self.has_model_files()

    def _default_load(self, model_dir: Path, device: str) -> Any:
        import chibi_asr

        return chibi_asr.load(str(model_dir), device=device)

    def ensure_loaded(self) -> Any:
        with self._infer_lock:
            with self._state_lock:
                model_dir = self._model_dir
                device = self._device
                if self._recognizer is not None and self._loaded_model_dir == model_dir:
                    return self._recognizer
                self._loading = True
                self._last_error = None

            if self._loader is None and not is_valid_asr_dir(model_dir):
                msg = f"chibi-asr モデルが見つかりません: {model_dir}"
                with self._state_lock:
                    self._loading = False
                    self._last_error = msg
                raise FileNotFoundError(msg)

            t0 = time.perf_counter()
            try:
                load_fn = self._loader or self._default_load
                rec = load_fn(model_dir, device)
                sr = 16000
                try:
                    sr = int(rec.config.audio.sample_rate)
                except Exception:  # noqa: BLE001
                    sr = 16000
                elapsed = time.perf_counter() - t0
                with self._state_lock:
                    self._recognizer = rec
                    self._loaded_model_dir = model_dir
                    self._sample_rate = sr
                    self._load_time_sec = elapsed
                    self._last_error = None
                return rec
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._last_error = str(exc)
                raise
            finally:
                with self._state_lock:
                    self._loading = False

    def recognize(self, samples: np.ndarray, sample_rate: int = 16000) -> ASRResult:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return ASRResult(text="", kana="")

        rec = self.ensure_loaded()
        target_sr = self._sample_rate
        if sample_rate != target_sr:
            arr = resample_mono_float32(arr, int(sample_rate), target_sr)

        audio_sec = float(arr.size) / float(target_sr) if target_sr > 0 else 0.0
        t0 = time.perf_counter()
        with self._infer_lock:
            res = rec.recognize(arr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ASRResult(
            text=str(getattr(res, "text", "") or ""),
            kana=str(getattr(res, "kana", "") or ""),
            ctc=str(getattr(res, "ctc", "") or ""),
            frames=int(getattr(res, "frames", 0) or 0),
            audio_sec=round(audio_sec, 3),
            elapsed_ms=round(elapsed_ms, 2),
        )

    def stream(self, samples: np.ndarray, sample_rate: int = 16000) -> ASRStreamResult:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return ASRStreamResult(ctc="")

        rec = self.ensure_loaded()
        target_sr = self._sample_rate
        if sample_rate != target_sr:
            arr = resample_mono_float32(arr, int(sample_rate), target_sr)

        audio_sec = float(arr.size) / float(target_sr) if target_sr > 0 else 0.0
        t0 = time.perf_counter()
        with self._infer_lock:
            res = rec.stream(arr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ASRStreamResult(
            ctc=str(getattr(res, "ctc", "") or ""),
            kana=str(getattr(res, "kana", "") or ""),
            frames=int(getattr(res, "frames", 0) or 0),
            audio_sec=round(audio_sec, 3),
            elapsed_ms=round(elapsed_ms, 2),
        )

    def close(self) -> None:
        with self._infer_lock:
            with self._state_lock:
                self._recognizer = None
                self._loaded_model_dir = None
