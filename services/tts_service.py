from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Any

import numpy as np

from services.audio_player import AudioPlayer
from services.chibi_tts_engine import ChibiTTSEngine
from services.osc_service import OSCService


@dataclass(frozen=True)
class PreparedSpeech:
    audio: np.ndarray
    sample_rate: int
    duration_sec: float


class TTSService:
    def __init__(
        self,
        *,
        config: dict[str, Any],
        engine: ChibiTTSEngine | None = None,
        audio_player: AudioPlayer,
        osc_service: OSCService | None = None,
    ) -> None:
        self._state_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._warmup_lock = threading.Lock()

        self._config = config
        self._engine = engine or ChibiTTSEngine(config)
        self.audio_player = audio_player
        self._osc_service = osc_service

        self._audio_cache: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._warmed_up = False
        self._has_synthesized = threading.Event()

    @property
    def engine(self) -> ChibiTTSEngine:
        with self._state_lock:
            return self._engine

    @property
    def config(self) -> dict[str, Any]:
        with self._state_lock:
            return self._config

    @config.setter
    def config(self, value: dict[str, Any]) -> None:
        with self._state_lock:
            self._config = value
            engine = self._engine
        engine.update_config(value)
        self._trim_cache_to_limit()

    @property
    def osc_service(self) -> OSCService | None:
        with self._state_lock:
            return self._osc_service

    @osc_service.setter
    def osc_service(self, value: OSCService | None) -> None:
        with self._state_lock:
            self._osc_service = value

    def update_config(
        self,
        new_config: dict[str, Any],
        *,
        osc_service: OSCService | None = None,
        clear_cache: bool = False,
    ) -> None:
        old_osc: OSCService | None = None
        with self._state_lock:
            self._config = new_config
            engine = self._engine
            if osc_service is not None and osc_service is not self._osc_service:
                old_osc = self._osc_service
                self._osc_service = osc_service

        engine.update_config(new_config)

        if old_osc is not None:
            old_osc.close()

        if clear_cache:
            self.clear_cache()
        else:
            self._trim_cache_to_limit()

    def _get_tts_setting(self, key: str, default: Any) -> Any:
        cfg = self.config
        tts_cfg = cfg.get("tts", {})
        if isinstance(tts_cfg, dict) and key in tts_cfg:
            return tts_cfg[key]
        return default

    def _cache_settings(self) -> tuple[bool, int]:
        enabled = bool(self._get_tts_setting("cache_enabled", True))
        try:
            max_entries = int(self._get_tts_setting("cache_max_entries", 32))
        except (TypeError, ValueError):
            max_entries = 32
        return enabled and max_entries > 0, max(0, max_entries)

    def _trim_cache_to_limit(self) -> None:
        enabled, max_entries = self._cache_settings()
        with self._cache_lock:
            if not enabled:
                self._audio_cache.clear()
                return
            while len(self._audio_cache) > max_entries:
                self._audio_cache.popitem(last=False)

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._audio_cache.clear()

    def ensure_loaded(self) -> None:
        self.engine.ensure_loaded()

    def health_check(self) -> bool:
        try:
            return bool(self.engine.health_check())
        except Exception:  # noqa: BLE001
            return False

    def get_models_info(self) -> dict[str, Any]:
        return self.engine.get_models_info()

    def warmup(self, text: str = "あ") -> bool:
        if not bool(self._get_tts_setting("warmup_on_connect", True)):
            return False
        if self._has_synthesized.is_set():
            return False

        with self._warmup_lock:
            if self._warmed_up or self._has_synthesized.is_set():
                return False
            try:
                _ = self.synthesize(text, use_cache=False, mark_synthesized=False)
                self._warmed_up = True
                return True
            except Exception:  # noqa: BLE001
                return False

    def synthesize(
        self,
        text: str,
        options: dict[str, Any] | None = None,
        *,
        use_cache: bool = True,
        mark_synthesized: bool = True,
    ) -> bytes:
        if mark_synthesized:
            self._has_synthesized.set()

        engine = self.engine
        cache_enabled, max_entries = self._cache_settings()
        cache_key = engine.build_cache_key(text, options=options)

        if use_cache and cache_enabled:
            with self._cache_lock:
                cached = self._audio_cache.get(cache_key)
                if cached is not None:
                    self._audio_cache.move_to_end(cache_key)
                    return cached

        wav_bytes = engine.synthesize(text, options=options)

        if use_cache and cache_enabled and max_entries > 0:
            with self._cache_lock:
                self._audio_cache[cache_key] = wav_bytes
                self._audio_cache.move_to_end(cache_key)
                while len(self._audio_cache) > max_entries:
                    self._audio_cache.popitem(last=False)

        return wav_bytes

    def play(self, wav_bytes: bytes) -> tuple[float, list[str]]:
        return self.audio_player.play_wav_bytes(wav_bytes)

    def prepare_speech(
        self,
        text: str,
        *,
        tts_enabled: bool,
        options: dict[str, Any] | None = None,
    ) -> PreparedSpeech | None:
        if not tts_enabled:
            return None
        wav_bytes = self.synthesize(text, options=options)
        audio, sample_rate = self.audio_player.prepare_audio(wav_bytes)
        duration_sec = float(audio.shape[0]) / float(sample_rate) if sample_rate > 0 else 0.0
        return PreparedSpeech(audio=audio, sample_rate=sample_rate, duration_sec=duration_sec)

    def play_prepared(
        self,
        text: str,
        prepared: PreparedSpeech | None,
        *,
        send_osc: bool,
        tts_enabled: bool,
        display_text: str | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "audio_duration_sec": 0.0,
            "audio_errors": [],
        }
        osc_service = self.osc_service
        osc_text = display_text if display_text is not None else text

        if not tts_enabled or prepared is None:
            if send_osc and osc_service is not None:
                try:
                    osc_service.send_chatbox_message(osc_text)
                except Exception as exc:  # noqa: BLE001
                    result.setdefault("osc_errors", []).append(str(exc))
            return result

        result["audio_duration_sec"] = prepared.duration_sec

        if send_osc and osc_service is not None:
            try:
                osc_service.send_chatbox_message(osc_text)
            except Exception as exc:  # noqa: BLE001
                result.setdefault("osc_errors", []).append(str(exc))

        play_errors = self.audio_player.play_audio_array(prepared.audio, prepared.sample_rate)
        result["audio_errors"] = play_errors
        return result

    def speak(
        self,
        text: str,
        *,
        send_osc: bool,
        tts_enabled: bool,
        options: dict[str, Any] | None = None,
        display_text: str | None = None,
    ) -> dict[str, Any]:
        prepared = self.prepare_speech(text, tts_enabled=tts_enabled, options=options)
        return self.play_prepared(
            text,
            prepared,
            send_osc=send_osc,
            tts_enabled=tts_enabled,
            display_text=display_text,
        )

    def abort_playback(self) -> None:
        self.audio_player.abort()

    def close(self) -> None:
        self.abort_playback()
        self.audio_player.close()
        self.engine.close()
        osc_service = self.osc_service
        if osc_service is not None:
            osc_service.close()
