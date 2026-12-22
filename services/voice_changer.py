from __future__ import annotations

import ctypes
from dataclasses import dataclass
import queue
import re
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

from services.audio_input import MicrophoneCapture, SegmenterEvent, UtteranceSegmenter, VADConfig
from services.chibi_asr_engine import ASRResult, ChibiASREngine

_PUNCT_ONLY_RE = re.compile(r"^[\s、。,.!?？！・ー_…\-]+$")

# Windows Virtual-Key codes for global Push-To-Talk polling (zero external dependencies)
PTT_KEY_VK_MAP: dict[str, int] = {
    "LeftCtrl": 0xA2,
    "RightCtrl": 0xA3,
    "LeftAlt": 0xA4,
    "RightAlt": 0xA5,
    "LeftShift": 0xA0,
    "RightShift": 0xA1,
    "Mouse4": 0x05,
    "Mouse5": 0x06,
    "MiddleMouse": 0x04,
    "F9": 0x78,
    "F10": 0x79,
    "F11": 0x7A,
    "F12": 0x7B,
    "ScrollLock": 0x91,
    "Pause": 0x13,
    "CapsLock": 0x14,
}
DEFAULT_PTT_KEY = "LeftCtrl"


def format_kana_for_tts(kana: str) -> str:
    """Convert chibi-asr kana output (`_` pause, `？` rising) into TTS-friendly katakana text."""
    cleaned = str(kana or "").strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"_+", "、", cleaned)
    cleaned = cleaned.strip("、")
    return cleaned


def is_valid_transcript(
    text: str,
    kana: str,
    audio_sec: float,
    *,
    min_chars: int = 1,
) -> bool:
    candidate = (text or "").strip()
    kana_clean = format_kana_for_tts(kana)
    effective = candidate or kana_clean
    if not effective:
        return False
    if _PUNCT_ONLY_RE.match(effective):
        return False
    content = re.sub(r"[\s、。,.!?？！・_…\-]", "", effective)
    if len(content) < max(1, int(min_chars)):
        return False
    # Filter ultra-short 1-char click/pop false positives
    if len(content) == 1 and audio_sec < 0.32:
        return False
    return True


def select_speech_and_display_text(
    result: ASRResult,
    *,
    tts_text_source: str = "text",
) -> tuple[str, str]:
    display_text = result.text.strip()
    kana_text = format_kana_for_tts(result.kana)
    source = (tts_text_source or "text").strip().lower()
    if source == "kana" and kana_text:
        speech_text = kana_text
    else:
        speech_text = display_text or kana_text
    if not display_text:
        display_text = speech_text
    return speech_text, display_text


_USER32 = None
if sys.platform == "win32":
    try:
        _USER32 = ctypes.WinDLL("user32", use_last_error=True)
        _USER32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        _USER32.GetAsyncKeyState.restype = ctypes.c_short
    except Exception:  # noqa: BLE001
        _USER32 = None


def _is_vk_pressed_windows(vk_code: int) -> bool:
    if _USER32 is None:
        return False
    try:
        return int(_USER32.GetAsyncKeyState(int(vk_code))) < 0
    except Exception:  # noqa: BLE001
        return False


class _SileroVADAdapter:
    """Optional Silero VAD wrapper when silero-vad / onnxruntime is installed in the environment."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self._sample_rate = sample_rate
        self._model = None
        self._available = False
        self._load_error: str | None = None
        self._buf = np.zeros((0,), dtype=np.float32)
        self._last_prob = 0.0
        self._try_load()

    @property
    def available(self) -> bool:
        return self._available

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _try_load(self) -> None:
        try:
            from silero_vad import load_silero_vad  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]

            self._torch = torch
            self._model = load_silero_vad(onnx=True)
            self._available = True
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            self._available = False

    def __call__(self, chunk: np.ndarray) -> float:
        if not self._available or self._model is None:
            return 0.0
        self._buf = np.concatenate([self._buf, np.asarray(chunk, dtype=np.float32).reshape(-1)])
        win = 512 if self._sample_rate == 16000 else 256
        prob = self._last_prob
        while self._buf.size >= win:
            frame = self._buf[:win]
            self._buf = self._buf[win:]
            tensor = self._torch.from_numpy(frame.copy())
            prob = float(self._model(tensor, self._sample_rate).item())
        self._last_prob = prob
        return prob


@dataclass
class VoiceChangerSettings:
    enabled: bool = True
    model_dir: str = "models/chibi-asr"
    device: str = "cpu"
    preload_on_startup: bool = False
    input_device: str = ""
    input_gain: float = 1.0
    mode: str = "auto"  # "auto" | "ptt" | "draft"
    ptt_key: str = DEFAULT_PTT_KEY
    tts_text_source: str = "text"  # "text" | "kana"
    streaming_preview: bool = True
    send_osc_typing: bool = True
    pause_during_playback: bool = False
    playback_release_cooldown_sec: float = 0.25
    vad_engine: str = "rms"  # "rms" | "silero"
    vad_start_threshold: float = 0.025
    vad_stop_threshold: float = 0.015
    silence_sec: float = 0.55
    min_speech_sec: float = 0.25
    pre_roll_sec: float = 0.25
    max_utterance_sec: float = 10.0
    long_speech_silence_sec: float = 0.22
    hard_max_utterance_sec: float = 15.0
    stream_interval_sec: float = 0.64
    silero_threshold: float = 0.5
    min_chars: int = 1

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> VoiceChangerSettings:
        asr = config.get("asr", {}) if isinstance(config, dict) else {}
        if not isinstance(asr, dict):
            asr = {}
        mode = str(asr.get("mode", "auto")).strip().lower()
        if mode not in ("auto", "ptt", "draft"):
            mode = "auto"
        tts_source = str(asr.get("tts_text_source", "text")).strip().lower()
        if tts_source not in ("text", "kana"):
            tts_source = "text"
        vad_engine = str(asr.get("vad_engine", "rms")).strip().lower()
        if vad_engine not in ("rms", "silero"):
            vad_engine = "rms"
        raw_ptt_key = str(asr.get("ptt_key", DEFAULT_PTT_KEY) or DEFAULT_PTT_KEY)
        ptt_key = raw_ptt_key if raw_ptt_key in PTT_KEY_VK_MAP else DEFAULT_PTT_KEY
        return cls(
            enabled=bool(asr.get("enabled", True)),
            model_dir=str(asr.get("model_dir", "models/chibi-asr") or "models/chibi-asr"),
            device=str(asr.get("device", "cpu") or "cpu"),
            preload_on_startup=bool(asr.get("preload_on_startup", False)),
            input_device=str(asr.get("input_device", "") or ""),
            input_gain=max(0.1, min(20.0, float(asr.get("input_gain", 1.0)))),
            mode=mode,
            ptt_key=ptt_key,
            tts_text_source=tts_source,
            streaming_preview=bool(asr.get("streaming_preview", True)),
            send_osc_typing=bool(asr.get("send_osc_typing", True)),
            pause_during_playback=bool(asr.get("pause_during_playback", False)),
            playback_release_cooldown_sec=max(0.0, float(asr.get("playback_release_cooldown_sec", 0.25))),
            vad_engine=vad_engine,
            vad_start_threshold=max(0.001, float(asr.get("vad_start_threshold", 0.025))),
            vad_stop_threshold=max(0.0005, float(asr.get("vad_stop_threshold", 0.015))),
            silence_sec=max(0.15, float(asr.get("silence_sec", 0.55))),
            min_speech_sec=max(0.08, float(asr.get("min_speech_sec", 0.25))),
            pre_roll_sec=max(0.0, float(asr.get("pre_roll_sec", 0.25))),
            max_utterance_sec=max(2.0, float(asr.get("max_utterance_sec", 10.0))),
            long_speech_silence_sec=max(0.1, float(asr.get("long_speech_silence_sec", 0.22))),
            hard_max_utterance_sec=max(3.0, float(asr.get("hard_max_utterance_sec", 15.0))),
            stream_interval_sec=max(0.2, float(asr.get("stream_interval_sec", 0.64))),
            silero_threshold=float(asr.get("silero_threshold", 0.5)),
            min_chars=max(1, int(asr.get("min_chars", 1))),
        )

    def to_vad_config(self) -> VADConfig:
        return VADConfig(
            sample_rate=16000,
            start_threshold=self.vad_start_threshold,
            stop_threshold=min(self.vad_start_threshold, self.vad_stop_threshold),
            silence_sec=self.silence_sec,
            min_speech_sec=self.min_speech_sec,
            pre_roll_sec=self.pre_roll_sec,
            max_utterance_sec=self.max_utterance_sec,
            long_speech_silence_sec=self.long_speech_silence_sec,
            hard_max_utterance_sec=self.hard_max_utterance_sec,
            stream_interval_sec=self.stream_interval_sec,
            vad_engine=self.vad_engine,
            silero_threshold=self.silero_threshold,
        )


class VoiceChangerService:
    """Manages microphone capture -> VAD/PTT -> in-process chibi-asr streaming & finalization."""

    def __init__(
        self,
        settings: VoiceChangerSettings,
        *,
        asr_engine: ChibiASREngine | None = None,
        on_level: Callable[[float, bool], None] | None = None,
        on_partial: Callable[[str], None] | None = None,
        on_speech_activity: Callable[[bool], None] | None = None,
        on_final_submit: Callable[[str, str, ASRResult], None] | None = None,
        on_final_draft: Callable[[str, str, ASRResult], None] | None = None,
        on_state: Callable[[str], None] | None = None,
        on_ptt_active: Callable[[bool], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        hotkey_checker: Callable[[int], bool] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._settings = settings
        self.asr_engine = asr_engine or ChibiASREngine(
            model_dir=settings.model_dir,
            device=settings.device,
        )
        self._on_level = on_level
        self._on_partial = on_partial
        self._on_speech_activity = on_speech_activity
        self._on_final_submit = on_final_submit
        self._on_final_draft = on_final_draft
        self._on_state = on_state
        self._on_ptt_active = on_ptt_active
        self._on_log = on_log
        self._hotkey_checker = hotkey_checker or _is_vk_pressed_windows

        self._silero: _SileroVADAdapter | None = None
        self._segmenter = UtteranceSegmenter(
            settings.to_vad_config(),
            trigger_mode="ptt" if settings.mode == "ptt" else "vad",
            speech_prob_fn=self._resolve_speech_prob_fn(settings),
        )

        self._capture: MicrophoneCapture | None = None
        self._running = False
        self._stop_event = threading.Event()
        self._playback_active = False
        self._playback_ended_at = 0.0
        self._manual_ptt_pressed = False
        self._hotkey_ptt_pressed = False
        self._ui_hotkey_ptt_pressed = False
        self._utterance_epoch = 0

        self._stream_cond = threading.Condition()
        self._latest_stream_item: tuple[int, np.ndarray] | None = None
        self._stream_thread: threading.Thread | None = None

        self._final_queue: queue.Queue[tuple[int, np.ndarray] | None] = queue.Queue()
        self._final_thread: threading.Thread | None = None

        self._ptt_thread: threading.Thread | None = None

    @property
    def settings(self) -> VoiceChangerSettings:
        with self._lock:
            return self._settings

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _resolve_speech_prob_fn(self, settings: VoiceChangerSettings) -> Callable[[np.ndarray], float] | None:
        if settings.vad_engine != "silero":
            return None
        if self._silero is None:
            self._silero = _SileroVADAdapter(sample_rate=16000)
            if not self._silero.available:
                self._emit_log(
                    f"Silero VAD が利用できないため RMS VAD にフォールバックします ({self._silero.load_error})"
                )
        return self._silero if self._silero.available else None

    def _emit_log(self, message: str) -> None:
        if self._on_log is not None and message:
            self._on_log(message)

    def _emit_state(self, state: str) -> None:
        if self._on_state is not None:
            self._on_state(state)

    def _emit_partial(self, text: str) -> None:
        if self._on_partial is not None:
            self._on_partial(text)

    def _emit_speech_activity(self, active: bool) -> None:
        if self._on_speech_activity is not None:
            self._on_speech_activity(active)

    def ensure_model_loaded(self) -> None:
        self.asr_engine.ensure_loaded()

    def health_check(self) -> bool:
        return self.asr_engine.health_check()

    def set_playback_active(self, active: bool) -> None:
        with self._lock:
            was_active = self._playback_active
            self._playback_active = bool(active)
            if was_active and not self._playback_active:
                self._playback_ended_at = time.monotonic()

    def is_input_gated(self) -> bool:
        with self._lock:
            if not self._settings.pause_during_playback:
                return False
            if self._playback_active:
                return True
            cooldown = self._settings.playback_release_cooldown_sec
            if cooldown > 0.0 and self._playback_ended_at > 0.0:
                if (time.monotonic() - self._playback_ended_at) < cooldown:
                    return True
            return False

    def update_settings(self, new_settings: VoiceChangerSettings) -> None:
        was_running = self.is_running
        device_changed = False
        with self._lock:
            device_changed = new_settings.input_device != self._settings.input_device
            self._settings = new_settings
            self.asr_engine.model_dir = new_settings.model_dir
            self.asr_engine.device = new_settings.device
            prob_fn = self._resolve_speech_prob_fn(new_settings)
            self._segmenter.update_config(
                new_settings.to_vad_config(),
                trigger_mode="ptt" if new_settings.mode == "ptt" else "vad",
                speech_prob_fn=prob_fn,
            )

        if was_running and device_changed:
            self.stop()
            self.start()

    def start(self) -> None:
        # Ensure ASR model exists / loads before capturing microphone audio.
        self.asr_engine.ensure_loaded()
        with self._lock:
            if self._running:
                return
            self._stop_event.clear()
            self._segmenter.reset()
            self._manual_ptt_pressed = False
            self._hotkey_ptt_pressed = False
            self._ui_hotkey_ptt_pressed = False
            self._utterance_epoch += 1
            device = self._settings.input_device or None

            capture = MicrophoneCapture(
                device=device,
                target_sample_rate=16000,
                block_duration_sec=0.04,
                on_chunk=self._on_audio_chunk,
                on_error=lambda msg: self._emit_log(f"マイク入力エラー: {msg}"),
            )
            capture.start()
            self._capture = capture
            self._running = True

            self._stream_thread = threading.Thread(
                target=self._stream_worker_loop,
                name="asr-stream-worker",
                daemon=True,
            )
            self._final_thread = threading.Thread(
                target=self._final_worker_loop,
                name="asr-final-worker",
                daemon=True,
            )
            self._ptt_thread = threading.Thread(
                target=self._ptt_poll_loop,
                name="asr-ptt-monitor",
                daemon=True,
            )
            self._stream_thread.start()
            self._final_thread.start()
            self._ptt_thread.start()

        self._emit_state("待機中")

    def stop(self) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
            self._utterance_epoch += 1
            capture = self._capture
            self._capture = None
            stream_thread = self._stream_thread
            final_thread = self._final_thread
            ptt_thread = self._ptt_thread
            self._stream_thread = None
            self._final_thread = None
            self._ptt_thread = None
            self._segmenter.reset()

        if capture is not None:
            capture.stop()

        with self._stream_cond:
            self._latest_stream_item = None
            self._stream_cond.notify_all()

        self._drain_final_queue()
        self._final_queue.put(None)

        for th in (ptt_thread, stream_thread, final_thread):
            if th is not None and th is not threading.current_thread():
                th.join(timeout=1.5)

        self._emit_speech_activity(False)
        self._emit_partial("")
        if self._on_ptt_active is not None:
            self._on_ptt_active(False)
        if self._on_level is not None:
            self._on_level(0.0, False)
        self._emit_state("停止")

    def close(self) -> None:
        self.stop()
        self.asr_engine.close()

    def set_manual_ptt(self, pressed: bool) -> None:
        with self._lock:
            self._manual_ptt_pressed = bool(pressed)
            combined = self._manual_ptt_pressed or self._hotkey_ptt_pressed or self._ui_hotkey_ptt_pressed
            running = self._running
        if running:
            self._apply_ptt_state(combined)

    def set_ui_hotkey_ptt(self, pressed: bool) -> None:
        with self._lock:
            pressed_bool = bool(pressed)
            if pressed_bool == self._ui_hotkey_ptt_pressed:
                return
            self._ui_hotkey_ptt_pressed = pressed_bool
            combined = self._manual_ptt_pressed or self._hotkey_ptt_pressed or self._ui_hotkey_ptt_pressed
            running = self._running
        if running:
            self._apply_ptt_state(combined)

    def _apply_ptt_state(self, active: bool) -> None:
        with self._lock:
            if not self._running or self._settings.mode != "ptt":
                return
            event = self._segmenter.set_ptt_active(active)
        if event is not None:
            if self._on_ptt_active is not None:
                self._on_ptt_active(bool(active))
            self._handle_segmenter_event(event)

    def _ptt_poll_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                mode = self._settings.mode
                key_name = self._settings.ptt_key
            if mode == "ptt":
                vk = PTT_KEY_VK_MAP.get(key_name)
                pressed = self._hotkey_checker(vk) if vk is not None else False
                changed = False
                with self._lock:
                    if pressed != self._hotkey_ptt_pressed:
                        self._hotkey_ptt_pressed = pressed
                        combined = self._manual_ptt_pressed or self._hotkey_ptt_pressed or self._ui_hotkey_ptt_pressed
                        changed = True
                if changed:
                    self._apply_ptt_state(combined)
                time.sleep(0.02)
            else:
                time.sleep(0.1)

    def _on_audio_chunk(self, chunk: np.ndarray) -> None:
        if self._stop_event.is_set():
            return
        gated = self.is_input_gated()
        with self._lock:
            if not self._running:
                return
            gain = float(self._settings.input_gain)
            if gain != 1.0:
                processed = np.clip(np.asarray(chunk, dtype=np.float32) * np.float32(gain), -1.0, 1.0)
            else:
                processed = chunk
            event = self._segmenter.feed(processed, gated=gated)
        self._handle_segmenter_event(event)

    def _handle_segmenter_event(self, event: SegmenterEvent) -> None:
        if self._on_level is not None:
            self._on_level(event.rms, event.is_speaking)

        if event.speech_started:
            with self._lock:
                self._utterance_epoch += 1
                send_typing = self._settings.send_osc_typing
            self._emit_state("録音中")
            if send_typing:
                self._emit_speech_activity(True)

        if event.partial_audio is not None:
            with self._lock:
                streaming_enabled = self._settings.streaming_preview
                epoch = self._utterance_epoch
            if streaming_enabled:
                with self._stream_cond:
                    self._latest_stream_item = (epoch, event.partial_audio)
                    self._stream_cond.notify()

        if event.speech_ended:
            with self._lock:
                self._utterance_epoch += 1
                epoch = self._utterance_epoch
            with self._stream_cond:
                self._latest_stream_item = None
            if event.finalized_audio is not None and event.finalized_audio.size > 0:
                self._emit_state("認識中")
                self._final_queue.put((epoch, event.finalized_audio))
            else:
                self._emit_speech_activity(False)
                self._emit_partial("")
                if not event.is_speaking:
                    self._emit_state("待機中")

    def _stream_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._stream_cond:
                while self._latest_stream_item is None and not self._stop_event.is_set():
                    self._stream_cond.wait(timeout=0.2)
                if self._stop_event.is_set():
                    break
                item = self._latest_stream_item
                self._latest_stream_item = None

            if item is None:
                continue
            epoch, audio = item
            try:
                res = self.asr_engine.stream(audio, sample_rate=16000)
            except Exception:  # noqa: BLE001
                continue

            with self._lock:
                still_same = (epoch == self._utterance_epoch) and self._running
            if still_same and res.ctc:
                self._emit_partial(res.ctc)

    def _final_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            item = self._final_queue.get()
            if item is None:
                self._final_queue.task_done()
                break
            _epoch, audio = item
            try:
                result = self.asr_engine.recognize(audio, sample_rate=16000)
                self._dispatch_final_result(result)
            except Exception as exc:  # noqa: BLE001
                self._emit_log(f"chibi-asr 認識エラー: {exc}")
            finally:
                self._final_queue.task_done()
                if self._final_queue.empty():
                    with self._lock:
                        still_speaking = self._segmenter.is_speaking and self._running
                    if not still_speaking:
                        self._emit_speech_activity(False)
                        self._emit_partial("")
                        if self._running:
                            self._emit_state("待機中")

    def _dispatch_final_result(self, result: ASRResult) -> None:
        with self._lock:
            settings = self._settings
        if not is_valid_transcript(
            result.text,
            result.kana,
            result.audio_sec,
            min_chars=settings.min_chars,
        ):
            return

        speech_text, display_text = select_speech_and_display_text(
            result,
            tts_text_source=settings.tts_text_source,
        )
        if not speech_text:
            return

        if settings.mode == "draft":
            if self._on_final_draft is not None:
                self._on_final_draft(speech_text, display_text, result)
        else:
            if self._on_final_submit is not None:
                self._on_final_submit(speech_text, display_text, result)

    def _drain_final_queue(self) -> None:
        while True:
            try:
                self._final_queue.get_nowait()
                self._final_queue.task_done()
            except queue.Empty:
                break
