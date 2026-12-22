from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import queue
import threading
from typing import Callable

import numpy as np
import sounddevice as sd

LOOPBACK_KEYWORDS = (
    "cable output",
    "vb-audio",
    "stereo mix",
    "ステレオ ミキサー",
    "ステレオミキサー",
    "loopback",
    "what u hear",
    "voicemeeter out",
)


@dataclass(frozen=True)
class AudioInputDeviceEntry:
    index: int
    name: str
    hostapi_index: int
    hostapi_name: str
    max_input_channels: int
    default_samplerate: float

    @property
    def spec(self) -> str:
        return f"{self.name}, {self.hostapi_name}"

    @property
    def is_loopback_like(self) -> bool:
        lower = self.name.lower()
        return any(keyword in lower for keyword in LOOPBACK_KEYWORDS)

    @property
    def display_label(self) -> str:
        sr = int(round(self.default_samplerate)) if self.default_samplerate > 0 else 0
        warn = " [仮想/ループバック注意]" if self.is_loopback_like else ""
        return f"{self.name} [{self.hostapi_name}] ({self.max_input_channels}ch, {sr}Hz){warn}"


def list_input_devices() -> list[AudioInputDeviceEntry]:
    hostapis = sd.query_hostapis()
    devices = sd.query_devices()
    entries: list[AudioInputDeviceEntry] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        hostapi_idx = int(dev.get("hostapi", -1))
        if 0 <= hostapi_idx < len(hostapis):
            hostapi_name = str(hostapis[hostapi_idx].get("name", f"HostAPI {hostapi_idx}"))
        else:
            hostapi_name = f"HostAPI {hostapi_idx}"
        entries.append(
            AudioInputDeviceEntry(
                index=idx,
                name=str(dev.get("name", "")),
                hostapi_index=hostapi_idx,
                hostapi_name=hostapi_name,
                max_input_channels=max_in,
                default_samplerate=float(dev.get("default_samplerate", 0.0) or 0.0),
            )
        )
    return entries


def resolve_input_device_index(device_name: str) -> int | None:
    if not device_name:
        return None
    try:
        info = sd.query_devices(device_name, "input")
        idx = info.get("index")
        return int(idx) if idx is not None else None
    except Exception:  # noqa: BLE001
        return None


def resample_mono_float32(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1, dtype=np.float32)
    else:
        arr = arr.reshape(-1)
    if src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    dst_len = max(1, int(round(arr.size * (float(dst_rate) / float(src_rate)))))
    if dst_len == arr.size:
        return np.ascontiguousarray(arr, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False, dtype=np.float64)
    resampled = np.interp(x_new, x_old, arr.astype(np.float64)).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


@dataclass
class VADConfig:
    sample_rate: int = 16000
    start_threshold: float = 0.025
    stop_threshold: float = 0.015
    silence_sec: float = 0.55
    min_speech_sec: float = 0.25
    pre_roll_sec: float = 0.25
    max_utterance_sec: float = 10.0
    long_speech_silence_sec: float = 0.22
    hard_max_utterance_sec: float = 15.0
    stream_interval_sec: float = 0.64
    vad_engine: str = "rms"
    silero_threshold: float = 0.5


@dataclass(frozen=True)
class SegmenterEvent:
    rms: float
    is_speaking: bool
    speech_started: bool = False
    speech_ended: bool = False
    partial_audio: np.ndarray | None = None
    finalized_audio: np.ndarray | None = None


class UtteranceSegmenter:
    """Segments 16 kHz mono float32 chunks into utterances for VAD or PTT modes."""

    def __init__(
        self,
        config: VADConfig | None = None,
        *,
        trigger_mode: str = "vad",
        speech_prob_fn: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        self._config = config or VADConfig()
        self._trigger_mode = "ptt" if trigger_mode == "ptt" else "vad"
        self._speech_prob_fn = speech_prob_fn

        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_samples = 0
        self._active_chunks: list[np.ndarray] = []
        self._active_samples = 0
        self._speech_samples = 0
        self._silence_samples = 0
        self._since_last_stream_samples = 0
        self._speaking = False
        self._ptt_active = False

    @property
    def config(self) -> VADConfig:
        return self._config

    @property
    def trigger_mode(self) -> str:
        return self._trigger_mode

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def update_config(
        self,
        config: VADConfig,
        *,
        trigger_mode: str | None = None,
        speech_prob_fn: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        self._config = config
        if trigger_mode is not None:
            new_mode = "ptt" if trigger_mode == "ptt" else "vad"
            if new_mode != self._trigger_mode:
                self._trigger_mode = new_mode
                self.reset()
        if speech_prob_fn is not None:
            self._speech_prob_fn = speech_prob_fn
        self._trim_pre_roll()

    def reset(self) -> None:
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._active_chunks.clear()
        self._active_samples = 0
        self._speech_samples = 0
        self._silence_samples = 0
        self._since_last_stream_samples = 0
        self._speaking = False
        self._ptt_active = False

    def _trim_pre_roll(self) -> None:
        max_pre = max(0, int(round(self._config.pre_roll_sec * self._config.sample_rate)))
        while self._pre_roll_samples > max_pre and self._pre_roll:
            removed = self._pre_roll.popleft()
            self._pre_roll_samples -= removed.size

    def _push_pre_roll(self, chunk: np.ndarray) -> None:
        max_pre = max(0, int(round(self._config.pre_roll_sec * self._config.sample_rate)))
        if max_pre <= 0:
            self._pre_roll.clear()
            self._pre_roll_samples = 0
            return
        self._pre_roll.append(chunk)
        self._pre_roll_samples += chunk.size
        self._trim_pre_roll()

    def _finalize_current(self, *, keep_pre_roll: bool = False) -> np.ndarray | None:
        if not self._active_chunks:
            self._speaking = False
            self._active_samples = 0
            self._speech_samples = 0
            self._silence_samples = 0
            self._since_last_stream_samples = 0
            return None

        sr = max(1, int(self._config.sample_rate))
        min_samples = int(round(self._config.min_speech_sec * sr))
        combined = np.concatenate(self._active_chunks).astype(np.float32, copy=False)
        if self._trigger_mode == "vad":
            valid = self._speech_samples >= min_samples
        else:
            # In PTT mode require minimum held duration and sustained non-silent audio
            # (with a forgiving energy floor for quiet mics) so brief button clicks or silent presses are dropped.
            min_ptt_voiced = min(min_samples, max(int(round(0.08 * sr)), int(round(min_samples * 0.35))))
            valid = self._active_samples >= min_samples and self._speech_samples >= min_ptt_voiced

        self._active_chunks.clear()
        self._active_samples = 0
        self._speech_samples = 0
        self._silence_samples = 0
        self._since_last_stream_samples = 0
        self._speaking = False
        if not keep_pre_roll:
            self._pre_roll.clear()
            self._pre_roll_samples = 0

        return combined if valid and combined.size > 0 else None

    def set_ptt_active(self, active: bool) -> SegmenterEvent | None:
        if self._trigger_mode != "ptt":
            self._ptt_active = bool(active)
            return None

        active_bool = bool(active)
        if active_bool == self._ptt_active:
            return None

        self._ptt_active = active_bool
        if active_bool:
            self._speaking = True
            # Do not prepend pre-roll in PTT mode: pre-roll often contains the mouse/key click sound
            # and would artificially satisfy min_speech_sec on an accidental brief click.
            self._active_chunks = []
            self._active_samples = 0
            self._speech_samples = 0
            self._silence_samples = 0
            self._since_last_stream_samples = 0
            self._pre_roll.clear()
            self._pre_roll_samples = 0
            return SegmenterEvent(rms=0.0, is_speaking=True, speech_started=True)

        finalized = self._finalize_current()
        return SegmenterEvent(
            rms=0.0,
            is_speaking=False,
            speech_ended=True,
            finalized_audio=finalized,
        )

    def flush(self) -> np.ndarray | None:
        if not self._speaking and not self._active_chunks:
            return None
        return self._finalize_current()

    def _is_voice_chunk(self, chunk: np.ndarray, rms: float) -> bool:
        start_th = max(0.0005, float(self._config.start_threshold))
        stop_th = max(0.0002, min(start_th, float(self._config.stop_threshold)))
        threshold = stop_th if self._speaking else start_th

        if self._config.vad_engine == "silero" and self._speech_prob_fn is not None:
            # Quick energy floor avoids running neural VAD on digital silence.
            if rms < stop_th * 0.25:
                return False
            try:
                prob = float(self._speech_prob_fn(chunk))
                return prob >= float(self._config.silero_threshold)
            except Exception:  # noqa: BLE001
                pass

        return rms >= threshold

    def feed(self, chunk: np.ndarray, *, gated: bool = False) -> SegmenterEvent:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return SegmenterEvent(rms=0.0, is_speaking=self._speaking)

        rms = float(np.sqrt(np.mean(arr * arr)))
        sr = max(1, int(self._config.sample_rate))
        stream_step = max(1, int(round(self._config.stream_interval_sec * sr)))
        hard_max_samples = max(sr, int(round(self._config.hard_max_utterance_sec * sr)))

        if self._trigger_mode == "ptt":
            if not self._ptt_active:
                if gated:
                    self._pre_roll.clear()
                    self._pre_roll_samples = 0
                else:
                    self._push_pre_roll(arr)
                return SegmenterEvent(rms=rms, is_speaking=False)

            self._active_chunks.append(arr)
            self._active_samples += arr.size
            stop_th = max(0.0002, min(float(self._config.start_threshold), float(self._config.stop_threshold)))
            ptt_voice_th = max(0.002, stop_th * 0.35)
            if rms >= ptt_voice_th:
                self._speech_samples += arr.size
            self._since_last_stream_samples += arr.size

            if self._active_samples >= hard_max_samples:
                finalized = self._finalize_current()
                self._speaking = True
                return SegmenterEvent(
                    rms=rms,
                    is_speaking=True,
                    speech_ended=True,
                    speech_started=True,
                    finalized_audio=finalized,
                )

            partial: np.ndarray | None = None
            if self._since_last_stream_samples >= stream_step:
                self._since_last_stream_samples = 0
                partial = np.concatenate(self._active_chunks).astype(np.float32, copy=False)
            return SegmenterEvent(rms=rms, is_speaking=True, partial_audio=partial)

        # --- VAD mode ---
        if gated and not self._speaking:
            self._pre_roll.clear()
            self._pre_roll_samples = 0
            return SegmenterEvent(rms=rms, is_speaking=False)

        is_voice = False if gated else self._is_voice_chunk(arr, rms)
        speech_started = False

        if not self._speaking:
            if is_voice:
                self._speaking = True
                speech_started = True
                self._active_chunks = list(self._pre_roll)
                self._active_samples = self._pre_roll_samples
                self._pre_roll.clear()
                self._pre_roll_samples = 0
                self._active_chunks.append(arr)
                self._active_samples += arr.size
                self._speech_samples = arr.size
                self._silence_samples = 0
                self._since_last_stream_samples = arr.size
                return SegmenterEvent(rms=rms, is_speaking=True, speech_started=True)

            self._push_pre_roll(arr)
            return SegmenterEvent(rms=rms, is_speaking=False)

        # Currently speaking in VAD mode
        self._active_chunks.append(arr)
        self._active_samples += arr.size
        self._since_last_stream_samples += arr.size

        if is_voice:
            self._speech_samples += arr.size
            self._silence_samples = 0
        else:
            self._silence_samples += arr.size

        silence_limit_sec = float(self._config.silence_sec)
        soft_max_samples = max(sr, int(round(self._config.max_utterance_sec * sr)))
        if self._active_samples >= int(soft_max_samples * 0.7):
            silence_limit_sec = min(silence_limit_sec, float(self._config.long_speech_silence_sec))
        silence_limit_samples = max(1, int(round(silence_limit_sec * sr)))

        if self._silence_samples >= silence_limit_samples or self._active_samples >= hard_max_samples:
            finalized = self._finalize_current()
            return SegmenterEvent(
                rms=rms,
                is_speaking=False,
                speech_started=speech_started,
                speech_ended=True,
                finalized_audio=finalized,
            )

        partial = None
        if self._since_last_stream_samples >= stream_step:
            self._since_last_stream_samples = 0
            partial = np.concatenate(self._active_chunks).astype(np.float32, copy=False)

        return SegmenterEvent(
            rms=rms,
            is_speaking=True,
            speech_started=speech_started,
            partial_audio=partial,
        )


class MicrophoneCapture:
    """Captures mono float32 audio at target_sample_rate (default 16 kHz) on a worker thread."""

    def __init__(
        self,
        *,
        device: str | int | None = None,
        target_sample_rate: int = 16000,
        block_duration_sec: float = 0.04,
        on_chunk: Callable[[np.ndarray], None],
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self._device = device if device != "" else None
        self._target_sr = int(target_sample_rate)
        self._block_duration_sec = max(0.01, float(block_duration_sec))
        self._on_chunk = on_chunk
        self._on_error = on_error

        self._stream: sd.InputStream | None = None
        self._stream_sr = self._target_sr
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=128)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._stream is not None and not self._stop_event.is_set()

    @property
    def actual_sample_rate(self) -> int:
        return self._stream_sr

    def start(self) -> None:
        with self._lock:
            if self._stream is not None:
                return
            self._stop_event.clear()
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

            stream, opened_sr = self._open_input_stream()
            self._stream = stream
            self._stream_sr = opened_sr
            self._worker = threading.Thread(
                target=self._dispatch_loop,
                name="mic-capture-worker",
                daemon=True,
            )
            self._worker.start()
            self._stream.start()

    def _open_input_stream(self) -> tuple[sd.InputStream, int]:
        candidates: list[int] = [self._target_sr]
        try:
            info = sd.query_devices(self._device, "input")
            default_sr = int(round(float(info.get("default_samplerate", 0.0) or 0.0)))
            if default_sr > 0 and default_sr not in candidates:
                candidates.append(default_sr)
        except Exception:  # noqa: BLE001
            pass
        for fallback in (48000, 44100):
            if fallback not in candidates:
                candidates.append(fallback)

        last_exc: Exception | None = None
        for sr in candidates:
            blocksize = max(128, int(round(sr * self._block_duration_sec)))
            try:
                stream = sd.InputStream(
                    samplerate=sr,
                    blocksize=blocksize,
                    device=self._device,
                    channels=1,
                    dtype="float32",
                    callback=self._audio_callback,
                )
                return stream, sr
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
        raise RuntimeError(f"Failed to open input stream (device={self._device!r}): {last_exc}")

    def _audio_callback(self, indata: np.ndarray, _frames: int, _time_info: object, _status: sd.CallbackFlags) -> None:
        if self._stop_event.is_set():
            return
        chunk = np.array(indata[:, 0] if indata.ndim > 1 else indata, dtype=np.float32, copy=True)
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Drop oldest frame to stay real-time.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                pass

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                raw = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if raw is None:
                break
            try:
                if self._stream_sr != self._target_sr:
                    chunk = resample_mono_float32(raw, self._stream_sr, self._target_sr)
                else:
                    chunk = raw
                self._on_chunk(chunk)
            except Exception as exc:  # noqa: BLE001
                if self._on_error is not None and not self._stop_event.is_set():
                    self._on_error(str(exc))

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            stream = self._stream
            self._stream = None
            worker = self._worker
            self._worker = None

        if stream is not None:
            try:
                stream.stop()
            except Exception:  # noqa: BLE001
                pass
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass

        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=1.5)
