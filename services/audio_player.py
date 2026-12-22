from __future__ import annotations

from dataclasses import dataclass
import io
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sounddevice as sd
import soundfile as sf


@dataclass(frozen=True)
class AudioDeviceEntry:
    index: int
    name: str
    hostapi_index: int
    hostapi_name: str
    max_output_channels: int
    default_samplerate: float

    @property
    def spec(self) -> str:
        return f"{self.name}, {self.hostapi_name}"

    @property
    def display_label(self) -> str:
        sr = int(round(self.default_samplerate)) if self.default_samplerate > 0 else 0
        return f"{self.name} [{self.hostapi_name}] ({self.max_output_channels}ch, {sr}Hz)"


class AudioPlayer:
    def __init__(
        self,
        device_names: Sequence[str],
        pre_silence_sec: float = 0.1,
        post_silence_sec: float = 0.1,
        normalize_audio: bool = True,
        output_gain: float = 1.0,
    ) -> None:
        self._lock = threading.Lock()
        self._abort_lock = threading.Lock()
        self._closed = False

        self._device_names: list[str] = [str(name) for name in device_names if name]
        self._pre_silence_sec = max(0.0, float(pre_silence_sec))
        self._post_silence_sec = max(0.0, float(post_silence_sec))
        self._normalize_audio = bool(normalize_audio)
        self._output_gain = max(0.0, float(output_gain))

        self._device_channels_cache: dict[str, int] = {}
        self._active_abort_events: set[threading.Event] = set()
        self._executor: ThreadPoolExecutor | None = None
        self._executor_workers = 0

    @property
    def device_names(self) -> list[str]:
        with self._lock:
            return list(self._device_names)

    @device_names.setter
    def device_names(self, value: Sequence[str]) -> None:
        normalized = [str(name) for name in value if name]
        with self._lock:
            self._device_names = normalized

    @property
    def pre_silence_sec(self) -> float:
        with self._lock:
            return self._pre_silence_sec

    @pre_silence_sec.setter
    def pre_silence_sec(self, value: float) -> None:
        with self._lock:
            self._pre_silence_sec = max(0.0, float(value))

    @property
    def post_silence_sec(self) -> float:
        with self._lock:
            return self._post_silence_sec

    @post_silence_sec.setter
    def post_silence_sec(self, value: float) -> None:
        with self._lock:
            self._post_silence_sec = max(0.0, float(value))

    @property
    def normalize_audio(self) -> bool:
        with self._lock:
            return self._normalize_audio

    @normalize_audio.setter
    def normalize_audio(self, value: bool) -> None:
        with self._lock:
            self._normalize_audio = bool(value)

    @property
    def output_gain(self) -> float:
        with self._lock:
            return self._output_gain

    @output_gain.setter
    def output_gain(self, value: float) -> None:
        with self._lock:
            self._output_gain = max(0.0, float(value))

    def update_settings(
        self,
        *,
        device_names: Sequence[str] | None = None,
        pre_silence_sec: float | None = None,
        post_silence_sec: float | None = None,
        normalize_audio: bool | None = None,
        output_gain: float | None = None,
        clear_cache: bool = True,
    ) -> None:
        with self._lock:
            if device_names is not None:
                self._device_names = [str(name) for name in device_names if name]
            if pre_silence_sec is not None:
                self._pre_silence_sec = max(0.0, float(pre_silence_sec))
            if post_silence_sec is not None:
                self._post_silence_sec = max(0.0, float(post_silence_sec))
            if normalize_audio is not None:
                self._normalize_audio = bool(normalize_audio)
            if output_gain is not None:
                self._output_gain = max(0.0, float(output_gain))
            if clear_cache:
                self._device_channels_cache.clear()

    def clear_device_cache(self) -> None:
        with self._lock:
            self._device_channels_cache.clear()

    @staticmethod
    def list_output_devices() -> list[AudioDeviceEntry]:
        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
        entries: list[AudioDeviceEntry] = []
        for idx, dev in enumerate(devices):
            max_out = int(dev.get("max_output_channels", 0))
            if max_out <= 0:
                continue
            hostapi_idx = int(dev.get("hostapi", -1))
            if 0 <= hostapi_idx < len(hostapis):
                hostapi_name = str(hostapis[hostapi_idx].get("name", f"HostAPI {hostapi_idx}"))
            else:
                hostapi_name = f"HostAPI {hostapi_idx}"
            entries.append(
                AudioDeviceEntry(
                    index=idx,
                    name=str(dev.get("name", "")),
                    hostapi_index=hostapi_idx,
                    hostapi_name=hostapi_name,
                    max_output_channels=max_out,
                    default_samplerate=float(dev.get("default_samplerate", 0.0) or 0.0),
                )
            )
        return entries

    @staticmethod
    def resolve_device_index(device_name: str) -> int | None:
        if not device_name:
            return None
        try:
            info = sd.query_devices(device_name, "output")
            idx = info.get("index")
            return int(idx) if idx is not None else None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def play_test_tone(
        device_spec: str,
        *,
        duration_sec: float = 0.25,
        freq_hz: float = 440.0,
        amplitude: float = 0.2,
    ) -> str | None:
        try:
            info = sd.query_devices(device_spec, "output")
            max_out = int(info.get("max_output_channels", 0))
            if max_out < 1:
                return "max_output_channels < 1"
            sample_rate = int(round(float(info.get("default_samplerate", 44100.0) or 44100.0)))
            if sample_rate <= 0:
                sample_rate = 44100

            n_samples = max(1, int(sample_rate * duration_sec))
            t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
            tone = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
            fade = min(n_samples // 4, max(1, int(sample_rate * 0.015)))
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            tone[:fade] *= ramp
            tone[-fade:] *= ramp[::-1]

            channels = 2 if max_out >= 2 else 1
            if channels == 2:
                out = np.repeat(tone.reshape(-1, 1), 2, axis=1)
            else:
                out = tone.reshape(-1, 1)

            with sd.OutputStream(
                samplerate=sample_rate,
                device=device_spec,
                channels=channels,
                dtype="float32",
            ) as stream:
                stream.write(out)
            return None
        except Exception as exc:  # noqa: BLE001
            return str(exc)

    def abort(self) -> None:
        with self._abort_lock:
            events = list(self._active_abort_events)
        for event in events:
            event.set()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            executor = self._executor
            self._executor = None
            self._executor_workers = 0
        self.abort()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def prepare_audio(self, wav_bytes: bytes) -> tuple[np.ndarray, int]:
        audio, sample_rate = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        sample_rate_int = int(sample_rate)

        with self._lock:
            pre_silence_sec = self._pre_silence_sec
            post_silence_sec = self._post_silence_sec
            normalize_audio = self._normalize_audio
            output_gain = self._output_gain

        scale = output_gain
        if normalize_audio and audio.size > 0:
            peak = float(np.max(np.abs(audio)))
            if peak > 0.0:
                scale = output_gain / peak

        pre_samples = int(sample_rate_int * pre_silence_sec)
        post_samples = int(sample_rate_int * post_silence_sec)
        n_samples = int(audio.shape[0])

        if pre_samples > 0 or post_samples > 0:
            total_samples = pre_samples + n_samples + post_samples
            out_shape = (total_samples,) if audio.ndim == 1 else (total_samples, audio.shape[1])
            out = np.zeros(out_shape, dtype=np.float32)
            body = out[pre_samples : pre_samples + n_samples]
            if scale != 1.0:
                np.multiply(audio, np.float32(scale), out=body)
            else:
                body[...] = audio
        else:
            out = np.array(audio, dtype=np.float32, copy=True)
            body = out
            if scale != 1.0:
                body *= np.float32(scale)

        if output_gain != 1.0 and body.size > 0:
            np.clip(body, -1.0, 1.0, out=body)

        return out, sample_rate_int

    def play_wav_bytes(self, wav_bytes: bytes) -> tuple[float, list[str]]:
        audio, sample_rate = self.prepare_audio(wav_bytes)
        duration_sec = float(audio.shape[0]) / float(sample_rate) if sample_rate > 0 else 0.0
        return duration_sec, self.play_audio_array(audio, sample_rate)

    def _get_executor(self, needed_workers: int) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is not None and self._executor_workers >= needed_workers:
                return self._executor
            old_executor = self._executor
            workers = max(needed_workers, 2)
            self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="audio-play")
            self._executor_workers = workers
        if old_executor is not None:
            old_executor.shutdown(wait=False)
        return self._executor

    def _resolve_max_output_channels(self, device_name: str) -> int:
        with self._lock:
            cached = self._device_channels_cache.get(device_name)
        if cached is not None:
            return cached

        output_info = sd.query_devices(device_name, "output")
        max_out_channels = int(output_info["max_output_channels"])
        if max_out_channels < 1:
            raise RuntimeError("max_output_channels < 1")

        with self._lock:
            self._device_channels_cache[device_name] = max_out_channels
        return max_out_channels

    def _invalidate_device_cache(self, device_name: str) -> None:
        with self._lock:
            self._device_channels_cache.pop(device_name, None)

    def play_audio_array(self, audio: np.ndarray, sample_rate: int) -> list[str]:
        with self._lock:
            if self._closed:
                return []
            device_names = list(self._device_names)

        if not device_names:
            return ["audio.device_names is empty"]

        abort_event = threading.Event()
        with self._abort_lock:
            if self._closed:
                return []
            self._active_abort_events.add(abort_event)

        try:
            errors: list[str] = []
            resolved_devices: list[tuple[str, int]] = []
            for device_name in device_names:
                try:
                    max_out_channels = self._resolve_max_output_channels(device_name)
                    resolved_devices.append((device_name, max_out_channels))
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"device='{device_name}' error={exc}")

            if not resolved_devices or abort_event.is_set():
                return errors

            # Pre-convert channels once per unique output channel count so multi-device playback shares buffers.
            converted_by_channels: dict[int, np.ndarray] = {}
            playback_targets: list[tuple[str, np.ndarray, int]] = []
            for device_name, max_out_channels in resolved_devices:
                target_channels = self._resolve_target_channels(audio, max_out_channels)
                converted = converted_by_channels.get(target_channels)
                if converted is None:
                    converted = self._convert_channels(audio, max_out_channels)
                    converted_by_channels[target_channels] = converted
                playback_targets.append((device_name, converted, target_channels))

            chunk_frames = max(256, int(sample_rate * 0.04))
            error_lock = threading.Lock()

            def _play(device_name: str, audio_for_device: np.ndarray, channels: int) -> None:
                if abort_event.is_set():
                    return
                stream: sd.OutputStream | None = None
                aborted = False
                try:
                    stream = sd.OutputStream(
                        samplerate=sample_rate,
                        device=device_name,
                        channels=channels,
                        dtype="float32",
                    )
                    stream.start()
                    pos = 0
                    total_frames = int(audio_for_device.shape[0])
                    while pos < total_frames:
                        if abort_event.is_set():
                            aborted = True
                            break
                        end = min(pos + chunk_frames, total_frames)
                        stream.write(audio_for_device[pos:end])
                        pos = end
                    if abort_event.is_set():
                        aborted = True
                except Exception as exc:  # noqa: BLE001
                    if abort_event.is_set():
                        aborted = True
                        return
                    self._invalidate_device_cache(device_name)
                    with error_lock:
                        errors.append(f"device='{device_name}' error={exc}")
                finally:
                    if stream is not None:
                        try:
                            if aborted:
                                stream.abort()
                            else:
                                stream.stop()
                        except Exception:  # noqa: BLE001
                            pass
                        try:
                            stream.close()
                        except Exception:  # noqa: BLE001
                            pass

            if len(playback_targets) == 1:
                device_name, audio_for_device, channels = playback_targets[0]
                _play(device_name, audio_for_device, channels)
                return errors

            executor = self._get_executor(len(playback_targets))
            futures = [
                executor.submit(_play, device_name, audio_for_device, channels)
                for device_name, audio_for_device, channels in playback_targets
            ]
            for future in futures:
                future.result()

            return errors
        finally:
            with self._abort_lock:
                self._active_abort_events.discard(abort_event)

    @staticmethod
    def _resolve_target_channels(audio: np.ndarray, max_out_channels: int) -> int:
        if audio.ndim == 1:
            return 2 if max_out_channels >= 2 else 1
        in_channels = int(audio.shape[1])
        return min(in_channels, max_out_channels)

    @staticmethod
    def _make_silence(sample_rate: int, duration_sec: float, audio: np.ndarray) -> np.ndarray:
        silence_samples = int(sample_rate * duration_sec)
        if silence_samples <= 0:
            return np.zeros((0,), dtype="float32") if audio.ndim == 1 else np.zeros((0, audio.shape[1]), dtype="float32")
        if audio.ndim == 1:
            return np.zeros((silence_samples,), dtype="float32")
        return np.zeros((silence_samples, audio.shape[1]), dtype="float32")

    @staticmethod
    def _convert_channels(audio: np.ndarray, max_out_channels: int) -> np.ndarray:
        if audio.ndim == 1:
            mono = audio.reshape(-1, 1)
            if max_out_channels >= 2:
                return np.repeat(mono, 2, axis=1)
            return np.ascontiguousarray(mono)

        in_channels = int(audio.shape[1])
        if in_channels <= max_out_channels:
            return np.ascontiguousarray(audio)
        if max_out_channels == 1:
            return np.ascontiguousarray(audio.mean(axis=1, keepdims=True))
        return np.ascontiguousarray(audio[:, :max_out_channels])
