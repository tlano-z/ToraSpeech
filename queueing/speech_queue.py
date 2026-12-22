from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Callable

from services.tts_service import PreparedSpeech, TTSService


@dataclass
class SpeechJob:
    text: str
    send_osc: bool = True
    tts_enabled: bool = True
    tts_options: dict | None = None
    display_text: str | None = None


@dataclass
class _QueuedJob:
    job: SpeechJob
    generation: int


@dataclass
class _PreparedQueueItem:
    job: SpeechJob
    generation: int
    prepared: PreparedSpeech | None = None
    error: str | None = None


class SpeechQueueWorker:
    def __init__(
        self,
        tts_service: TTSService,
        *,
        on_status: Callable[[str], None] | None = None,
        on_queue_size: Callable[[int], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_playback_active: Callable[[bool], None] | None = None,
        prefetch_size: int = 2,
    ) -> None:
        self.tts_service = tts_service
        self.on_status = on_status
        self.on_queue_size = on_queue_size
        self.on_error = on_error
        self.on_playback_active = on_playback_active

        self._input_queue: queue.Queue[_QueuedJob | None] = queue.Queue()
        self._prepared_queue: queue.Queue[_PreparedQueueItem | None] = queue.Queue(
            maxsize=max(1, int(prefetch_size))
        )
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._generation = 0
        self._pending_count = 0
        self._synth_active = False
        self._play_active = False
        self._last_status: str | None = None

        self._synth_thread: threading.Thread | None = None
        self._play_thread: threading.Thread | None = None

    def start(self) -> None:
        if (
            self._synth_thread is not None
            and self._synth_thread.is_alive()
            and self._play_thread is not None
            and self._play_thread.is_alive()
        ):
            return
        self._stop_event.clear()
        self._synth_thread = threading.Thread(
            target=self._synth_loop,
            name="speech-synth-worker",
            daemon=True,
        )
        self._play_thread = threading.Thread(
            target=self._play_loop,
            name="speech-play-worker",
            daemon=True,
        )
        self._synth_thread.start()
        self._play_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._state_lock:
            self._generation += 1
        self.tts_service.abort_playback()

        self._drain_queue(self._input_queue)
        self._input_queue.put(None)
        self._drain_queue(self._prepared_queue)
        try:
            self._prepared_queue.put_nowait(None)
        except queue.Full:
            pass

        if self._play_thread is not None:
            self._play_thread.join(timeout=2.0)
        if self._synth_thread is not None:
            self._synth_thread.join(timeout=2.0)

        with self._state_lock:
            was_play_active = self._play_active
            self._pending_count = 0
            self._synth_active = False
            self._play_active = False
        if was_play_active and self.on_playback_active is not None:
            self.on_playback_active(False)

    def cancel_all(self) -> None:
        """Abort current playback and clear all queued speech jobs without stopping workers."""
        with self._state_lock:
            self._generation += 1
            self._pending_count = 0
        self._drain_queue(self._input_queue)
        self._drain_queue(self._prepared_queue)
        self.tts_service.abort_playback()
        self._emit_queue_size(0)
        self._update_status(synth_active=False, play_active=False)

    def enqueue(self, job: SpeechJob) -> None:
        if self._stop_event.is_set():
            return
        with self._state_lock:
            generation = self._generation
            self._pending_count += 1
            pending = self._pending_count
        self._input_queue.put(_QueuedJob(job=job, generation=generation))
        self._emit_queue_size(pending)

    def queue_size(self) -> int:
        with self._state_lock:
            return self._pending_count

    def _is_current_generation(self, generation: int) -> bool:
        with self._state_lock:
            return generation == self._generation

    @staticmethod
    def _drain_queue(target_queue: queue.Queue) -> None:
        while True:
            try:
                target_queue.get_nowait()
                target_queue.task_done()
            except queue.Empty:
                break

    def _emit_queue_size(self, size: int) -> None:
        if self.on_queue_size is not None and not self._stop_event.is_set():
            self.on_queue_size(size)

    def _emit_error(self, message: str) -> None:
        if self.on_error is not None and not self._stop_event.is_set():
            self.on_error(message)

    def _update_status(self, *, synth_active: bool | None = None, play_active: bool | None = None) -> None:
        status_to_emit: str | None = None
        play_state_to_emit: bool | None = None
        with self._state_lock:
            if synth_active is not None:
                self._synth_active = synth_active
            if play_active is not None:
                if play_active != self._play_active:
                    play_state_to_emit = play_active
                self._play_active = play_active

            if self._play_active:
                status = "再生中"
            elif self._synth_active:
                status = "合成中"
            else:
                status = "待機中"

            if status != self._last_status:
                self._last_status = status
                status_to_emit = status

        if play_state_to_emit is not None and self.on_playback_active is not None:
            self.on_playback_active(play_state_to_emit)
        if status_to_emit is not None and self.on_status is not None and not self._stop_event.is_set():
            self.on_status(status_to_emit)

    def _put_prepared(self, item: _PreparedQueueItem) -> bool:
        while not self._stop_event.is_set():
            if not self._is_current_generation(item.generation):
                return True
            try:
                self._prepared_queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _synth_loop(self) -> None:
        while not self._stop_event.is_set():
            queued = self._input_queue.get()
            if queued is None:
                self._input_queue.task_done()
                break

            try:
                if self._stop_event.is_set() or not self._is_current_generation(queued.generation):
                    continue

                if queued.job.tts_enabled:
                    self._update_status(synth_active=True)

                prepared = self.tts_service.prepare_speech(
                    queued.job.text,
                    tts_enabled=queued.job.tts_enabled,
                    options=queued.job.tts_options,
                )
                item = _PreparedQueueItem(
                    job=queued.job,
                    generation=queued.generation,
                    prepared=prepared,
                )
            except Exception as exc:  # noqa: BLE001
                item = _PreparedQueueItem(
                    job=queued.job,
                    generation=queued.generation,
                    error=str(exc),
                )
            finally:
                self._update_status(synth_active=False)
                self._input_queue.task_done()

            if not self._is_current_generation(queued.generation):
                continue
            if not self._put_prepared(item):
                break

        try:
            self._prepared_queue.put(None, timeout=0.1)
        except queue.Full:
            pass

    def _play_loop(self) -> None:
        while not self._stop_event.is_set():
            item = self._prepared_queue.get()
            if item is None:
                self._prepared_queue.task_done()
                break

            with self._state_lock:
                is_current = item.generation == self._generation
                if is_current:
                    self._pending_count = max(0, self._pending_count - 1)
                pending = self._pending_count

            if not is_current or self._stop_event.is_set():
                self._prepared_queue.task_done()
                continue

            self._emit_queue_size(pending)

            try:
                if item.error is not None:
                    self._emit_error(item.error)
                    continue

                self._update_status(play_active=True)
                result = self.tts_service.play_prepared(
                    item.job.text,
                    item.prepared,
                    send_osc=item.job.send_osc,
                    tts_enabled=item.job.tts_enabled,
                    display_text=item.job.display_text,
                )
                if not self._is_current_generation(item.generation):
                    continue
                for error in result.get("audio_errors", []):
                    self._emit_error(error)
                for error in result.get("osc_errors", []):
                    self._emit_error(error)
            except Exception as exc:  # noqa: BLE001
                if self._is_current_generation(item.generation):
                    self._emit_error(str(exc))
            finally:
                self._update_status(play_active=False)
                self._prepared_queue.task_done()
