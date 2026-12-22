from __future__ import annotations

import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from queueing.speech_queue import SpeechJob, SpeechQueueWorker
from services.audio_input import UtteranceSegmenter, VADConfig, list_input_devices, resample_mono_float32
from services.audio_player import AudioPlayer
from services.chibi_asr_engine import ASRResult, ASRStreamResult, ChibiASREngine
from services.tts_service import PreparedSpeech
from services.voice_changer import (
    VoiceChangerService,
    VoiceChangerSettings,
    format_kana_for_tts,
    is_valid_transcript,
    select_speech_and_display_text,
)


def make_chunk(duration_sec: float, amplitude: float, sample_rate: int = 16000) -> np.ndarray:
    n = max(1, int(round(duration_sec * sample_rate)))
    return np.full(n, amplitude, dtype=np.float32)


class AudioInputAndVADTests(unittest.TestCase):
    def test_resample_mono_float32_48k_to_16k(self) -> None:
        stereo_48k = np.ones((4800, 2), dtype=np.float32) * 0.5
        mono_16k = resample_mono_float32(stereo_48k, 48000, 16000)
        self.assertEqual(mono_16k.ndim, 1)
        self.assertEqual(mono_16k.size, 1600)
        self.assertAlmostEqual(float(np.mean(mono_16k)), 0.5, places=4)

    def test_list_input_devices_flags_loopback_devices(self) -> None:
        fake_hostapis = [{"name": "MME"}]
        fake_devices = [
            {"name": "HyperX Mic", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 48000.0},
            {"name": "CABLE Output (VB-Audio Virtual", "hostapi": 0, "max_input_channels": 2, "default_samplerate": 44100.0},
            {"name": "Speaker Only", "hostapi": 0, "max_input_channels": 0, "default_samplerate": 48000.0},
        ]
        with (
            patch("services.audio_input.sd.query_hostapis", return_value=fake_hostapis),
            patch("services.audio_input.sd.query_devices", return_value=fake_devices),
        ):
            entries = list_input_devices()

        self.assertEqual(len(entries), 2)
        self.assertFalse(entries[0].is_loopback_like)
        self.assertTrue(entries[1].is_loopback_like)

    def test_vad_preroll_partial_and_finalization_with_gate(self) -> None:
        cfg = VADConfig(
            sample_rate=16000,
            start_threshold=0.05,
            stop_threshold=0.03,
            silence_sec=0.20,
            min_speech_sec=0.12,
            pre_roll_sec=0.08,
            stream_interval_sec=0.12,
        )
        seg = UtteranceSegmenter(cfg, trigger_mode="vad")

        ev = seg.feed(make_chunk(0.04, 0.2), gated=True)
        self.assertFalse(ev.speech_started)
        self.assertFalse(ev.is_speaking)

        seg.feed(make_chunk(0.04, 0.005), gated=False)
        seg.feed(make_chunk(0.04, 0.005), gated=False)

        ev1 = seg.feed(make_chunk(0.04, 0.2), gated=False)
        self.assertTrue(ev1.speech_started)
        self.assertTrue(ev1.is_speaking)

        partials = []
        for _ in range(4):
            ev = seg.feed(make_chunk(0.04, 0.2), gated=False)
            if ev.partial_audio is not None:
                partials.append(ev.partial_audio)
        self.assertGreaterEqual(len(partials), 1)

        finalized = None
        for _ in range(6):
            ev = seg.feed(make_chunk(0.04, 0.001), gated=False)
            if ev.speech_ended:
                finalized = ev.finalized_audio
                break
        self.assertIsNotNone(finalized)
        self.assertGreaterEqual(finalized.size, int(0.28 * 16000))

    def test_ptt_mode_immediate_finalize_and_rejects_clicks_or_silence(self) -> None:
        cfg = VADConfig(sample_rate=16000, min_speech_sec=0.12, pre_roll_sec=0.20, start_threshold=0.025, stop_threshold=0.015)
        seg = UtteranceSegmenter(cfg, trigger_mode="ptt")

        seg.feed(make_chunk(0.16, 0.2))
        seg.set_ptt_active(True)
        seg.feed(make_chunk(0.04, 0.05))
        ev_click = seg.set_ptt_active(False)
        self.assertIsNotNone(ev_click)
        self.assertIsNone(ev_click.finalized_audio)

        seg.set_ptt_active(True)
        seg.feed(make_chunk(0.20, 0.0005))
        ev_silent = seg.set_ptt_active(False)
        self.assertIsNotNone(ev_silent)
        self.assertIsNone(ev_silent.finalized_audio)

        ev_start = seg.set_ptt_active(True)
        self.assertIsNotNone(ev_start)
        self.assertTrue(ev_start.speech_started)
        seg.feed(make_chunk(0.20, 0.015))
        ev_end = seg.set_ptt_active(False)
        self.assertIsNotNone(ev_end)
        self.assertIsNotNone(ev_end.finalized_audio)


class ChibiASREngineTests(unittest.TestCase):
    def test_in_process_asr_engine_lazy_load_and_resample(self) -> None:
        loaded_paths: list[Path] = []
        rec_inputs: list[int] = []

        class FakeRecognizer:
            class config:
                class audio:
                    sample_rate = 16000

            def recognize(self, arr: np.ndarray):
                rec_inputs.append(arr.size)
                return ASRResult(text="こんにちは", kana="コンニチワ", ctc="こんにちは", frames=12)

            def stream(self, arr: np.ndarray):
                return ASRStreamResult(ctc="こんに", kana="コンニ", frames=6)

        def fake_loader(path: Path, _device: str):
            loaded_paths.append(path)
            return FakeRecognizer()

        engine = ChibiASREngine("models/chibi-asr", loader=fake_loader)
        self.assertFalse(engine.is_loaded)

        res = engine.recognize(np.ones(4800, dtype=np.float32) * 0.2, sample_rate=48000)
        self.assertTrue(engine.is_loaded)
        self.assertEqual(len(loaded_paths), 1)
        self.assertEqual(rec_inputs[-1], 1600)
        self.assertEqual(res.text, "こんにちは")
        self.assertEqual(res.kana, "コンニチワ")

        sres = engine.stream(np.ones(1600, dtype=np.float32) * 0.2, sample_rate=16000)
        self.assertEqual(sres.ctc, "こんに")
        engine.close()


class VoiceChangerTests(unittest.TestCase):
    def test_kana_formatting_filtering_and_source_selection(self) -> None:
        self.assertEqual(format_kana_for_tts("コンニチワ_ゲンキデス？"), "コンニチワ、ゲンキデス？")
        self.assertFalse(is_valid_transcript("。", "", 0.5))
        self.assertFalse(is_valid_transcript("あ", "ア", 0.15))
        self.assertTrue(is_valid_transcript("あ", "ア", 0.45))

        res = ASRResult(text="今日は晴れ", kana="キョーワ_ハレ", audio_sec=1.2)
        self.assertEqual(select_speech_and_display_text(res, tts_text_source="text"), ("今日は晴れ", "今日は晴れ"))
        self.assertEqual(select_speech_and_display_text(res, tts_text_source="kana"), ("キョーワ、ハレ", "今日は晴れ"))

    def test_voice_changer_auto_and_draft_dispatch_and_playback_gate(self) -> None:
        class FakeASREngine:
            def __init__(self) -> None:
                self.model_dir = Path("models/chibi-asr")
                self.device = "cpu"

            def ensure_loaded(self) -> None:
                pass

            def health_check(self) -> bool:
                return True

            def recognize(self, _samples, sample_rate: int = 16000) -> ASRResult:
                return ASRResult(text="テスト発話", kana="テスト_ハツワ", audio_sec=0.8, elapsed_ms=42.0)

            def stream(self, _samples, sample_rate: int = 16000) -> ASRStreamResult:
                return ASRStreamResult(ctc="テスト", frames=5)

            def close(self) -> None:
                pass

        submitted: list[tuple[str, str]] = []
        drafted: list[tuple[str, str]] = []

        settings = VoiceChangerSettings(
            enabled=True,
            mode="auto",
            tts_text_source="kana",
            pause_during_playback=True,
            playback_release_cooldown_sec=0.1,
        )
        vc = VoiceChangerService(
            settings,
            asr_engine=FakeASREngine(),  # type: ignore[arg-type]
            on_final_submit=lambda sp, disp, _res: submitted.append((sp, disp)),
            on_final_draft=lambda sp, disp, _res: drafted.append((sp, disp)),
        )

        vc.set_playback_active(True)
        self.assertTrue(vc.is_input_gated())
        vc.set_playback_active(False)
        self.assertTrue(vc.is_input_gated())
        time.sleep(0.12)
        self.assertFalse(vc.is_input_gated())

        vc._dispatch_final_result(ASRResult(text="今日は晴れ", kana="キョーワ_ハレ", audio_sec=1.0))
        self.assertEqual(submitted, [("キョーワ、ハレ", "今日は晴れ")])
        self.assertEqual(drafted, [])

        vc.update_settings(VoiceChangerSettings(enabled=True, mode="draft"))
        vc._dispatch_final_result(ASRResult(text="下書きテスト", kana="シタガキテスト", audio_sec=1.0))
        self.assertEqual(drafted, [("下書きテスト", "下書きテスト")])
        vc.close()

    def test_speech_queue_separates_tts_text_from_osc_display_text(self) -> None:
        prepared_texts: list[str] = []
        played_calls: list[tuple[str, str | None]] = []
        playback_states: list[bool] = []
        done = threading.Event()

        class FakeTTSService:
            def prepare_speech(self, text: str, *, tts_enabled: bool, options=None):
                prepared_texts.append(text)
                return PreparedSpeech(audio=np.zeros(160, dtype=np.float32), sample_rate=16000, duration_sec=0.01)

            def play_prepared(self, text: str, prepared, *, send_osc, tts_enabled, display_text=None):
                played_calls.append((text, display_text))
                done.set()
                return {"audio_duration_sec": 0.01, "audio_errors": []}

            def abort_playback(self) -> None:
                pass

        worker = SpeechQueueWorker(
            FakeTTSService(),  # type: ignore[arg-type]
            on_playback_active=lambda active: playback_states.append(active),
        )
        worker.start()
        try:
            worker.enqueue(SpeechJob(text="キョーワ、ハレ", display_text="今日は晴れ"))
            self.assertTrue(done.wait(timeout=2.0))
            time.sleep(0.05)
        finally:
            worker.stop()

        self.assertEqual(prepared_texts, ["キョーワ、ハレ"])
        self.assertEqual(played_calls, [("キョーワ、ハレ", "今日は晴れ")])
        self.assertIn(True, playback_states)
        self.assertIn(False, playback_states)


if __name__ == "__main__":
    unittest.main()
