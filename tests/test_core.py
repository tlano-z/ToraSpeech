from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import app_main
from queueing.speech_queue import SpeechJob, SpeechQueueWorker
from services.audio_player import AudioPlayer
from services.chibi_tts_engine import ChibiTTSEngine
from services.model_manager import discover_tts_models, resolve_tts_selection
from services.tts_service import TTSService


def make_wav_bytes(duration_sec: float = 0.05, sample_rate: int = 24000, amplitude: float = 0.25) -> bytes:
    n_samples = max(1, int(sample_rate * duration_sec))
    data = np.full(n_samples, amplitude, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, data, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _create_dummy_tts_model(root: Path, folder_name: str, voices: list[str], name: str | None = None) -> Path:
    mdir = root / folder_name
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "model.safetensors").write_bytes(b"dummy")
    (mdir / "config.json").write_text(
        json.dumps(
            {
                "name": name or folder_name,
                "voices": voices,
                "sample_rate": 24000,
                "license": "Apache-2.0",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return mdir


class FakeOSCService:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []
        self.closed = False

    def send_chatbox_message(self, text: str) -> None:
        self.events.append(("chatbox", text))

    def close(self) -> None:
        self.closed = True


class ModelDiscoveryAndEngineTests(unittest.TestCase):
    def test_discover_tts_models_prioritizes_torano_and_finds_user_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_dummy_tts_model(root, "alpha-voice", ["alice"])
            _create_dummy_tts_model(root, "chibi-tts-torano", ["yamato", "mio", "torano"], name="chibi-tts-small+torano")
            # Invalid folder (missing model.safetensors) should be ignored
            (root / "broken").mkdir()
            (root / "broken" / "config.json").write_text('{"voices":["x"]}', encoding="utf-8")

            models = discover_tts_models(root)
            self.assertEqual([m.model_id for m in models], ["chibi-tts-torano", "alpha-voice"])

            sel_model, sel_voice = resolve_tts_selection(models)
            self.assertIsNotNone(sel_model)
            self.assertEqual(sel_model.model_id, "chibi-tts-torano")
            self.assertEqual(sel_voice, "torano")

            sel_model2, sel_voice2 = resolve_tts_selection(models, preferred_model="alpha-voice", preferred_voice="torano")
            self.assertIsNotNone(sel_model2)
            self.assertEqual(sel_model2.model_id, "alpha-voice")
            self.assertEqual(sel_voice2, "alice")

    def test_chibi_tts_engine_loads_once_per_model_and_switches_dynamically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tts_root = tmp_path / "tts"
            yomi_dir = tmp_path / "yomi"
            yomi_dir.mkdir()
            _create_dummy_tts_model(tts_root, "chibi-tts-torano", ["yamato", "mio", "torano"])
            _create_dummy_tts_model(tts_root, "custom-pack", ["kuro"])

            yomi_loads: list[Path] = []
            model_loads: list[Path] = []
            speak_calls: list[dict] = []

            def fake_yomi_loader(ydir: Path, _words: Path, _dev: str) -> object:
                yomi_loads.append(ydir)
                return object()

            def fake_model_loader(mdir: Path, _dev: str) -> object:
                model_loads.append(mdir)
                return {"dir": mdir.name}

            def fake_speak(model, _yomi, text: str, voice: str, **kwargs):
                speak_calls.append({"model": model["dir"], "text": text, "voice": voice, **kwargs})
                return np.full(240, 0.2, dtype=np.float32), []

            cfg = {
                "tts": {
                    "models_dir": str(tts_root),
                    "yomi_dir": str(yomi_dir),
                    "model": "chibi-tts-torano",
                    "voice": "torano",
                    "speed": 1.0,
                    "pitch_shift": 0.0,
                    "pitch_range": 1.0,
                    "seed": 0,
                }
            }
            engine = ChibiTTSEngine(
                cfg,
                model_loader=fake_model_loader,
                yomi_loader=fake_yomi_loader,
                speaker_fn=fake_speak,
            )

            wav1 = engine.synthesize("こんにちは", options={"speed": 1.2})
            self.assertTrue(wav1.startswith(b"RIFF"))
            self.assertEqual(len(yomi_loads), 1)
            self.assertEqual(len(model_loads), 1)
            self.assertEqual(speak_calls[-1]["voice"], "torano")
            self.assertAlmostEqual(speak_calls[-1]["speed"], 1.2)

            # Switching voice within same model does not reload weights
            _ = engine.synthesize("テスト", options={"voice": "mio"})
            self.assertEqual(len(model_loads), 1)
            self.assertEqual(speak_calls[-1]["voice"], "mio")

            # Switching to a user-added model reloads only the TTS checkpoint, reusing yomi
            cfg["tts"]["model"] = "custom-pack"
            cfg["tts"]["voice"] = "kuro"
            engine.update_config(cfg)
            _ = engine.synthesize("別モデル")
            self.assertEqual(len(yomi_loads), 1)
            self.assertEqual(len(model_loads), 2)
            self.assertEqual(speak_calls[-1]["model"], "custom-pack")
            self.assertEqual(speak_calls[-1]["voice"], "kuro")


class AudioPlayerTests(unittest.TestCase):
    def test_prepare_audio_device_cache_and_shared_channel_conversion(self) -> None:
        wav_bytes = make_wav_bytes(duration_sec=0.05, sample_rate=16000, amplitude=0.25)
        player = AudioPlayer(
            device_names=["DevA, MME", "DevB, MME"],
            pre_silence_sec=0.05,
            post_silence_sec=0.05,
            normalize_audio=True,
            output_gain=0.5,
        )
        audio, sr = player.prepare_audio(wav_bytes)
        self.assertEqual(sr, 16000)
        self.assertEqual(audio.shape[0], int(16000 * 0.15))
        self.assertAlmostEqual(float(np.max(np.abs(audio))), 0.5, places=4)

        written_by_device: dict[str, list[np.ndarray]] = {}
        query_count = 0

        class FakeOutputStream:
            def __init__(self, samplerate, device, channels, dtype) -> None:
                self.device = device
                self.channels = channels
                written_by_device.setdefault(device, [])

            def start(self) -> None:
                pass

            def write(self, data: np.ndarray) -> None:
                written_by_device[self.device].append(data)

            def stop(self) -> None:
                pass

            def abort(self) -> None:
                pass

            def close(self) -> None:
                pass

        def fake_query_devices(name=None, kind=None):
            nonlocal query_count
            query_count += 1
            return {"max_output_channels": 2}

        with (
            patch("services.audio_player.sd.query_devices", side_effect=fake_query_devices),
            patch("services.audio_player.sd.OutputStream", FakeOutputStream),
        ):
            errors1 = player.play_audio_array(audio, sr)
            errors2 = player.play_audio_array(audio, sr)

        self.assertEqual(errors1, [])
        self.assertEqual(errors2, [])
        self.assertEqual(query_count, 2)
        self.assertEqual(sum(chunk.shape[0] for chunk in written_by_device["DevA, MME"]), audio.shape[0] * 2)
        self.assertEqual(sum(chunk.shape[0] for chunk in written_by_device["DevB, MME"]), audio.shape[0] * 2)
        player.close()

    def test_abort_calls_stream_abort_from_owner_thread_only(self) -> None:
        wav_bytes = make_wav_bytes(duration_sec=0.4, sample_rate=16000, amplitude=0.25)
        player = AudioPlayer(device_names=["DevA, MME"], pre_silence_sec=0.0, post_silence_sec=0.0)
        audio, sr = player.prepare_audio(wav_bytes)

        started = threading.Event()
        events: list[tuple[str, int]] = []
        owner_tid: list[int] = []

        class BlockingStream:
            def __init__(self, samplerate, device, channels, dtype) -> None:
                owner_tid.append(threading.get_ident())

            def start(self) -> None:
                started.set()

            def write(self, data: np.ndarray) -> None:
                time.sleep(0.03)

            def abort(self) -> None:
                events.append(("abort", threading.get_ident()))

            def stop(self) -> None:
                events.append(("stop", threading.get_ident()))

            def close(self) -> None:
                events.append(("close", threading.get_ident()))

        with (
            patch("services.audio_player.sd.query_devices", return_value={"max_output_channels": 2}),
            patch("services.audio_player.sd.OutputStream", BlockingStream),
        ):
            play_thread = threading.Thread(target=player.play_audio_array, args=(audio, sr))
            play_thread.start()
            self.assertTrue(started.wait(timeout=1.0))
            time.sleep(0.04)
            player.abort()
            play_thread.join(timeout=2.0)

        self.assertFalse(play_thread.is_alive())
        self.assertEqual([name for name, _ in events], ["abort", "close"])
        self.assertEqual(events[0][1], owner_tid[0])
        self.assertEqual(events[1][1], owner_tid[0])
        player.close()


class TTSServiceAndQueueTests(unittest.TestCase):
    def test_lru_cache_warmup_and_pipeline_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tts_root = tmp_path / "tts"
            yomi_dir = tmp_path / "yomi"
            yomi_dir.mkdir()
            _create_dummy_tts_model(tts_root, "chibi-tts-torano", ["yamato", "mio", "torano"])

            synth_calls: list[tuple[str, str]] = []

            def fake_speak(_model, _yomi, text: str, voice: str, **_kwargs):
                synth_calls.append((text, voice))
                return np.full(480, 0.2, dtype=np.float32), []

            cfg = {
                "tts": {
                    "models_dir": str(tts_root),
                    "yomi_dir": str(yomi_dir),
                    "model": "chibi-tts-torano",
                    "voice": "torano",
                    "cache_enabled": True,
                    "cache_max_entries": 2,
                    "warmup_on_connect": True,
                }
            }
            engine = ChibiTTSEngine(
                cfg,
                model_loader=lambda _p, _d: object(),
                yomi_loader=lambda _y, _w, _d: object(),
                speaker_fn=fake_speak,
            )
            osc = FakeOSCService()
            player = AudioPlayer(device_names=["DevA"], pre_silence_sec=0.0, post_silence_sec=0.0)
            service = TTSService(config=cfg, engine=engine, audio_player=player, osc_service=osc)

            self.assertTrue(service.warmup())
            self.assertFalse(service.warmup())

            _ = service.synthesize("こんにちは")
            _ = service.synthesize("こんにちは")  # cache hit
            self.assertEqual(len([t for t, _ in synth_calls if t == "こんにちは"]), 1)

            # Different voice must not collide in cache
            _ = service.synthesize("こんにちは", options={"voice": "mio"})
            self.assertEqual(len([t for t, _ in synth_calls if t == "こんにちは"]), 2)

            # Pipeline queue ordering
            played: list[str] = []
            done = threading.Event()

            def fake_play_array(_audio, _sr):
                played.append("ok")
                if len(played) == 2:
                    done.set()
                return []

            with patch.object(player, "play_audio_array", side_effect=fake_play_array):
                worker = SpeechQueueWorker(service)
                worker.start()
                try:
                    worker.enqueue(SpeechJob(text="一", send_osc=True, tts_enabled=True))
                    worker.enqueue(SpeechJob(text="二", send_osc=True, tts_enabled=True))
                    self.assertTrue(done.wait(timeout=3.0))
                finally:
                    worker.stop()

            chatboxes = [val for kind, val in osc.events if kind == "chatbox"]
            self.assertEqual(chatboxes, ["一", "二"])
            service.close()


class ConfigTests(unittest.TestCase):
    def test_example_config_is_valid_and_loadable(self) -> None:
        example = Path(__file__).resolve().parent.parent / "config" / "app_settings.example.json"
        cfg = app_main.load_config(example)
        self.assertEqual(cfg["tts"]["model"], "chibi-tts-torano")
        self.assertEqual(cfg["tts"]["voice"], "torano")
        self.assertEqual(cfg["ui"]["window_title"], "ToraSpeech")
        self.assertNotIn("sbv2", cfg)


if __name__ == "__main__":
    unittest.main()
