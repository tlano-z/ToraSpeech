from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

import wx

from services.audio_player import AudioPlayer
from services.chibi_tts_engine import ChibiTTSEngine
from services.osc_service import OSCService
from services.paths import get_config_dir
from services.tts_service import TTSService
from ui.chat_to_speech_frame import ChatToSpeechFrame


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ToraSpeech desktop app (VRChat TTS & Voice Input)")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to settings JSON file (default: config/app_settings.json).",
    )
    parser.add_argument(
        "--self-test",
        default=None,
        metavar="REPORT_JSON",
        help="Run headless TTS/ASR smoke test, write JSON report to the given path, and exit.",
    )
    return parser.parse_args(argv)


def load_config(config_path: str | Path | None = None) -> dict:
    if config_path is not None:
        path = Path(config_path).expanduser().resolve()
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    config_dir = get_config_dir()
    resolved_path = config_dir / "app_settings.json"
    if not resolved_path.exists():
        example_path = config_dir / "app_settings.example.json"
        if example_path.exists():
            try:
                config_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(example_path, resolved_path)
                print(f"[INFO] Created {resolved_path} from {example_path.name}")
            except OSError as exc:
                print(
                    f"[WARN] Could not create {resolved_path}: {exc}. Loading {example_path.name} instead.",
                    file=sys.stderr,
                )
                with example_path.open("r", encoding="utf-8") as handle:
                    return json.load(handle)
        else:
            print(
                f"[ERROR] Config file not found: {resolved_path}",
                file=sys.stderr,
            )
            raise SystemExit(1)
    with resolved_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_tts_service(config: dict) -> TTSService:
    engine = ChibiTTSEngine(config)
    audio_cfg = config.get("audio", {})
    audio_player = AudioPlayer(
        device_names=audio_cfg.get("device_names", []),
        pre_silence_sec=float(audio_cfg.get("pre_silence_sec", 0.1)),
        post_silence_sec=float(audio_cfg.get("post_silence_sec", 0.1)),
        normalize_audio=bool(audio_cfg.get("normalize_audio", True)),
        output_gain=float(audio_cfg.get("output_gain", 1.0)),
    )
    osc_service = OSCService(config.get("osc", {}))
    return TTSService(
        config=config,
        engine=engine,
        audio_player=audio_player,
        osc_service=osc_service,
    )


def run_self_test(config: dict, report_path: str | Path) -> int:
    import io
    import time
    import traceback
    import soundfile as sf
    from services.chibi_asr_engine import ChibiASREngine

    report: dict = {"ok": False}
    try:
        tts_engine = ChibiTTSEngine(config)
        models = tts_engine.list_models()
        report["models"] = [{"id": m.model_id, "voices": list(m.voices)} for m in models]

        t0 = time.perf_counter()
        tts_engine.ensure_loaded()
        wav = tts_engine.synthesize("こんにちは、今日はいい天気ですね。")
        report["tts_elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        report["tts_wav_bytes"] = len(wav)

        samples, sr = sf.read(io.BytesIO(wav), dtype="float32")
        asr_cfg = config.get("asr", {})
        asr_engine = ChibiASREngine(
            model_dir=str(asr_cfg.get("model_dir") or "models/chibi-asr"),
            device=str(asr_cfg.get("device") or "cpu"),
        )
        t1 = time.perf_counter()
        res = asr_engine.recognize(samples, sample_rate=int(sr))
        report["asr_elapsed_ms"] = round((time.perf_counter() - t1) * 1000.0, 1)
        report["asr_text"] = res.text
        report["asr_kana"] = res.kana
        report["ok"] = bool(len(wav) > 1000 and res.text)
        tts_engine.close()
        asr_engine.close()
    except Exception as exc:  # noqa: BLE001
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()

    out_path = Path(report_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report.get("ok") else 1


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    if args.self_test:
        raise SystemExit(run_self_test(config, args.self_test))

    tts_service = build_tts_service(config)

    app = wx.App()
    config_path = Path(args.config).expanduser().resolve() if args.config else None
    _frame = ChatToSpeechFrame(
        config=config,
        tts_service=tts_service,
        config_path=config_path,
    )
    app.MainLoop()


if __name__ == "__main__":
    main()
