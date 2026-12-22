from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.model_manager import discover_tts_models, ensure_hf_model  # noqa: E402
from services.paths import get_models_dir  # noqa: E402


def _print_progress(filename: str, downloaded: int, total: int) -> None:
    if total > 0:
        pct = (downloaded / total) * 100.0
        mb_done = downloaded / (1024 * 1024)
        mb_total = total / (1024 * 1024)
        print(f"\r  {filename}: {mb_done:.1f} / {mb_total:.1f} MB ({pct:5.1f}%)", end="", flush=True)
        if downloaded >= total:
            print("", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download required chibi models from Hugging Face")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    parser.add_argument("--skip-asr", action="store_true", help="Skip chibi-asr download")
    parser.add_argument("--skip-official-tts", action="store_true", help="Skip official simulacra-inc/chibi-tts download")
    args = parser.parse_args()

    models_dir = get_models_dir()
    print(f"[INFO] Models directory: {models_dir}")

    ensure_hf_model(
        "chibi-yomi",
        models_dir / "chibi-yomi",
        force=args.force,
        on_log=print,
        on_progress=_print_progress,
    )

    ensure_hf_model(
        "chibi-tts-torano",
        models_dir / "tts" / "chibi-tts-torano",
        force=args.force,
        on_log=print,
        on_progress=_print_progress,
    )

    if not args.skip_official_tts:
        ensure_hf_model(
            "chibi-tts",
            models_dir / "tts" / "chibi-tts",
            force=args.force,
            on_log=print,
            on_progress=_print_progress,
        )

    if not args.skip_asr:
        ensure_hf_model(
            "chibi-asr",
            models_dir / "chibi-asr",
            force=args.force,
            on_log=print,
            on_progress=_print_progress,
        )

    existing_tts = discover_tts_models(models_dir / "tts")
    print(f"[INFO] 検出済み TTS モデル: {[m.model_id for m in existing_tts]}")
    print("[INFO] モデルの確認・ダウンロードが完了しました。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
