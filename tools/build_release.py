from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT / "build" / "ToraSpeech.spec"
WORK_DIR = ROOT / "build" / "work"
DIST_DIR = ROOT / "dist"
PACKAGE_DIR = DIST_DIR / "ToraSpeech"


def _copy_external_assets(target_dir: Path, *, include_models: bool) -> None:
    # Copy external user-editable config & assets alongside ToraSpeech.exe
    cfg_dst = target_dir / "config"
    cfg_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "config" / "app_settings.example.json", cfg_dst / "app_settings.example.json")
    shutil.copy2(ROOT / "config" / "preset_messages.csv", cfg_dst / "preset_messages.csv")

    assets_dst = target_dir / "assets"
    assets_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "assets" / "icon.ico", assets_dst / "icon.ico")

    for doc_name in ("README.md", "LICENSE", "NOTICE"):
        src = ROOT / doc_name
        if src.is_file():
            shutil.copy2(src, target_dir / doc_name)

    if include_models:
        models_src = ROOT / "models"
        models_dst = target_dir / "models"
        if models_dst.exists():
            shutil.rmtree(models_dst)
        shutil.copytree(
            models_src,
            models_dst,
            ignore=shutil.ignore_patterns(".cache", "*.part", ".gitkeep"),
        )
    else:
        (target_dir / "models" / "tts").mkdir(parents=True, exist_ok=True)
        (target_dir / "models" / "chibi-yomi").mkdir(parents=True, exist_ok=True)
        (target_dir / "models" / "chibi-asr").mkdir(parents=True, exist_ok=True)


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def _create_zip(source_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                arcname = Path(source_dir.name) / file_path.relative_to(source_dir)
                zf.write(file_path, arcname.as_posix())


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ToraSpeech --onedir exe and BOOTH distribution ZIP")
    parser.add_argument("--version", default="0.1.0", help="Release version tag for ZIP filename")
    parser.add_argument("--no-models", action="store_true", help="Do not bundle models/ into dist package")
    parser.add_argument("--no-zip", action="store_true", help="Skip creating the ZIP archive")
    parser.add_argument("--skip-self-test", action="store_true", help="Skip running exe TTS/ASR self-test before zipping")
    args = parser.parse_args()

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--workpath",
        str(WORK_DIR),
        "--distpath",
        str(DIST_DIR),
        str(SPEC_PATH),
    ]
    print(f"[INFO] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        print(f"[ERROR] PyInstaller failed with exit code {proc.returncode}", file=sys.stderr)
        return proc.returncode

    _copy_external_assets(PACKAGE_DIR, include_models=not args.no_models)
    raw_mb = _dir_size_mb(PACKAGE_DIR)
    print(f"[INFO] Built folder: {PACKAGE_DIR} ({raw_mb:.1f} MB uncompressed)", flush=True)

    if not args.skip_self_test and not args.no_models:
        report_path = WORK_DIR / "exe_self_test.json"
        if report_path.exists():
            report_path.unlink()
        exe_path = PACKAGE_DIR / "ToraSpeech.exe"
        print(f"[INFO] Running frozen exe self-test: {exe_path} ...", flush=True)
        test_proc = subprocess.run(
            [
                str(exe_path),
                "--config",
                str(PACKAGE_DIR / "config" / "app_settings.example.json"),
                "--self-test",
                str(report_path),
            ],
            cwd=str(PACKAGE_DIR),
            check=False,
        )
        if report_path.is_file():
            print(report_path.read_text(encoding="utf-8").strip(), flush=True)
        if test_proc.returncode != 0:
            print(f"[ERROR] Self-test failed with exit code {test_proc.returncode}", file=sys.stderr)
            return test_proc.returncode

    if not args.no_zip:
        zip_name = f"ToraSpeech-v{args.version}-win64.zip"
        zip_path = DIST_DIR / zip_name
        print(f"[INFO] Creating ZIP archive: {zip_path} ...", flush=True)
        _create_zip(PACKAGE_DIR, zip_path)
        zip_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"[INFO] Created ZIP: {zip_path} ({zip_mb:.1f} MB)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
