# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir spec for ToraSpeech (stripped CPU PyTorch build)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).resolve().parent

hiddenimports = [
    "chibi_tts",
    "chibi_tts.audio",
    "chibi_tts.config",
    "chibi_tts.infer",
    "chibi_tts.model",
    "chibi_tts.text",
    "chibi_yomi",
    "chibi_yomi.config",
    "chibi_yomi.infer",
    "chibi_yomi.model",
    "chibi_yomi.text",
    "chibi_asr",
    "chibi_asr.audio",
    "chibi_asr.config",
    "chibi_asr.infer",
    "chibi_asr.model",
    "chibi_asr.text",
    "sounddevice",
    "soundfile",
    "_soundfile_data",
    "safetensors",
    "safetensors.torch",
    "pythonosc",
    "pythonosc.udp_client",
]

# Keep only inference-time packages; exclude heavy training/compiler/dev modules.
excludes = [
    "tkinter",
    "matplotlib",
    "scipy",
    "pandas",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "networkx",
    "jinja2",
    "huggingface_hub",
    "hf_xet",
    "tqdm",
    "modal",
    "librosa",
    "torchaudio",
    "transformers",
    "torch._inductor",
    "torch._dynamo",
    "torch.onnx",
    "torch.utils.tensorboard",
    "caffe2",
    "chibi_tts.modal",
    "chibi_tts.prepare",
    "chibi_tts.train",
    "chibi_tts.evaluate",
    "chibi_yomi.modal",
    "chibi_yomi.prepare",
    "chibi_yomi.train",
    "chibi_yomi.evaluate",
    "chibi_asr.modal",
    "chibi_asr.prepare",
    "chibi_asr.train",
    "chibi_asr.evaluate",
]

datas = []
datas += collect_data_files("_soundfile_data")

binaries = []
binaries += collect_dynamic_libs("_soundfile_data")

a = Analysis(
    [str(ROOT / "app_main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

# Strip C++ static build libraries (.lib), headers (torch/include), and test artifacts.
def _is_unneeded_entry(dest_name: str, src_path: str) -> bool:
    low_dest = dest_name.replace("\\", "/").lower()
    low_src = (src_path or "").replace("\\", "/").lower()
    if low_dest.endswith((".lib", ".pdb", ".h", ".hpp", ".cuh", ".cmake", ".a")):
        return True
    for marker in (
        "torch/include/",
        "torch/share/",
        "torch/bin/",
        "torch/_inductor/",
        "torch/_dynamo/",
        "wx/locale/",
    ):
        if marker in low_dest or marker in low_src:
            # Keep Japanese locale for wx if present
            if "wx/locale/ja" in low_dest:
                return False
            return True
    return False


a.binaries = [item for item in a.binaries if not _is_unneeded_entry(item[0], item[1])]
a.datas = [item for item in a.datas if not _is_unneeded_entry(item[0], item[1])]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ToraSpeech",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(ROOT / "assets" / "icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="ToraSpeech",
)
