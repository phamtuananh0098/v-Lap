# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for v-Lap V1.1 (Windows x64 Standalone Bundle with CUDA AI, RAW/HEIC, Real-ESRGAN & FFmpeg)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent

datas = [
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "README.md"), "."),
]
binaries = []
hiddenimports = [
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "open_clip",
    "timm",
    "ftfy",
    "regex",
    "send2trash",
    "scipy",
    "scipy.interpolate",
    "scipy.ndimage",
    "rawpy",
    "pillow_heif",
    "core.ai_upscaler",
    "core.audio_converter",
    "core.capture_one_grade",
    "core.cloud_storage",
    "core.color_matcher",
    "core.nle_project_reader",
    "core.photo_color_export",
    "core.photo_io",
    "core.preset_library",
    "core.project_manager",
    "core.timeline_organizer",
    "core.updater",
    "ui.cloud_sync_dialog",
    "ui.drop_utils",
    "ui.job_schedule_dialog",
    "ui.nle_project_dialog",
    "ui.photo_studio_dialog",
    "ui.project_history_dialog",
    "ui.stereo_convert_dialog",
    "ui.update_dialog",
    "ui.upscale_dialog",
]

datas += collect_data_files("open_clip")
datas += collect_data_files("mediapipe")
hiddenimports += collect_submodules("open_clip")

for pkg in ("rawpy", "pillow_heif"):
    try:
        p_datas, p_bins, p_hidden = collect_all(pkg)
        datas += p_datas
        binaries += p_bins
        hiddenimports += p_hidden
    except Exception:
        pass

# Exclude heavy unused packages so build is lean and fast
excludes = [
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQuick",
    "PySide6.QtQml",
    "matplotlib",
    "tkinter",
    "IPython",
    "jupyter",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="v-Lap",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ROOT / "assets" / "vlap_icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="v-Lap",
)
