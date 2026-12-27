"""Path resolution for VideoPickLab (dev mode and frozen PyInstaller builds)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Optional


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        if hasattr(sys, "_MEIPASS"):
            return Path(sys._MEIPASS)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def exe_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resource_path(relative: str) -> Path:
    p = app_root() / relative
    if p.exists():
        return p
    return exe_dir() / relative


def get_app_data_dir(create: bool = True) -> Path:
    # Keep compatibility with existing cached models/scans in ~/.videopicklab if already present
    legacy = Path.home() / ".videopicklab"
    base = Path.home() / ".vlap"
    if legacy.exists() and not base.exists():
        return legacy
    if create:
        base.mkdir(parents=True, exist_ok=True)
    return base


def get_config_file() -> Path:
    local_cfg = exe_dir() / "config.json"
    if local_cfg.exists() and os.access(local_cfg, os.W_OK):
        return local_cfg
    return get_app_data_dir(create=True) / "config.json"


def get_models_dir(create: bool = True) -> Path:
    # Reuse pre-downloaded OpenCLIP / MediaPipe models from ~/.videopicklab/models if present
    legacy_models = Path.home() / ".videopicklab" / "models"
    if legacy_models.exists() and any(legacy_models.iterdir()):
        return legacy_models
    d = get_app_data_dir(create=create) / "models"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def get_cache_dir(create: bool = True) -> Path:
    d = get_app_data_dir(create=create) / "cache"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def find_executable(name: str) -> Optional[str]:
    """Locate bundled or system ffmpeg / ffprobe on PATH or WinGet directories."""
    exe = f"{name}.exe" if os.name == "nt" and not name.lower().endswith(".exe") else name
    # 1. Prefer bundled bin/ beside v-Lap.exe first!
    bundled = [
        exe_dir() / "bin" / exe,
        app_root() / "bin" / exe,
        exe_dir() / "_internal" / "bin" / exe,
    ]
    for c in bundled:
        if c.exists():
            return str(c)

    found = shutil.which(name)
    if found:
        return found

    candidates = [
        Path.home() / ".vlap" / "bin" / exe,
        Path.home() / ".videopicklab" / "bin" / exe,
    ]

    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        winget_links = local_app / "Microsoft" / "WinGet" / "Links" / exe
        candidates.append(winget_links)
        winget_pkgs = local_app / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.exists():
            for match in winget_pkgs.glob(f"*FFmpeg*/**/bin/{exe}"):
                candidates.append(match)
        for p in (Path("C:/ffmpeg/bin") / exe, Path("C:/Program Files/ffmpeg/bin") / exe):
            candidates.append(p)

    for c in candidates:
        if c and c.exists():
            return str(c)
    return None
