"""Shared Drag-and-Drop classification utilities for Windows Explorer -> v-Lap V1.1.

Supports dragging & dropping:
- Video files (.mp4, .mov, .mkv, .mxf, .braw, .r3d, etc.)
- Photo files (37 formats: JPG, PNG, HEIC, AVIF, Camera RAW .arw/.cr3/.nef/.raf/.dng...)
- Color Presets & 3D LUTs (.cube, .3dl, .xmp, .costyle, .json)
- Entire Folders (auto-detects whether folder contains videos, photos, or both)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence

from PySide6.QtCore import QMimeData

from core.nle_project_reader import NLE_ARCHIVE_DIR_EXTENSIONS, NLE_PROJECT_EXTENSIONS
from core.photo_io import ALL_PHOTO_EXTS, scan_photo_files
from core.video_io import VIDEO_EXTENSIONS, scan_video_files

PRESET_DROP_EXTS = {".cube", ".3dl", ".xmp", ".costyle", ".json"}


@dataclass
class DroppedPayload:
    videos: List[Path] = field(default_factory=list)
    photos: List[Path] = field(default_factory=list)
    presets: List[Path] = field(default_factory=list)
    nle_projects: List[Path] = field(default_factory=list)
    folders: List[Path] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (self.videos or self.photos or self.presets or self.nle_projects or self.folders)


def classify_paths(
    paths: Sequence[Path],
    expand_folders: bool = False,
    recursive: bool = False,
    skip_proxies: bool = False,
) -> DroppedPayload:
    payload = DroppedPayload()
    seen_v: set[Path] = set()
    seen_p: set[Path] = set()
    seen_l: set[Path] = set()
    seen_nle: set[Path] = set()

    def _add_file(fp: Path) -> None:
        ext = fp.suffix.lower()
        try:
            key = fp.resolve()
        except Exception:
            key = fp
        if ext in NLE_PROJECT_EXTENSIONS:
            if key not in seen_nle:
                seen_nle.add(key)
                payload.nle_projects.append(fp)
        elif ext in VIDEO_EXTENSIONS:
            if key not in seen_v:
                seen_v.add(key)
                payload.videos.append(fp)
        elif ext in ALL_PHOTO_EXTS:
            if key not in seen_p:
                seen_p.add(key)
                payload.photos.append(fp)
        elif ext in PRESET_DROP_EXTS:
            if key not in seen_l:
                seen_l.add(key)
                payload.presets.append(fp)

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_dir():
            if p.suffix.lower() in NLE_ARCHIVE_DIR_EXTENSIONS:
                try:
                    k = p.resolve()
                except Exception:
                    k = p
                if k not in seen_nle:
                    seen_nle.add(k)
                    payload.nle_projects.append(p)
                continue
            payload.folders.append(p)
            if expand_folders:
                for vf in scan_video_files(p, recursive=recursive, skip_proxies=skip_proxies):
                    _add_file(vf)
                for pf in scan_photo_files(p, recursive=recursive):
                    _add_file(pf)
        elif p.is_file():
            _add_file(p)
    return payload


def extract_dropped_payload(
    mime: Optional[QMimeData],
    expand_folders: bool = False,
    recursive: bool = False,
    skip_proxies: bool = False,
) -> DroppedPayload:
    if mime is None or not mime.hasUrls():
        return DroppedPayload()
    local_paths = [Path(u.toLocalFile()) for u in mime.urls() if u.isLocalFile() and u.toLocalFile()]
    return classify_paths(local_paths, expand_folders=expand_folders, recursive=recursive, skip_proxies=skip_proxies)


def has_droppable_media(
    mime: Optional[QMimeData],
    allow_videos: bool = True,
    allow_photos: bool = True,
    allow_presets: bool = False,
    allow_folders: bool = True,
    allow_nle_projects: bool = True,
) -> bool:
    if mime is None or not mime.hasUrls():
        return False
    for u in mime.urls():
        if not u.isLocalFile():
            continue
        p = Path(u.toLocalFile())
        if not p.exists():
            continue
        if p.is_dir() and (allow_folders or (allow_nle_projects and p.suffix.lower() in NLE_ARCHIVE_DIR_EXTENSIONS)):
            return True
        ext = p.suffix.lower()
        if allow_nle_projects and ext in NLE_PROJECT_EXTENSIONS:
            return True
        if allow_videos and ext in VIDEO_EXTENSIONS:
            return True
        if allow_photos and ext in ALL_PHOTO_EXTS:
            return True
        if allow_presets and ext in PRESET_DROP_EXTS:
            return True
    return False
