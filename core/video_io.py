"""Video metadata probing (FFprobe), hardware-aware keyframe & burst extraction (FFmpeg + NVDEC),
and fast disk-cached thumbnail filmstrip generation.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.models import VideoMetadata
from core.nle_project_reader import is_proxy_video_path
from core.paths import find_executable, get_cache_dir
from core.profile_detector import detect_camera_profile
from core.timeline_organizer import detect_camera_unit, resolve_capture_time


VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".mxf", ".avi", ".mts", ".m2ts", ".webm",
    ".m4v", ".mpg", ".mpeg", ".ts", ".braw", ".r3d", ".crm", ".insv",
    ".lrv",
}

ALWAYS_SKIP_DIR_NAMES = {"cache", "thumbnails", ".videopicklab", "__pycache__"}
PROXY_DIR_NAMES = {"proxy", "proxies", "proxy media", "proxymedia", "optimizedmedia", "lowres", "lrv"}


def _no_window_kwargs() -> Dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": 0x08000000}
    return {}


def scan_video_files(folder: Path, recursive: bool = True, skip_proxies: bool = False) -> List[Path]:
    """Scan a folder for supported video source & proxy files."""
    files: List[Path] = []
    if not folder.exists():
        return files

    iterator = folder.rglob("*") if recursive else folder.glob("*")
    for p in iterator:
        if not p.is_file():
            continue
        if p.name.startswith("._"):
            continue
        ext = p.suffix.lower()
        if ext not in VIDEO_EXTENSIONS:
            continue
        rel_dirs = [part.lower() for part in p.relative_to(folder).parts[:-1]]
        if any(part in ALWAYS_SKIP_DIR_NAMES for part in rel_dirs):
            continue
        if skip_proxies:
            if any(part in PROXY_DIR_NAMES for part in rel_dirs) or is_proxy_video_path(p):
                continue
        files.append(p)

    files.sort(key=lambda x: str(x).lower())
    return files


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    try:
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            d = float(den)
            return round(float(num) / d, 3) if d > 0 else 0.0
        return round(float(rate_str), 3)
    except Exception:
        return 0.0


def probe_video_metadata(
    video_path: Path,
    ffprobe_path: Optional[str] = None,
    root_folder: Optional[Path] = None,
) -> VideoMetadata:
    """Run ffprobe, universal camera color profile detection, and real-time shooting schedule resolution."""
    meta = VideoMetadata()
    file_mtime = 0.0
    try:
        stat = video_path.stat()
        meta.file_size_mb = round(stat.st_size / (1024 * 1024), 2)
        file_mtime = stat.st_mtime
    except Exception:
        pass
    meta.container = video_path.suffix.lstrip(".").upper()
    meta.is_proxy = is_proxy_video_path(video_path)

    ffprobe = ffprobe_path or find_executable("ffprobe")
    if not ffprobe:
        ts, dt_str, d_str, slot, src = resolve_capture_time(video_path, file_mtime=file_mtime)
        meta.capture_timestamp = ts
        meta.capture_datetime_str = dt_str
        meta.shoot_date = d_str
        meta.time_of_day = slot
        meta.capture_time_source = src
        meta.camera_unit = detect_camera_unit(video_path, meta.camera_profile, root_folder=root_folder)
        return meta

    cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=15, **_no_window_kwargs())
        data = json.loads(out.decode("utf-8", errors="ignore"))
    except Exception:
        ts, dt_str, d_str, slot, src = resolve_capture_time(video_path, file_mtime=file_mtime)
        meta.capture_timestamp = ts
        meta.capture_datetime_str = dt_str
        meta.shoot_date = d_str
        meta.time_of_day = slot
        meta.capture_time_source = src
        meta.camera_unit = detect_camera_unit(video_path, meta.camera_profile, root_folder=root_folder)
        return meta

    fmt = data.get("format") or {}
    streams = data.get("streams") or []

    v_stream = next((s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if fmt.get("duration"):
        try:
            meta.duration_sec = round(float(fmt["duration"]), 2)
        except Exception:
            pass
    if fmt.get("bit_rate"):
        try:
            meta.bitrate_mbps = round(float(fmt["bit_rate"]) / 1_000_000.0, 2)
        except Exception:
            pass
    fmt_tags = fmt.get("tags") or {}
    apple_date = str(fmt_tags.get("com.apple.quicktime.creationdate") or "")
    meta.creation_time = str(fmt_tags.get("creation_time") or "")
    sidecar_path: Optional[Path] = None

    if v_stream:
        w = int(v_stream.get("width") or 0)
        h = int(v_stream.get("height") or 0)
        # Respect rotation metadata (vertical phone/camera videos!)
        rotation = 0
        v_tags = v_stream.get("tags") or {}
        if not meta.creation_time and v_tags.get("creation_time"):
            meta.creation_time = str(v_tags.get("creation_time") or "")
        if "rotate" in v_tags:
            try:
                rotation = abs(int(float(v_tags["rotate"])))
            except Exception:
                pass
        for sd in (v_stream.get("side_data_list") or []):
            if "rotation" in sd:
                try:
                    rotation = abs(int(float(sd["rotation"])))
                except Exception:
                    pass
        if rotation in (90, 270):
            w, h = h, w

        meta.width = w
        meta.height = h
        meta.codec = str(v_stream.get("codec_name") or "").upper()
        fps = _parse_fps(str(v_stream.get("avg_frame_rate") or ""))
        if fps <= 0:
            fps = _parse_fps(str(v_stream.get("r_frame_rate") or ""))
        meta.fps = fps
        if meta.duration_sec <= 0 and v_stream.get("duration"):
            try:
                meta.duration_sec = round(float(v_stream["duration"]), 2)
            except Exception:
                pass

        profile, sidecar = detect_camera_profile(video_path, data, v_stream)
        meta.camera_profile = profile
        if sidecar:
            meta.sidecar_xml = str(sidecar)
            sidecar_path = sidecar

    if a_stream:
        meta.has_audio = True
        meta.audio_codec = str(a_stream.get("codec_name") or "").upper()
        meta.audio_channels = int(a_stream.get("channels") or 0)
        try:
            meta.audio_sample_rate = int(a_stream.get("sample_rate") or 0)
        except Exception:
            meta.audio_sample_rate = 0

    # Resolve real-world shooting time, Time-of-Day slot (Rạng sáng..Đêm) & Multi-Camera unit
    ts, dt_str, d_str, slot, src = resolve_capture_time(
        video_path,
        raw_creation_time=meta.creation_time,
        apple_creation_date=apple_date,
        sidecar_xml=sidecar_path,
        file_mtime=file_mtime,
    )
    meta.capture_timestamp = ts
    meta.capture_datetime_str = dt_str
    meta.shoot_date = d_str
    meta.time_of_day = slot
    meta.capture_time_source = src
    meta.camera_unit = detect_camera_unit(video_path, meta.camera_profile, root_folder=root_folder)

    return meta


def _can_use_nvdec(meta: VideoMetadata, use_nvdec: bool) -> bool:
    """
    NVIDIA Turing (RTX 2070 Super) NVDEC supports 8-bit/10-bit 4:2:0 H.264/HEVC/VP9,
    but NOT 4:2:2 10-bit (Sony FX3/A7SIII, Canon R5/C70) or ProRes.
    Safely gate NVDEC so unsupported codecs seamlessly decode on multi-core CPU without failure.
    """
    if not use_nvdec:
        return False
    codec = meta.codec.upper()
    chroma = meta.camera_profile.chroma_subsampling
    if codec in ("H264", "HEVC", "H265", "VP9", "AV1") and chroma == "4:2:0":
        return True
    return False


def _extract_single_frame_ffmpeg(
    video_path: Path,
    timestamp_sec: float,
    max_width: int,
    ffmpeg_path: str,
    hwaccel_cuda: bool = False,
) -> Optional[np.ndarray]:
    """Extract a single RGB frame at timestamp_sec using FFmpeg fast seek."""
    cmd = [ffmpeg_path, "-hide_banner", "-loglevel", "error"]
    if hwaccel_cuda:
        cmd += ["-hwaccel", "cuda"]
    cmd += [
        "-ss", f"{max(0.0, timestamp_sec):.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vf", f"scale='min({max_width},iw)':-2",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "3",
        "pipe:1",
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=12, **_no_window_kwargs())
        if not raw:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


def extract_keyframes(
    video_path: Path,
    meta: VideoMetadata,
    num_frames: int = 6,
    max_width: int = 640,
    ffmpeg_path: Optional[str] = None,
    use_nvdec: bool = True,
) -> Tuple[List[np.ndarray], List[float]]:
    """Extract evenly distributed RGB keyframes across the video clip."""
    ffmpeg = ffmpeg_path or find_executable("ffmpeg")
    dur = max(0.1, meta.duration_sec)

    if dur <= 1.5:
        ratios = [0.15, 0.5, 0.85][: max(2, min(num_frames, 3))]
    else:
        # Sample from 6% to 94% to avoid accidental black start/end trims while still catching black clips
        ratios = np.linspace(0.06, 0.94, num=max(2, num_frames)).tolist()

    timestamps = [round(r * dur, 2) for r in ratios]
    frames: List[np.ndarray] = []
    valid_ts: List[float] = []

    hw = _can_use_nvdec(meta, use_nvdec)

    if ffmpeg:
        for ts in timestamps:
            frame = _extract_single_frame_ffmpeg(video_path, ts, max_width, ffmpeg, hwaccel_cuda=hw)
            if frame is None and hw:
                # Seamless CPU fallback if NVDEC rejects stream
                hw = False
                frame = _extract_single_frame_ffmpeg(video_path, ts, max_width, ffmpeg, hwaccel_cuda=False)
            if frame is not None:
                frames.append(frame)
                valid_ts.append(ts)

    # OpenCV fallback if FFmpeg returned nothing
    if not frames:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            for idx, r in enumerate(ratios):
                if total > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(r * (total - 1)))
                ret, bgr = cap.read()
                if ret and bgr is not None:
                    h, w = bgr.shape[:2]
                    if w > max_width:
                        nh = max(2, int(h * max_width / w))
                        bgr = cv2.resize(bgr, (max_width, nh), interpolation=cv2.INTER_AREA)
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    valid_ts.append(round((r * total / fps) if total > 0 else timestamps[idx], 2))
            cap.release()

    return frames, valid_ts


def extract_motion_bursts(
    video_path: Path,
    meta: VideoMetadata,
    ffmpeg_path: Optional[str] = None,
    use_nvdec: bool = True,
) -> List[List[np.ndarray]]:
    """
    Extract 1–2 short consecutive grayscale bursts (10 frames each @ 320px wide)
    for accurate optical-flow camera shake & frozen-frame detection.
    """
    ffmpeg = ffmpeg_path or find_executable("ffmpeg")
    dur = meta.duration_sec
    if dur < 0.6:
        return []

    start_points = [dur * 0.25, dur * 0.65] if dur >= 3.5 else [dur * 0.2]
    bursts: List[List[np.ndarray]] = []
    burst_w, burst_h = 320, 180
    n_frames = 10

    if ffmpeg:
        hw = _can_use_nvdec(meta, use_nvdec)
        for sp in start_points:
            for attempt_hw in ([True, False] if hw else [False]):
                cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
                if attempt_hw:
                    cmd += ["-hwaccel", "cuda"]
                cmd += [
                    "-ss", f"{max(0.0, sp):.2f}",
                    "-i", str(video_path),
                    "-frames:v", str(n_frames),
                    "-vf", f"scale={burst_w}:{burst_h}:force_original_aspect_ratio=disable",
                    "-pix_fmt", "gray",
                    "-f", "rawvideo",
                    "pipe:1",
                ]
                try:
                    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=10, **_no_window_kwargs())
                    frame_bytes = burst_w * burst_h
                    count = len(raw) // frame_bytes
                    if count >= 4:
                        seq = [
                            np.frombuffer(raw[i * frame_bytes : (i + 1) * frame_bytes], dtype=np.uint8).reshape((burst_h, burst_w))
                            for i in range(count)
                        ]
                        bursts.append(seq)
                        break
                except Exception:
                    continue

    return bursts


def save_filmstrip_thumbnails(video_path: Path, mtime: float, rgb_frames: List[np.ndarray]) -> List[str]:
    """Save up to 5 crisp 16:9-ish JPEG thumbnails to disk cache for fast UI grid & hover scrub."""
    if not rgb_frames:
        return []

    thumb_dir = get_cache_dir(create=True) / "thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{video_path}|{mtime}".encode("utf-8", errors="ignore")).hexdigest()[:16]

    # Pick up to 5 evenly spaced frames from rgb_frames
    if len(rgb_frames) <= 5:
        chosen = rgb_frames
    else:
        idxs = np.linspace(0, len(rgb_frames) - 1, 5, dtype=int)
        chosen = [rgb_frames[i] for i in idxs]

    paths: List[str] = []
    for idx, rgb in enumerate(chosen):
        out_path = thumb_dir / f"{key}_{idx}.jpg"
        if not out_path.exists():
            img = Image.fromarray(rgb)
            img.thumbnail((420, 260), Image.Resampling.BILINEAR)
            img.save(out_path, format="JPEG", quality=82)
        paths.append(str(out_path))
    return paths
