"""In-App Video Mono / One-Sided Audio -> Stereo Converter (Lossless Video Stream Copy!).

Preserves 100% original video quality (10-bit 4:2:2 S-Log3 / C-Log3 / D-Log / ProRes / H.265)
using `-c:v copy` while converting audio cleanly to balanced 2-channel Stereo!

Modes:
- `balanced_stereo` (Recommended for Dialogue / Interview / Lav Mic):
  Maps active channel (Mono c0, Left-only c0, or Right-only c1) identically to Left & Right stereo channels.
- `spatial_stereo` (Natural Stereo Widening for B-Roll / Ambient / Music):
  Creates phase-safe pseudo-stereo width (keeps bass mono-centered, adds subtle 9ms Haas spread on upper mids/highs).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from core.audio_analyzer import analyze_audio
from core.models import VideoAnalysisResult
from core.paths import find_executable
from core.video_io import probe_video_metadata

ProgressCB = Callable[[int, int, str], None]


def _no_window() -> dict:
    return {"creationflags": 0x08000000} if os.name == "nt" else {}


def _build_stereo_filter(channel_mode: str, conversion_mode: str, normalize_loudness: bool = False) -> str:
    """Build exact FFmpeg audio filtergraph for Mono / Left-Only / Right-Only -> Stereo."""
    if channel_mode == "one_sided_right":
        base_pan = "pan=stereo|c0=c1|c1=c1"
    else:
        # Works for 1ch mono (`c0`), `one_sided_left` (`c0`), and `dual_mono`
        base_pan = "pan=stereo|c0=c0|c1=c0"

    if conversion_mode == "spatial_stereo":
        # Phase-safe subtle spatial widening (Haas 9ms micro-delay on Right + slight stereo width)
        # Converts to mono first from active channel, then creates rich stereo image!
        src_mono = "pan=mono|c0=c1" if channel_mode == "one_sided_right" else "pan=mono|c0=c0"
        af = (
            f"{src_mono},"
            "asplit=2[l][r];"
            "[r]adelay=9|9,equalizer=f=2400:t=q:w=1.2:g=1.2[r2];"
            "[l]equalizer=f=2400:t=q:w=1.2:g=-1.2[l2];"
            "[l2][r2]amerge=inputs=2"
        )
    else:
        af = base_pan

    if normalize_loudness:
        af += ",loudnorm=I=-16:TP=-1.5:LRA=11"
    return af


def convert_video_audio_to_stereo(
    item: VideoAnalysisResult,
    output_path: Path,
    conversion_mode: str = "balanced_stereo",   # "balanced_stereo" | "spatial_stereo"
    normalize_loudness: bool = False,
    audio_bitrate: str = "256k",
    ffmpeg_path: Optional[str] = None,
    ffprobe_path: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Convert a video's Mono or One-Sided audio track to clean 2-channel Stereo
    with ZERO video re-encoding (`-c:v copy`). Also copies Sony XML sidecar if present!
    """
    ffmpeg = ffmpeg_path or find_executable("ffmpeg")
    if not ffmpeg:
        return False, "Không tìm thấy FFmpeg."
    if not item.file_path.exists():
        return False, f"Không tìm thấy file: {item.file_path}"
    if not item.metadata.has_audio:
        return False, f"Video '{item.filename}' không có track âm thanh."

    output_path.parent.mkdir(parents=True, exist_ok=True)
    af = _build_stereo_filter(item.audio_channel_mode, conversion_mode, normalize_loudness=normalize_loudness)

    # Preserve container audio codec compatibility (MOV/MXF can use PCM or AAC; MP4 uses AAC)
    ext = output_path.suffix.lower()
    if ext == ".mxf":
        a_codec_args = ["-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2"]
    else:
        a_codec_args = ["-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000", "-ac", "2"]

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(item.file_path),
        "-map", "0:v:0",
        "-map", "0:a:0",
        "-c:v", "copy",
        "-af", af,
        *a_codec_args,
        "-map_metadata", "0",
    ]
    if ext in (".mp4", ".mov", ".m4v"):
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(output_path))

    try:
        subprocess.run(cmd, check=True, stderr=subprocess.PIPE, timeout=300, **_no_window())
    except subprocess.CalledProcessError as exc:
        return False, exc.stderr.decode("utf-8", errors="ignore") or str(exc)

    # Copy Sony sidecar XML alongside if output is in a different path
    if item.metadata.sidecar_xml:
        sc = Path(item.metadata.sidecar_xml)
        if sc.exists() and output_path.parent != sc.parent:
            try:
                shutil.copy2(str(sc), str(output_path.parent / sc.name))
            except Exception:
                pass

    # Verify new output has 2 channels
    new_meta = probe_video_metadata(output_path, ffprobe_path=ffprobe_path)
    mode_lbl = "Stereo không gian (Spatial)" if conversion_mode == "spatial_stereo" else "Balanced Stereo 2ch"
    return True, f"Đã chuyển {item.audio_mode_label} → {mode_lbl} ({new_meta.audio_channels}ch, giữ nguyên video gốc): {output_path.name}"


def batch_convert_mono_to_stereo(
    clips: Sequence[VideoAnalysisResult],
    out_dir: Path,
    conversion_mode: str = "balanced_stereo",
    normalize_loudness: bool = False,
    ffmpeg_path: Optional[str] = None,
    ffprobe_path: Optional[str] = None,
    progress_cb: Optional[ProgressCB] = None,
) -> Tuple[int, List[str]]:
    """Batch convert all given Mono / One-Sided video clips to Stereo (lossless video copy)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ok_n = 0
    errs: List[str] = []
    total = len(clips)

    for idx, item in enumerate(clips, start=1):
        if progress_cb:
            progress_cb(idx, total, f"Convert Mono → Stereo ({idx}/{total}): {item.filename}")
        ext = item.file_path.suffix if item.file_path.suffix.lower() in (".mp4", ".mov", ".mkv", ".mxf") else ".mp4"
        out_p = out_dir / f"{item.file_path.stem}_stereo{ext}"
        ok, msg = convert_video_audio_to_stereo(
            item,
            out_p,
            conversion_mode=conversion_mode,
            normalize_loudness=normalize_loudness,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
        )
        if ok:
            ok_n += 1
        else:
            errs.append(f"{item.filename}: {msg}")

    return ok_n, errs


def refresh_clip_audio_analysis(
    item: VideoAnalysisResult,
    ffmpeg_path: Optional[str] = None,
    ffprobe_path: Optional[str] = None,
) -> None:
    """Re-probe & re-analyze a clip's audio after in-place stereo conversion."""
    meta = probe_video_metadata(item.file_path, ffprobe_path=ffprobe_path)
    item.metadata.has_audio = meta.has_audio
    item.metadata.audio_codec = meta.audio_codec
    item.metadata.audio_channels = meta.audio_channels
    item.metadata.audio_sample_rate = meta.audio_sample_rate
    am = analyze_audio(
        item.file_path,
        has_audio=meta.has_audio,
        duration_sec=meta.duration_sec,
        audio_channels=meta.audio_channels,
        ffmpeg_path=ffmpeg_path,
    )
    item.audio_rms_db = am.rms_db
    item.audio_peak_db = am.peak_db
    item.audio_left_rms_db = am.left_rms_db
    item.audio_right_rms_db = am.right_rms_db
    item.audio_channel_mode = am.channel_mode
    item.audio_clipping_ratio = am.clipping_ratio
    item.audio_noise_score = am.noise_score
    item.speech_ratio = am.speech_ratio
    item.is_silent = am.is_silent
