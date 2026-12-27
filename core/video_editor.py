"""In-App FFmpeg Video Trimmer & Multi-Clip Rough-Cut Merger (GPU NVENC + Lossless Stream Copy).

Features:
- Lossless single-clip trim (`-c copy`, instant, preserves 10-bit 4:2:2 / S-Log / C-Log / D-Log metadata!)
- Frame-accurate single-clip trim (NVENC h264_nvenc on RTX 2070 Super with automatic libx264 fallback)
- Multi-clip Rough-Cut Storyboard Render: trims each clip to its [trim_in_sec .. trim_out_sec]
  in the user's custom sequence order, normalizes resolution/FPS/audio cleanly, and renders 1 smooth MP4!
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from core.models import VideoAnalysisResult
from core.paths import find_executable

ProgressCB = Callable[[int, int, str], None]


def _no_window() -> dict:
    return {"creationflags": 0x08000000} if os.name == "nt" else {}


def _has_nvenc(ffmpeg: str) -> bool:
    try:
        out = subprocess.check_output(
            [ffmpeg, "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL,
            timeout=5,
            **_no_window(),
        ).decode("utf-8", errors="ignore")
        return "h264_nvenc" in out
    except Exception:
        return False


def trim_single_clip(
    item: VideoAnalysisResult,
    output_path: Path,
    lossless: bool = True,
    use_gpu_nvenc: bool = True,
    ffmpeg_path: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Cut/Trim a single clip to [item.trim_in_sec .. item.effective_out_sec].
    - lossless=True: Fast stream copy (-c copy), zero re-encoding, preserves 10-bit Log / color metadata.
    - lossless=False: Frame-accurate encode using h264_nvenc (RTX GPU) or libx264 fallback.
    """
    ffmpeg = ffmpeg_path or find_executable("ffmpeg")
    if not ffmpeg:
        return False, "Không tìm thấy FFmpeg."
    if not item.file_path.exists():
        return False, f"Không tìm thấy file: {item.file_path}"

    t_in = max(0.0, float(item.trim_in_sec))
    t_out = float(item.effective_out_sec)
    dur = max(0.1, t_out - t_in)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if lossless:
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t_in:.3f}",
            "-i", str(item.file_path),
            "-t", f"{dur:.3f}",
            "-map", "0:v:0",
            "-map", "0:a?",
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            str(output_path),
        ]
        try:
            subprocess.run(cmd, check=True, stderr=subprocess.PIPE, timeout=180, **_no_window())
            return True, f"Đã cắt Lossless (giữ nguyên chất lượng gốc): {output_path.name}"
        except subprocess.CalledProcessError as exc:
            return False, exc.stderr.decode("utf-8", errors="ignore") or str(exc)

    # Frame-accurate encode (try NVENC first if enabled, fallback to libx264)
    encoders = (["h264_nvenc", "libx264"] if (use_gpu_nvenc and _has_nvenc(ffmpeg)) else ["libx264"])
    last_err = ""
    for enc in encoders:
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t_in:.3f}",
            "-i", str(item.file_path),
            "-t", f"{dur:.3f}",
            "-map", "0:v:0",
            "-map", "0:a?",
        ]
        if enc == "h264_nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18", "-pix_fmt", "yuv420p"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
        if item.metadata.has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-movflags", "+faststart", str(output_path)]
        try:
            subprocess.run(cmd, check=True, stderr=subprocess.PIPE, timeout=600, **_no_window())
            return True, f"Đã cắt chuẩn khung hình ({enc}): {output_path.name}"
        except subprocess.CalledProcessError as exc:
            last_err = exc.stderr.decode("utf-8", errors="ignore") or str(exc)
            continue
    return False, last_err


def render_storyboard_sequence(
    clips: Sequence[VideoAnalysisResult],
    output_path: Path,
    target_width: int = 1920,
    target_height: int = 1080,
    target_fps: float = 30.0,
    use_gpu_nvenc: bool = True,
    ffmpeg_path: Optional[str] = None,
    progress_cb: Optional[ProgressCB] = None,
) -> Tuple[bool, str]:
    """
    Render an ordered sequence of clips (each trimmed to its own [trim_in .. trim_out])
    into one seamless MP4 rough-cut. Safely handles mixed cameras, resolutions, FPS, and silent/audio clips!
    """
    ffmpeg = ffmpeg_path or find_executable("ffmpeg")
    if not ffmpeg:
        return False, "Không tìm thấy FFmpeg."
    if not clips:
        return False, "Danh sách cắt ghép đang trống."

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nvenc_ok = use_gpu_nvenc and _has_nvenc(ffmpeg)

    tmp_dir = Path(tempfile.mkdtemp(prefix="videopicklab_seq_"))
    try:
        segment_paths: List[Path] = []
        total_steps = len(clips) + 1

        for idx, item in enumerate(clips, start=1):
            if progress_cb:
                progress_cb(idx, total_steps, f"Đang cắt & chuẩn hóa clip {idx}/{len(clips)}: {item.filename}")

            t_in = max(0.0, float(item.trim_in_sec))
            t_out = float(item.effective_out_sec)
            dur = max(0.1, t_out - t_in)
            seg_path = tmp_dir / f"seg_{idx:04d}.mp4"

            # Scale & letterbox cleanly to target timeline dimensions + uniform FPS + uniform stereo 48kHz audio
            vf = (
                f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,"
                f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2:black,"
                f"fps={target_fps:.3f},format=yuv420p"
            )

            encoders = (["h264_nvenc", "libx264"] if nvenc_ok else ["libx264"])
            ok_seg = False
            last_err = ""
            for enc in encoders:
                cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
                if item.metadata.has_audio:
                    cmd += [
                        "-ss", f"{t_in:.3f}", "-i", str(item.file_path),
                        "-t", f"{dur:.3f}",
                        "-vf", vf,
                        "-map", "0:v:0", "-map", "0:a:0",
                    ]
                else:
                    # Generate silent audio track so concat demuxer stays 100% A/V synced with audio clips!
                    cmd += [
                        "-ss", f"{t_in:.3f}", "-i", str(item.file_path),
                        "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                        "-t", f"{dur:.3f}",
                        "-vf", vf,
                        "-map", "0:v:0", "-map", "1:a:0",
                    ]

                if enc == "h264_nvenc":
                    cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19"]
                else:
                    cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "19"]
                cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(seg_path)]

                try:
                    subprocess.run(cmd, check=True, stderr=subprocess.PIPE, timeout=600, **_no_window())
                    ok_seg = True
                    break
                except subprocess.CalledProcessError as exc:
                    last_err = exc.stderr.decode("utf-8", errors="ignore") or str(exc)
                    if enc == "h264_nvenc":
                        nvenc_ok = False
                    continue

            if not ok_seg:
                return False, f"Lỗi khi xử lý {item.filename}: {last_err}"
            segment_paths.append(seg_path)

        # Concatenate all normalized segments losslessly
        if progress_cb:
            progress_cb(total_steps, total_steps, f"Đang ghép {len(segment_paths)} phân đoạn thành {output_path.name}...")

        list_file = tmp_dir / "concat_list.txt"
        lines = []
        for sp in segment_paths:
            escaped = sp.as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        list_file.write_text("\n".join(lines), encoding="utf-8")

        concat_cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(list_file),
            "-c", "copy",
            "-movflags", "+faststart",
            str(output_path),
        ]
        subprocess.run(concat_cmd, check=True, stderr=subprocess.PIPE, timeout=300, **_no_window())
        return True, f"Đã xuất dựng nháp ({len(segment_paths)} clip): {output_path.name}"
    except Exception as exc:
        return False, str(exc)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
