"""Safe file operations (Trash/Copy/Move/Auto-Organize with sidecar XML support)
and NLE exports (Adobe Premiere / DaVinci Resolve FCP7 XML, CMX 3600 EDL, CSV, TXT).
"""

from __future__ import annotations

import csv
import datetime as dt
import re
import shutil
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from send2trash import send2trash

from core.models import ClipDecision, VideoAnalysisResult, VideoBadReason
from core.timeline_organizer import ensure_clip_time_and_camera, time_slot_folder_name


ProgressCB = Callable[[int, int, str], None]


def _safe_folder_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip(" .")
    return cleaned or "Other"


def _unique_dest(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    idx = 1
    while True:
        cand = dest.with_name(f"{stem}_{idx}{suffix}")
        if not cand.exists():
            return cand
        idx += 1


def _sidecar_path(item: VideoAnalysisResult) -> Optional[Path]:
    if item.metadata.sidecar_xml:
        p = Path(item.metadata.sidecar_xml)
        if p.exists() and p.is_file():
            return p
    return None


def move_to_trash(
    items: Sequence[VideoAnalysisResult],
    log_dir: Optional[Path] = None,
    progress_cb: Optional[ProgressCB] = None,
) -> Tuple[int, List[str], Optional[Path]]:
    """Safely send videos (and Sony XML sidecars) to OS Recycle Bin and write an audit log."""
    ok_count = 0
    errors: List[str] = []
    trashed_lines: List[str] = []
    total = len(items)

    for idx, item in enumerate(items, start=1):
        if progress_cb:
            progress_cb(idx, total, f"Đưa vào Thùng rác: {item.filename}")
        try:
            if item.file_path.exists():
                send2trash(str(item.file_path))
                ok_count += 1
                reasons = ", ".join(r.value for r in item.bad_reasons) or item.decision.value
                trashed_lines.append(f"{item.file_path} | Profile={item.metadata.camera_profile.profile_name} | {reasons}")
            sc = _sidecar_path(item)
            if sc and sc.exists():
                send2trash(str(sc))
        except Exception as exc:
            errors.append(f"{item.filename}: {exc}")

    log_path: Optional[Path] = None
    if trashed_lines and log_dir:
        try:
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            log_path = log_dir / f"VideoPickLab_TrashLog_{ts}.txt"
            header = [
                f"# VideoPickLab Safe Trash Log — {dt.datetime.now().isoformat(timespec='seconds')}",
                f"# Total clips moved to Recycle Bin: {ok_count}",
                "",
            ]
            log_path.write_text("\n".join(header + trashed_lines), encoding="utf-8")
        except Exception:
            log_path = None

    return ok_count, errors, log_path


def copy_or_move_clips(
    items: Sequence[VideoAnalysisResult],
    dest_dir: Path,
    move: bool = False,
    progress_cb: Optional[ProgressCB] = None,
) -> Tuple[int, List[str]]:
    """Copy or Move selected clips (plus sidecar XML) into destination directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    errors: List[str] = []
    total = len(items)
    verb = "Di chuyển" if move else "Sao chép"

    for idx, item in enumerate(items, start=1):
        if progress_cb:
            progress_cb(idx, total, f"{verb}: {item.filename}")
        try:
            if not item.file_path.exists():
                errors.append(f"Không tìm thấy: {item.filename}")
                continue
            target = _unique_dest(dest_dir / item.file_path.name)
            if move:
                shutil.move(str(item.file_path), str(target))
                sc = _sidecar_path(item)
                if sc and sc.exists():
                    shutil.move(str(sc), str(_unique_dest(dest_dir / sc.name)))
            else:
                shutil.copy2(str(item.file_path), str(target))
                sc = _sidecar_path(item)
                if sc and sc.exists():
                    shutil.copy2(str(sc), str(_unique_dest(dest_dir / sc.name)))
            ok_count += 1
        except Exception as exc:
            errors.append(f"{item.filename}: {exc}")

    return ok_count, errors


def auto_organize_subfolders(
    items: Sequence[VideoAnalysisResult],
    output_root: Path,
    mode: str = "quality",  # "quality" | "profile" | "resolution_fps" | "time_of_day" | "date_time_camera" | "camera_unit"
    move: bool = False,
    progress_cb: Optional[ProgressCB] = None,
) -> Tuple[int, List[str]]:
    """
    Auto-organize clips into structured subfolders:
    - mode="quality": _01_Picked / _02_Best_AI / _03_Keep / _90_Shaky / _91_Blur / ...
    - mode="profile": S-Log3 / C-Log3 / D-Log M / HLG / Rec.709 ... (grouped by Camera Color Profile)
    - mode="resolution_fps": 4K_60fps / 4K_24fps / 1080p_120fps ...
    - mode="time_of_day": 01_RangSang_04h-06h / 02_Sang_06h-11h / 03_Trua_11h-14h / 04_Chieu_14h-18h / 05_Toi_18h-22h / 06_Dem_22h-04h
    - mode="date_time_camera": <YYYY-MM-DD>/<TimeSlot>/<CameraUnit>/ (full multi-cam chronological job tree!)
    - mode="camera_unit": <CameraUnit>/<TimeSlot>/ (grouped by Camera first, then Time of Day!)
    """
    output_root.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    errors: List[str] = []
    total = len(items)

    for idx, item in enumerate(items, start=1):
        ensure_clip_time_and_camera(item)
        if mode == "profile":
            sub_path = Path(_safe_folder_name(item.metadata.camera_profile.profile_name))
        elif mode == "resolution_fps":
            sub_path = Path(_safe_folder_name(f"{item.metadata.resolution_tier}_{item.metadata.fps_bucket}"))
        elif mode == "time_of_day":
            sub_path = Path(time_slot_folder_name(item.metadata.time_of_day))
        elif mode == "date_time_camera":
            day_dir = _safe_folder_name(item.metadata.shoot_date or "Unknown_Date")
            slot_dir = time_slot_folder_name(item.metadata.time_of_day)
            cam_dir = _safe_folder_name(item.metadata.camera_unit or "Camera")
            sub_path = Path(day_dir) / slot_dir / cam_dir
        elif mode == "camera_unit":
            cam_dir = _safe_folder_name(item.metadata.camera_unit or "Camera")
            slot_dir = time_slot_folder_name(item.metadata.time_of_day)
            sub_path = Path(cam_dir) / slot_dir
        else:
            if item.decision == ClipDecision.PICKED:
                sub = "_01_Picked"
            elif item.decision == ClipDecision.REJECTED:
                sub = "_99_Rejected"
            elif VideoBadReason.SHAKY_CAMERA in item.bad_reasons:
                sub = "_90_Shaky"
            elif VideoBadReason.SEVERE_BLUR in item.bad_reasons or VideoBadReason.SUBJECT_OUT_OF_FOCUS in item.bad_reasons:
                sub = "_91_Blur"
            elif VideoBadReason.UNDEREXPOSED in item.bad_reasons or VideoBadReason.OVEREXPOSED in item.bad_reasons or VideoBadReason.BLACK_FRAMES in item.bad_reasons:
                sub = "_92_BadExposure"
            elif VideoBadReason.AUDIO_CLIPPING in item.bad_reasons or VideoBadReason.AUDIO_NOISY in item.bad_reasons:
                sub = "_93_BadAudio"
            elif item.overall_score >= 70.0 and not item.bad_reasons:
                sub = "_02_Best_AI"
            elif item.bad_reasons:
                sub = "_95_OtherDefects"
            else:
                sub = "_03_Keep"
            sub_path = Path(sub)

        target_dir = output_root / sub_path
        target_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(idx, total, f"Phân loại -> {sub_path.as_posix()}/{item.filename}")
        try:
            if not item.file_path.exists():
                continue
            target = _unique_dest(target_dir / item.file_path.name)
            sc = _sidecar_path(item)
            if move:
                shutil.move(str(item.file_path), str(target))
                if sc and sc.exists():
                    shutil.move(str(sc), str(_unique_dest(target_dir / sc.name)))
            else:
                shutil.copy2(str(item.file_path), str(target))
                if sc and sc.exists():
                    shutil.copy2(str(sc), str(_unique_dest(target_dir / sc.name)))
            ok_count += 1
        except Exception as exc:
            errors.append(f"{item.filename}: {exc}")

    return ok_count, errors


def export_txt_list(items: Sequence[VideoAnalysisResult], out_path: Path, full_paths: bool = True) -> None:
    lines = [str(i.file_path) if full_paths else i.filename for i in items]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _fmt_ts(sec: Optional[float]) -> str:
    if sec is None:
        return "Chung"
    s = max(0.0, float(sec))
    m = int(s // 60)
    rem = s - m * 60
    return f"{m:02d}:{rem:04.1f}"


def export_csv_report(items: Sequence[VideoAnalysisResult], out_path: Path) -> None:
    """Export rich UTF-8-BOM CSV report (Excel-ready with Vietnamese characters, Stars, Trim & Feedback)."""
    headers = [
        "Filename", "FullPath", "Decision", "StarRating", "OverallScore", "Badness",
        "TrimInSec", "TrimOutSec", "TrimmedDurSec", "UserNote", "Feedbacks",
        "ShootDate", "CaptureTime", "TimeOfDay", "CameraUnit",
        "IsProxy", "ProxyPath", "OriginalPath", "NLESource", "NLEBin",
        "CameraProfile", "ProfileFamily", "BitDepth", "Chroma", "CameraMake", "CameraModel",
        "ProfileDetectMethod", "Resolution", "Width", "Height", "Orientation", "FPS", "DurationSec",
        "Codec", "BitrateMbps", "SizeMB",
        "AestheticAI", "ClipQuality", "BlurScore", "ShakeScore", "UnderExp", "OverExp",
        "FaceMax", "SmileScore", "AudioChannels", "AudioChannelMode", "AudioLeft_dB", "AudioRight_dB",
        "AudioRMS_dB", "AudioPeak_dB", "AudioClipRatio", "AudioNoise", "SpeechRatio",
        "SceneTags", "BadReasons", "GoodTags", "VLMNote",
    ]
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for i in items:
            ensure_clip_time_and_camera(i)
            m = i.metadata
            p = m.camera_profile
            fb_str = " | ".join(
                f"[{_fmt_ts(fb.timestamp_sec)} - {fb.category}] {fb.text}" for fb in i.feedbacks
            )
            w.writerow([
                i.filename, str(i.file_path), i.decision.value, i.rating, i.overall_score, i.overall_badness,
                round(i.trim_in_sec, 2), round(i.effective_out_sec, 2), round(i.trimmed_duration_sec, 2),
                i.user_note, fb_str,
                m.shoot_date, m.capture_datetime_str, m.time_of_day, m.camera_unit,
                "PROXY" if m.is_proxy else "ORIGINAL", m.proxy_file_path, m.original_source_path, m.nle_source_app, m.nle_bin_name,
                p.profile_name, p.profile_family.value, p.bit_depth, p.chroma_subsampling, p.camera_make, p.camera_model,
                p.detection_method, m.resolution_tier, m.width, m.height, m.orientation, m.fps, m.duration_sec,
                m.codec, m.bitrate_mbps, m.file_size_mb,
                i.aesthetic_score, i.clip_quality_score, i.blur_score, i.shake_score, i.underexposed_score, i.overexposed_score,
                i.face_count_max, i.smile_score, m.audio_channels, i.audio_channel_mode, i.audio_left_rms_db, i.audio_right_rms_db,
                i.audio_rms_db, i.audio_peak_db, i.audio_clipping_ratio, i.audio_noise_score, i.speech_ratio,
                "; ".join(i.scene_tags), "; ".join(r.value for r in i.bad_reasons), "; ".join(t.value for t in i.good_tags), i.vlm_note,
            ])


def export_feedback_report(items: Sequence[VideoAnalysisResult], out_path: Path) -> None:
    """Export human-readable Markdown / Text Feedback Review Sheet per video source."""
    lines = [
        f"# VideoPickLab — Bảng Ghi Chú & Feedback Source Video",
        f"- Ngày xuất: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- Tổng số source: {len(items)}",
        "",
    ]
    for idx, i in enumerate(items, start=1):
        stars = "★" * i.rating + "☆" * (5 - i.rating) if i.rating > 0 else "Chưa chấm sao"
        trim_txt = (
            f"Cắt: `{_fmt_ts(i.trim_in_sec)} → {_fmt_ts(i.effective_out_sec)}` ({i.trimmed_duration_sec:.1f}s)"
            if i.has_trim
            else f"Nguyên clip ({i.metadata.duration_sec:.1f}s)"
        )
        lines.append(f"## {idx}. {i.filename}")
        lines.append(
            f"- **Đánh giá:** {stars} | **Trạng thái:** `{i.decision.value}` | "
            f"**Profile:** `{i.metadata.camera_profile.short_badge}` | "
            f"**Thông số:** `{i.metadata.resolution_tier} {i.metadata.fps:.0f}fps` | {trim_txt}"
        )
        lines.append(f"- **Đường dẫn:** `{i.file_path}`")
        if i.user_note.strip():
            lines.append(f"- **Ghi chú:** {i.user_note.strip()}")
        if i.feedbacks:
            lines.append("- **Feedback chi tiết:**")
            for fb in i.feedbacks:
                lines.append(f"  - `[{_fmt_ts(fb.timestamp_sec)}]` **({fb.category})** {fb.text}")
        if i.bad_reasons:
            lines.append("- **Cảnh báo kỹ thuật AI:** " + ", ".join(r.value for r in i.bad_reasons))
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _frames_to_tc(frames: int, fps: int) -> str:
    fps = max(1, fps)
    total_sec, f = divmod(max(0, frames), fps)
    total_min, s = divmod(total_sec, 60)
    h, m = divmod(total_min, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{f:02d}"


def export_edl(items: Sequence[VideoAnalysisResult], out_path: Path, title: str = "VideoPickLab_Selects") -> None:
    """Export universal CMX 3600 EDL for DaVinci Resolve / Adobe Premiere Pro / Avid."""
    seq_fps = 25
    if items:
        first_fps = int(round(items[0].metadata.fps or 25))
        seq_fps = first_fps if first_fps in (24, 25, 30, 50, 60) else 25

    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    rec_cursor = seq_fps * 3600  # Start timeline at 01:00:00:00

    for idx, item in enumerate(items, start=1):
        in_frames = max(0, int(round(item.trim_in_sec * seq_fps)))
        out_sec = item.effective_out_sec if item.effective_out_sec > item.trim_in_sec else max(1.0, item.metadata.duration_sec)
        out_frames = max(in_frames + 1, int(round(out_sec * seq_fps)))
        dur_frames = out_frames - in_frames

        src_in = _frames_to_tc(in_frames, seq_fps)
        src_out = _frames_to_tc(out_frames, seq_fps)
        rec_in = _frames_to_tc(rec_cursor, seq_fps)
        rec_out = _frames_to_tc(rec_cursor + dur_frames, seq_fps)
        rec_cursor += dur_frames

        reel = re.sub(r"[^A-Za-z0-9_]", "", item.file_path.stem)[:8].upper() or f"CLIP{idx:03d}"
        stars_str = f"{item.rating}*" if item.rating > 0 else "-"
        lines.append(f"{idx:03d}  {reel:<8} AA/V  C        {src_in} {src_out} {rec_in} {rec_out}")
        lines.append(f"* FROM CLIP NAME: {item.filename}")
        lines.append(f"* SOURCE FILE: {item.file_path}")
        lines.append(
            f"* COMMENT: Stars={stars_str} | Profile={item.metadata.camera_profile.profile_name} | "
            f"Score={item.overall_score} | Note={item.user_note.strip() or '-'}"
        )
        for fb in item.feedbacks:
            lines.append(f"* FEEDBACK [{_fmt_ts(fb.timestamp_sec)} - {fb.category}]: {fb.text}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def export_fcp7_xml(items: Sequence[VideoAnalysisResult], out_path: Path, seq_name: str = "VideoPickLab_Selects") -> None:
    """
    Export production-grade FCP7 XML (xmeml v4) directly importable into Adobe Premiere Pro & DaVinci Resolve.
    Includes linked Video + Stereo Audio, Camera Profile Bins, Trim In/Out, and Color-Coded Feedback Markers.
    """
    from core.nle_bridge import export_premiere_xml_pro

    export_premiere_xml_pro(items, out_path, seq_name=seq_name, include_profile_bins=True)
