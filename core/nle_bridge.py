"""Bi-Directional NLE Round-Trip Bridge for v-Lap V1.1
Optimized specifically for:
- Adobe Premiere Pro 2022+ (2022, 2023, 2024, 2025, 2026+)
- DaVinci Resolve 19+ (19, 19.1, 20, 21+ — Free & Studio)

Capabilities:
1. Export -> Adobe Premiere Pro 2022+:
   - Production FCP7 XML (xmeml v4) with Sequence & File SMPTE Timecode, linked Video V1 + Stereo Audio A1/A2,
     <logginginfo> (Description, LogNote, ShotTake), Premiere 2022+ Label Colors, Camera Profile Bins,
     Color-Coded Timecoded Feedback Markers, and Graded Render Auto-Relink.
   - Premiere Pro 2022+ ExtendScript (.jsx) that auto-imports XML into a v-Lap bin, applies label colors,
     and opens the imported Sequence directly in the Timeline!
2. Export -> DaVinci Resolve 19+:
   - Native FCPXML 1.11 (.fcpxml) with colorSpace metadata, stereo audioLayout, Smart Bin Keywords, and Markers.
   - DaVinci Resolve 19+ RCM v2 (DaVinci Wide Gamut / Intermediate) Input Color Space mapping & Media Pool CSV.
   - Live API Push (Resolve Studio 19+) + 1-Click Utility Script Installer into Resolve's
     `Workspace -> Scripts -> Utility -> vLap_V1_1_Sync.py` (works on BOTH Resolve Free 19+ and Studio 19+!).
3. Import / Sync Back <- Adobe Premiere Pro 2022+ & DaVinci Resolve 19+:
   - Parses FCP7 XML (.xml), FCPXML 1.9–1.11 (.fcpxml), and CMX 3600 EDL (.edl).
   - Syncs edited order, exact trim In/Out points, and all NLE markers straight back into v-Lap!
"""

from __future__ import annotations

import csv
import ctypes
import datetime as dt
import json
import os
import re
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from core.models import CameraProfileInfo, ClipDecision, FeedbackItem, ProfileFamily, VideoAnalysisResult


@dataclass
class InstalledNLEs:
    premiere_exe: Optional[str] = None
    premiere_year: int = 0
    premiere_version: str = ""
    premiere_all: List[Tuple[str, str]] = field(default_factory=list)  # [(label, exe_path)]
    resolve_exe: Optional[str] = None
    resolve_version: str = ""
    resolve_major: int = 0
    resolve_script_modules: Optional[str] = None
    resolve_utility_scripts_dir: Optional[str] = None

    @property
    def premiere_supported(self) -> bool:
        return bool(self.premiere_exe) and (self.premiere_year == 0 or self.premiere_year >= 2022)

    @property
    def resolve_supported(self) -> bool:
        return bool(self.resolve_exe) and (self.resolve_major == 0 or self.resolve_major >= 19)

    @property
    def summary(self) -> str:
        parts = []
        if self.premiere_exe:
            v = f"v{self.premiere_version}" if self.premiere_version else (str(self.premiere_year) if self.premiere_year else "Installed")
            ok = "✓ 2022+" if self.premiere_supported else "⚠ <2022"
            parts.append(f"Premiere Pro {v} ({ok})")
        if self.resolve_exe:
            v = f"v{self.resolve_version}" if self.resolve_version else "Installed"
            ok = "✓ 19+" if self.resolve_supported else "⚠ <19"
            parts.append(f"DaVinci Resolve {v} ({ok})")
        return "  ·  ".join(parts) if parts else "Chưa phát hiện Premiere 2022+ / Resolve 19+ (vẫn xuất/nhập XML/FCPXML/EDL bình thường)"


@dataclass
class NLEImportSummary:
    source_format: str
    sequence_name: str
    ordered_clips: List[VideoAnalysisResult] = field(default_factory=list)
    matched_count: int = 0
    unmatched_names: List[str] = field(default_factory=list)
    synced_trims: int = 0
    imported_markers: int = 0


def _read_win_file_version(exe_path: Path) -> str:
    """Read Windows PE FileVersion without spawning PowerShell."""
    if os.name != "nt" or not exe_path.exists():
        return ""
    try:
        size = ctypes.windll.version.GetFileVersionInfoSizeW(str(exe_path), None)
        if not size:
            return ""
        buf = ctypes.create_string_buffer(size)
        if not ctypes.windll.version.GetFileVersionInfoW(str(exe_path), 0, size, buf):
            return ""
        val_ptr = ctypes.c_void_p()
        val_len = ctypes.c_uint()
        if ctypes.windll.version.VerQueryValueW(buf, "\\", ctypes.byref(val_ptr), ctypes.byref(val_len)):
            class VS_FIXEDFILEINFO(ctypes.Structure):
                _fields_ = [
                    ("dwSignature", ctypes.c_uint32),
                    ("dwStrucVersion", ctypes.c_uint32),
                    ("dwFileVersionMS", ctypes.c_uint32),
                    ("dwFileVersionLS", ctypes.c_uint32),
                    ("dwProductVersionMS", ctypes.c_uint32),
                    ("dwProductVersionLS", ctypes.c_uint32),
                ]

            ffi = ctypes.cast(val_ptr, ctypes.POINTER(VS_FIXEDFILEINFO)).contents
            ms, ls = ffi.dwProductVersionMS, ffi.dwProductVersionLS
            if ms == 0 and ls == 0:
                ms, ls = ffi.dwFileVersionMS, ffi.dwFileVersionLS
            return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"
    except Exception:
        pass
    return ""


def detect_installed_nles() -> InstalledNLEs:
    """Detect all installed Adobe Premiere Pro (2022+) and DaVinci Resolve (19+) installations."""
    info = InstalledNLEs()
    if os.name == "nt":
        adobe_root = Path("C:/Program Files/Adobe")
        if adobe_root.exists():
            cands = sorted(adobe_root.glob("Adobe Premiere Pro*/Adobe Premiere Pro.exe"), reverse=True)
            for c in cands:
                folder_name = c.parent.name
                m_yr = re.search(r"(20\d{2})", folder_name)
                yr = int(m_yr.group(1)) if m_yr else 0
                ver = _read_win_file_version(c)
                label = f"{folder_name} ({ver})" if ver else folder_name
                info.premiere_all.append((label, str(c)))
                if info.premiere_exe is None and (yr == 0 or yr >= 2022):
                    info.premiere_exe = str(c)
                    info.premiere_year = yr
                    info.premiere_version = ver or (str(yr) if yr else "")
            if info.premiere_exe is None and cands:
                info.premiere_exe = str(cands[0])
                info.premiere_version = _read_win_file_version(cands[0])

        resolve_exe = Path("C:/Program Files/Blackmagic Design/DaVinci Resolve/Resolve.exe")
        if resolve_exe.exists():
            info.resolve_exe = str(resolve_exe)
            ver = _read_win_file_version(resolve_exe)
            info.resolve_version = ver
            if ver:
                try:
                    info.resolve_major = int(ver.split(".")[0])
                except ValueError:
                    pass

        prog_data = Path(os.environ.get("PROGRAMDATA", "C:/ProgramData"))
        mod_dir = prog_data / "Blackmagic Design" / "DaVinci Resolve" / "Support" / "Developer" / "Scripting" / "Modules"
        if mod_dir.exists():
            info.resolve_script_modules = str(mod_dir)

        appdata = Path(os.environ.get("APPDATA", ""))
        if appdata.exists():
            util_dir = appdata / "Blackmagic Design" / "DaVinci Resolve" / "Support" / "Fusion" / "Scripts" / "Utility"
            info.resolve_utility_scripts_dir = str(util_dir)
    return info


# ==================== CAMERA PROFILE -> RESOLVE 19+ RCM v2 INPUT COLOR SPACE & NLE COLORS ====================

def resolve_input_color_space(prof: CameraProfileInfo) -> str:
    """Map detected Camera Color Profile to exact DaVinci Resolve 19+ RCM v2 Input Color Space."""
    low = prof.profile_name.lower()
    if "s-log3" in low and "cine" in low:
        return "S-Gamut3.Cine/S-Log3"
    if "s-log3" in low:
        return "S-Gamut3/S-Log3"
    if "s-log2" in low:
        return "S-Gamut/S-Log2"
    if "c-log3" in low:
        return "Canon Cinema Gamut/Canon Log 3"
    if "c-log2" in low:
        return "Canon Cinema Gamut/Canon Log 2"
    if "c-log" in low:
        return "Canon Cinema Gamut/Canon Log"
    if "d-log m" in low:
        return "Rec.709 (Scene)"  # Resolve 19+: apply DJI D-Log M to Rec.709 LUT on node 1
    if "d-log" in low:
        return "DJI D-Gamut/D-Log"
    if "v-log" in low:
        return "Panasonic V-Gamut/V-Log"
    if "n-log" in low:
        return "Rec.2020/Nikon N-Log"
    if "f-log2" in low:
        return "F-Gamut/F-Log2"
    if "f-log" in low:
        return "F-Gamut/F-Log"
    if "apple log" in low:
        return "Apple Log"
    if "logc4" in low:
        return "ARRI Wide Gamut 4/LogC4"
    if "logc3" in low or "arri" in low:
        return "ARRI Wide Gamut 3/LogC3"
    if "redlog" in low or "red raw" in low:
        return "REDWideGamutRGB/Log3G10"
    if "bmd" in low or "blackmagic" in low:
        return "Blackmagic Design Wide Gamut Gen 4/5"
    if "gp-log" in low:
        return "GoPro Protune Native"
    if prof.profile_family == ProfileFamily.HLG:
        return "Rec.2100 HLG (Scene)"
    if prof.profile_family == ProfileFamily.PQ_HDR:
        return "Rec.2100 ST2084 (Scene)"
    if prof.profile_family == ProfileFamily.REC2020_SDR:
        return "Rec.2020 (Scene)"
    return "Rec.709 (Scene)"


def nle_clip_colors(prof: CameraProfileInfo, rating: int = 0) -> Tuple[str, str, int]:
    """Return (premiere_label2_name, resolve_clip_color_name, premiere_jsx_color_index)."""
    low = prof.profile_name.lower()
    if "s-log" in low:
        return ("Violet", "Purple", 0)
    if "c-log" in low:
        return ("Mango", "Orange", 7)
    if "d-log" in low:
        return ("Teal", "Teal", 10)
    if "v-log" in low:
        return ("Magenta", "Pink", 11)
    if "n-log" in low:
        return ("Yellow", "Yellow", 15)
    if "f-log" in low:
        return ("Forest", "Green", 9)
    if "apple log" in low:
        return ("Blue", "Navy", 13)
    if prof.profile_family in (ProfileFamily.HLG, ProfileFamily.PQ_HDR):
        return ("Tan", "Apricot", 12)
    if prof.profile_family == ProfileFamily.RAW:
        return ("Rose", "Chocolate", 4)
    if rating >= 5:
        return ("Yellow", "Yellow", 15)
    return ("Iris", "Blue", 1)


def _feedback_marker_color(category: str) -> Tuple[str, Tuple[int, int, int]]:
    cat = (category or "").lower()
    if "màu" in cat:
        return ("Purple", (168, 85, 247))
    if "nét" in cat or "rung" in cat:
        return ("Red", (239, 68, 68))
    if "âm thanh" in cat:
        return ("Cyan", (6, 182, 212))
    if "dựng" in cat or "cắt" in cat:
        return ("Yellow", (234, 179, 8))
    if "khách" in cat:
        return ("Green", (34, 197, 94))
    return ("Blue", (59, 130, 246))


def _resolve_timebase(fps: float) -> Tuple[int, str, str]:
    if abs(fps - 23.976) < 0.1:
        return 24, "TRUE", "1001/24000s"
    if abs(fps - 24.0) < 0.1:
        return 24, "FALSE", "100/2400s"
    if abs(fps - 25.0) < 0.1:
        return 25, "FALSE", "100/2500s"
    if abs(fps - 29.97) < 0.1:
        return 30, "TRUE", "1001/30000s"
    if abs(fps - 30.0) < 0.1:
        return 30, "FALSE", "100/3000s"
    if abs(fps - 50.0) < 0.2:
        return 50, "FALSE", "100/5000s"
    if abs(fps - 59.94) < 0.2:
        return 60, "TRUE", "1001/60000s"
    if abs(fps - 60.0) < 0.2:
        return 60, "FALSE", "100/6000s"
    return 25, "FALSE", "100/2500s"


def _fcpxml_colorspace_attr(items: Sequence[VideoAnalysisResult]) -> str:
    """Resolve 19+ FCPXML 1.11 sequence colorSpace attribute."""
    if any(i.metadata.camera_profile.profile_family == ProfileFamily.HLG for i in items):
        return "9-18-9 (Rec. 2020 HLG)"
    if any(i.metadata.camera_profile.profile_family == ProfileFamily.PQ_HDR for i in items):
        return "9-16-9 (Rec. 2020 PQ)"
    return "1-1-1 (Rec. 709)"


def _file_url_fcp7(path: Path) -> str:
    posix = path.resolve().as_posix()
    encoded = urllib.parse.quote(posix, safe="/:")
    return f"file://localhost/{encoded.lstrip('/')}"


def _file_url_fcpxml(path: Path) -> str:
    posix = path.resolve().as_posix()
    encoded = urllib.parse.quote(posix, safe="/:")
    return f"file:///{encoded.lstrip('/')}"


# ==================== GRADED RENDER RELINK (RESOLVE 19+ -> PREMIERE 2022+) ====================

_MEDIA_EXTS = {".mov", ".mp4", ".mxf", ".mkv", ".avi", ".braw", ".r3d"}


def find_relinked_media(original_path: Path, relink_folder: Optional[Path]) -> Path:
    if not relink_folder or not relink_folder.exists():
        return original_path
    exact = relink_folder / original_path.name
    if exact.exists():
        return exact
    stem_low = original_path.stem.lower()
    candidates = [p for p in relink_folder.rglob("*") if p.is_file() and p.suffix.lower() in _MEDIA_EXTS]
    for c in candidates:
        if c.stem.lower() == stem_low:
            return c
    for c in candidates:
        cl = c.stem.lower()
        if cl.endswith(f"_{stem_low}") or cl.startswith(f"{stem_low}_") or stem_low in cl:
            return c
    return original_path


# ==================== 1. PREMIERE PRO 2022+ PRODUCTION FCP7 XML ====================

def export_premiere_xml_pro(
    items: Sequence[VideoAnalysisResult],
    out_path: Path,
    seq_name: str = "vLap_V1_1_RoundTrip",
    include_profile_bins: bool = True,
    relink_graded_folder: Optional[Path] = None,
) -> Tuple[int, int]:
    """
    Export production FCP7 XML (xmeml v4) tuned for Adobe Premiere Pro 2022–2026+ & DaVinci Resolve 19+:
    - Sequence & File SMPTE <timecode> blocks (prevents Premiere 2022+ timecode/audio drift)
    - Linked Video V1 + Stereo Audio A1/A2
    - <logginginfo> (Description, LogNote, ShotTake) populated straight into Premiere Metadata Panel
    - Premiere 2022+ Label Colors + Camera Profile Bins + Color-Coded Feedback Markers
    - Optional Resolve Graded Render Auto-Relink
    """
    xmeml = ET.Element("xmeml", version="4")
    project = ET.SubElement(xmeml, "project")
    ET.SubElement(project, "name").text = seq_name
    proj_children = ET.SubElement(project, "children")

    fps0 = items[0].metadata.fps if items and items[0].metadata.fps > 0 else 25.0
    timebase, ntsc, _ = _resolve_timebase(fps0)
    seq_w = items[0].metadata.width if items and items[0].metadata.width > 0 else 1920
    seq_h = items[0].metadata.height if items and items[0].metadata.height > 0 else 1080

    seq = ET.SubElement(proj_children, "sequence", id="seq-vlap-v11")
    ET.SubElement(seq, "name").text = seq_name
    rate = ET.SubElement(seq, "rate")
    ET.SubElement(rate, "timebase").text = str(timebase)
    ET.SubElement(rate, "ntsc").text = ntsc

    # Premiere Pro 2022+ standard 01:00:00:00 sequence start timecode
    seq_tc = ET.SubElement(seq, "timecode")
    tc_r = ET.SubElement(seq_tc, "rate")
    ET.SubElement(tc_r, "timebase").text = str(timebase)
    ET.SubElement(tc_r, "ntsc").text = ntsc
    ET.SubElement(seq_tc, "string").text = "01:00:00:00"
    ET.SubElement(seq_tc, "frame").text = str(timebase * 3600)
    ET.SubElement(seq_tc, "displayformat").text = "NDF"

    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    v_fmt = ET.SubElement(video, "format")
    v_sc = ET.SubElement(v_fmt, "samplecharacteristics")
    ET.SubElement(v_sc, "width").text = str(seq_w)
    ET.SubElement(v_sc, "height").text = str(seq_h)
    ET.SubElement(v_sc, "anamorphic").text = "FALSE"
    ET.SubElement(v_sc, "pixelaspectratio").text = "square"
    ET.SubElement(v_sc, "fielddominance").text = "none"
    v_track = ET.SubElement(video, "track")

    audio = ET.SubElement(media, "audio")
    ET.SubElement(audio, "numOutputChannels").text = "2"
    a_fmt = ET.SubElement(audio, "format")
    a_sc = ET.SubElement(a_fmt, "samplecharacteristics")
    ET.SubElement(a_sc, "depth").text = "16"
    ET.SubElement(a_sc, "samplerate").text = "48000"
    a_track_l = ET.SubElement(audio, "track")
    a_track_r = ET.SubElement(audio, "track")

    timeline_pos = 0
    relinked_count = 0
    defined_files: Dict[str, str] = {}
    bins_map: Dict[str, List[Tuple[VideoAnalysisResult, Path, str, int]]] = {}

    for idx, item in enumerate(items, start=1):
        actual_path = find_relinked_media(item.file_path, relink_graded_folder)
        if actual_path != item.file_path:
            relinked_count += 1

        full_frames = max(timebase, int(round(max(1.0, item.metadata.duration_sec) * timebase)))
        in_frames = max(0, min(full_frames - 1, int(round(item.trim_in_sec * timebase))))
        out_sec = item.effective_out_sec if item.effective_out_sec > item.trim_in_sec else max(1.0, item.metadata.duration_sec)
        out_frames = max(in_frames + 1, min(full_frames, int(round(out_sec * timebase))))
        clip_dur = out_frames - in_frames

        file_key = str(actual_path.resolve())
        file_id = defined_files.get(file_key)
        first_file_def = file_id is None
        if first_file_def:
            file_id = f"file-{idx}"
            defined_files[file_key] = file_id

        v_id = f"clipitem-v-{idx}"
        a1_id = f"clipitem-a1-{idx}"
        a2_id = f"clipitem-a2-{idx}"
        prem_label, _res_col, _jsx_idx = nle_clip_colors(item.metadata.camera_profile, item.rating)
        cst_name = resolve_input_color_space(item.metadata.camera_profile)
        stars_txt = ("★" * item.rating) if item.rating > 0 else "NoStar"

        ci = ET.SubElement(v_track, "clipitem", id=v_id)
        ET.SubElement(ci, "masterclipid").text = f"masterclip-{idx}"
        ET.SubElement(ci, "name").text = actual_path.name
        ET.SubElement(ci, "enabled").text = "TRUE"
        ET.SubElement(ci, "duration").text = str(full_frames)
        cr = ET.SubElement(ci, "rate")
        ET.SubElement(cr, "timebase").text = str(timebase)
        ET.SubElement(cr, "ntsc").text = ntsc
        ET.SubElement(ci, "start").text = str(timeline_pos)
        ET.SubElement(ci, "end").text = str(timeline_pos + clip_dur)
        ET.SubElement(ci, "in").text = str(in_frames)
        ET.SubElement(ci, "out").text = str(out_frames)

        # Premiere Pro 2022+ Project Panel / Metadata Panel columns!
        log_el = ET.SubElement(ci, "logginginfo")
        ET.SubElement(log_el, "description").text = item.user_note.strip() or f"{item.metadata.camera_profile.short_badge} | AI {item.overall_score:.0f}"
        ET.SubElement(log_el, "scene").text = item.metadata.camera_profile.profile_name
        ET.SubElement(log_el, "shottake").text = f"S{idx:03d}"
        ET.SubElement(log_el, "lognote").text = f"CST={cst_name} | Stars={stars_txt} | {', '.join(item.scene_tags)}"

        labels = ET.SubElement(ci, "labels")
        ET.SubElement(labels, "label2").text = prem_label

        if first_file_def:
            f_el = ET.SubElement(ci, "file", id=file_id)
            ET.SubElement(f_el, "name").text = actual_path.name
            ET.SubElement(f_el, "pathurl").text = _file_url_fcp7(actual_path)
            ET.SubElement(f_el, "duration").text = str(full_frames)
            fr = ET.SubElement(f_el, "rate")
            ET.SubElement(fr, "timebase").text = str(timebase)
            ET.SubElement(fr, "ntsc").text = ntsc
            ftc = ET.SubElement(f_el, "timecode")
            ftcr = ET.SubElement(ftc, "rate")
            ET.SubElement(ftcr, "timebase").text = str(timebase)
            ET.SubElement(ftcr, "ntsc").text = ntsc
            ET.SubElement(ftc, "string").text = "00:00:00:00"
            ET.SubElement(ftc, "frame").text = "0"
            ET.SubElement(ftc, "displayformat").text = "NDF"
            fm = ET.SubElement(f_el, "media")
            fv = ET.SubElement(fm, "video")
            fv_sc = ET.SubElement(fv, "samplecharacteristics")
            ET.SubElement(fv_sc, "width").text = str(item.metadata.width or seq_w)
            ET.SubElement(fv_sc, "height").text = str(item.metadata.height or seq_h)
            if item.metadata.has_audio:
                fa = ET.SubElement(fm, "audio")
                ET.SubElement(fa, "channelcount").text = str(max(1, min(2, item.metadata.audio_channels or 2)))
        else:
            ET.SubElement(ci, "file", id=file_id)

        m0 = ET.SubElement(ci, "marker")
        ET.SubElement(m0, "name").text = f"{stars_txt} | {item.metadata.camera_profile.short_badge} | CST: {cst_name}"
        ET.SubElement(m0, "comment").text = (
            f"Note: {item.user_note.strip() or '-'} | "
            f"Resolve 19+ Input Color Space: {cst_name} | "
            f"AI Score: {item.overall_score:.0f}/100"
        )
        ET.SubElement(m0, "in").text = str(in_frames)
        ET.SubElement(m0, "out").text = "-1"

        for fb in item.feedbacks:
            _col_name, (r, g, b) = _feedback_marker_color(fb.category)
            fm_el = ET.SubElement(ci, "marker")
            ET.SubElement(fm_el, "name").text = f"[{fb.category}]"
            ET.SubElement(fm_el, "comment").text = fb.text
            fb_frame = int(round(fb.timestamp_sec * timebase)) if fb.timestamp_sec is not None else in_frames
            ET.SubElement(fm_el, "in").text = str(max(0, fb_frame))
            ET.SubElement(fm_el, "out").text = "-1"
            col_el = ET.SubElement(fm_el, "color")
            ET.SubElement(col_el, "alpha").text = "255"
            ET.SubElement(col_el, "red").text = str(r)
            ET.SubElement(col_el, "green").text = str(g)
            ET.SubElement(col_el, "blue").text = str(b)

        if item.metadata.has_audio:
            ch_count = max(1, min(2, item.metadata.audio_channels or 2))
            audio_tracks = [(a_track_l, a1_id, 1)]
            if ch_count >= 2:
                audio_tracks.append((a_track_r, a2_id, 2))

            for t_idx, aid in enumerate([x[1] for x in audio_tracks], start=1):
                lnk = ET.SubElement(ci, "link")
                ET.SubElement(lnk, "linkclipref").text = aid
                ET.SubElement(lnk, "mediatype").text = "audio"
                ET.SubElement(lnk, "trackindex").text = str(t_idx)
                ET.SubElement(lnk, "clipindex").text = str(idx)

            for trk_el, aid, ch_num in audio_tracks:
                aci = ET.SubElement(trk_el, "clipitem", id=aid)
                ET.SubElement(aci, "masterclipid").text = f"masterclip-{idx}"
                ET.SubElement(aci, "name").text = actual_path.name
                ET.SubElement(aci, "enabled").text = "TRUE"
                ET.SubElement(aci, "duration").text = str(full_frames)
                acr = ET.SubElement(aci, "rate")
                ET.SubElement(acr, "timebase").text = str(timebase)
                ET.SubElement(acr, "ntsc").text = ntsc
                ET.SubElement(aci, "start").text = str(timeline_pos)
                ET.SubElement(aci, "end").text = str(timeline_pos + clip_dur)
                ET.SubElement(aci, "in").text = str(in_frames)
                ET.SubElement(aci, "out").text = str(out_frames)
                ET.SubElement(aci, "file", id=file_id)
                st = ET.SubElement(aci, "sourcetrack")
                ET.SubElement(st, "mediatype").text = "audio"
                ET.SubElement(st, "trackindex").text = str(ch_num)
                lnk_v = ET.SubElement(aci, "link")
                ET.SubElement(lnk_v, "linkclipref").text = v_id
                ET.SubElement(lnk_v, "mediatype").text = "video"
                ET.SubElement(lnk_v, "trackindex").text = "1"
                ET.SubElement(lnk_v, "clipindex").text = str(idx)

        bins_map.setdefault(item.metadata.camera_profile.profile_name, []).append((item, actual_path, file_id, full_frames))
        timeline_pos += clip_dur

    ET.SubElement(seq, "duration").text = str(timeline_pos)

    if include_profile_bins and bins_map:
        root_bin = ET.SubElement(proj_children, "bin")
        ET.SubElement(root_bin, "name").text = "vLap_By_ColorProfile"
        rb_children = ET.SubElement(root_bin, "children")
        for prof_name, entries in bins_map.items():
            b_el = ET.SubElement(rb_children, "bin")
            ET.SubElement(b_el, "name").text = prof_name
            b_children = ET.SubElement(b_el, "children")
            for b_idx, (it, ap, fid, fframes) in enumerate(entries, start=1):
                clip_el = ET.SubElement(b_children, "clip", id=f"binclip-{prof_name[:8]}-{b_idx}")
                ET.SubElement(clip_el, "name").text = ap.name
                ET.SubElement(clip_el, "duration").text = str(fframes)
                bcr = ET.SubElement(clip_el, "rate")
                ET.SubElement(bcr, "timebase").text = str(timebase)
                ET.SubElement(bcr, "ntsc").text = ntsc
                bm = ET.SubElement(clip_el, "media")
                bv = ET.SubElement(bm, "video")
                bvt = ET.SubElement(bv, "track")
                bvci = ET.SubElement(bvt, "clipitem", id=f"bin-ci-{prof_name[:8]}-{b_idx}")
                ET.SubElement(bvci, "name").text = ap.name
                ET.SubElement(bvci, "duration").text = str(fframes)
                ET.SubElement(bvci, "file", id=fid)

    ET.indent(xmeml, space="  ")
    ET.ElementTree(xmeml).write(str(out_path), encoding="utf-8", xml_declaration=True)
    return len(items), relinked_count


# ==================== 2. NATIVE DAVINCI RESOLVE 19+ FCPXML 1.11 ====================

def _sec_to_fcpxml_time(sec: float, timebase: int) -> str:
    frames = max(0, int(round(max(0.0, sec) * timebase)))
    return f"{frames * 100}/{timebase * 100}s"


def export_resolve_fcpxml(
    items: Sequence[VideoAnalysisResult],
    out_path: Path,
    project_name: str = "vLap_V1_1_Resolve19_Grade",
    relink_graded_folder: Optional[Path] = None,
) -> int:
    """Export native FCPXML 1.11 optimized for DaVinci Resolve 19 / 20 / 21+ Edit & Color Grading."""
    fps0 = items[0].metadata.fps if items and items[0].metadata.fps > 0 else 25.0
    timebase, _ntsc, frame_dur = _resolve_timebase(fps0)
    seq_w = items[0].metadata.width if items and items[0].metadata.width > 0 else 1920
    seq_h = items[0].metadata.height if items and items[0].metadata.height > 0 else 1080
    cs_attr = _fcpxml_colorspace_attr(items)

    fcpxml = ET.Element("fcpxml", version="1.11")
    resources = ET.SubElement(fcpxml, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{seq_h}p{timebase}",
        frameDuration=frame_dur,
        width=str(seq_w),
        height=str(seq_h),
        colorSpace=cs_attr,
    )

    asset_ids: List[Tuple[str, Path, VideoAnalysisResult]] = []
    for idx, item in enumerate(items, start=1):
        actual_path = find_relinked_media(item.file_path, relink_graded_folder)
        aid = f"r{idx + 1}"
        asset = ET.SubElement(
            resources,
            "asset",
            id=aid,
            name=actual_path.name,
            start="0s",
            duration=_sec_to_fcpxml_time(max(1.0, item.metadata.duration_sec), timebase),
            hasVideo="1",
            hasAudio=("1" if item.metadata.has_audio else "0"),
            format="r1",
            audioSources=("1" if item.metadata.has_audio else "0"),
            audioChannels=(str(max(1, item.metadata.audio_channels)) if item.metadata.has_audio else "0"),
        )
        ET.SubElement(asset, "media-rep", kind="original-media", src=_file_url_fcpxml(actual_path))
        asset_ids.append((aid, actual_path, item))

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", name="vLap_V1_1_Import")
    proj = ET.SubElement(event, "project", name=project_name)

    total_frames = 0
    spine_clips = []
    for aid, actual_path, item in asset_ids:
        in_f = max(0, int(round(item.trim_in_sec * timebase)))
        out_sec = item.effective_out_sec if item.effective_out_sec > item.trim_in_sec else max(1.0, item.metadata.duration_sec)
        out_f = max(in_f + 1, int(round(out_sec * timebase)))
        dur_f = out_f - in_f
        spine_clips.append((aid, actual_path, item, total_frames, in_f, dur_f))
        total_frames += dur_f

    seq = ET.SubElement(
        proj,
        "sequence",
        format="r1",
        duration=f"{total_frames * 100}/{timebase * 100}s",
        tcStart="3600s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = ET.SubElement(seq, "spine")

    for aid, actual_path, item, offset_f, start_f, dur_f in spine_clips:
        ac = ET.SubElement(
            spine,
            "asset-clip",
            ref=aid,
            name=actual_path.name,
            offset=f"{(offset_f + 3600 * timebase) * 100}/{timebase * 100}s",
            start=f"{start_f * 100}/{timebase * 100}s",
            duration=f"{dur_f * 100}/{timebase * 100}s",
            format="r1",
        )
        if item.user_note.strip():
            ET.SubElement(ac, "note").text = item.user_note.strip()

        cst = resolve_input_color_space(item.metadata.camera_profile)
        kw_list = [item.metadata.camera_profile.profile_name, f"CST:{cst}"]
        if item.rating > 0:
            kw_list.append(f"{item.rating}-Star")
        ET.SubElement(
            ac,
            "keyword",
            start=f"{start_f * 100}/{timebase * 100}s",
            duration=f"{dur_f * 100}/{timebase * 100}s",
            value=", ".join(kw_list),
        )

        for fb in item.feedbacks:
            fb_f = int(round(fb.timestamp_sec * timebase)) if fb.timestamp_sec is not None else start_f
            ET.SubElement(
                ac,
                "marker",
                start=f"{max(0, fb_f) * 100}/{timebase * 100}s",
                duration=frame_dur,
                value=f"[{fb.category}] {fb.text}",
            )

    ET.indent(fcpxml, space="  ")
    xml_bytes = ET.tostring(fcpxml, encoding="utf-8", xml_declaration=True)
    text = xml_bytes.decode("utf-8").replace("?>", "?>\n<!DOCTYPE fcpxml>", 1)
    out_path.write_text(text, encoding="utf-8")
    return len(items)


# ==================== 3. DAVINCI RESOLVE 19+ COLOR CSV, SCRIPT & LIVE PUSH ====================

def export_resolve_color_csv(items: Sequence[VideoAnalysisResult], out_path: Path) -> None:
    """Export DaVinci Resolve 19+ Media Pool Metadata CSV with RCM v2 Input Color Space."""
    headers = [
        "File Name",
        "Clip Directory",
        "Input Color Space",
        "Clip Color",
        "Keywords",
        "Comments",
        "Good Take",
        "Camera #",
        "Shot",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for idx, item in enumerate(items, start=1):
            prof = item.metadata.camera_profile
            cst = resolve_input_color_space(prof)
            _prem_col, res_col, _j = nle_clip_colors(prof, item.rating)
            kws = [prof.profile_name, prof.profile_family.value]
            if item.rating > 0:
                kws.append(f"{item.rating}Star")
            kws.extend(item.scene_tags[:3])
            fb_summary = " | ".join(f"[{fb.category}] {fb.text}" for fb in item.feedbacks)
            comment = " ; ".join(x for x in (item.user_note.strip(), fb_summary) if x)
            good_take = "1" if (item.decision == ClipDecision.PICKED or item.rating >= 4) else "0"
            w.writerow([
                item.filename,
                str(item.file_path.parent),
                cst,
                res_col,
                ", ".join(kws),
                comment,
                good_take,
                prof.camera_make or "CamA",
                f"S{idx:03d}",
            ])


def _build_resolve_payload(items: Sequence[VideoAnalysisResult]) -> List[dict]:
    payload = []
    for item in items:
        prof = item.metadata.camera_profile
        _pcol, rcol, _j = nle_clip_colors(prof, item.rating)
        payload.append({
            "path": str(item.file_path.resolve()),
            "profile": prof.profile_name,
            "cst": resolve_input_color_space(prof),
            "color": rcol,
            "rating": item.rating,
            "good_take": (item.decision == ClipDecision.PICKED or item.rating >= 4),
            "note": item.user_note.strip(),
            "fps": item.metadata.fps or 25.0,
            "in_sec": item.trim_in_sec,
            "out_sec": item.effective_out_sec,
            "feedbacks": [
                {
                    "ts": fb.timestamp_sec,
                    "cat": fb.category,
                    "text": fb.text,
                    "color": _feedback_marker_color(fb.category)[0],
                }
                for fb in item.feedbacks
            ],
        })
    return payload


def export_resolve_sync_script(
    items: Sequence[VideoAnalysisResult],
    out_script_path: Path,
    timeline_name: str = "vLap_V1_1_Resolve19_Timeline",
    enable_dwg_rcm: bool = True,
) -> None:
    """
    Generate DaVinci Resolve 19+ Python Sync & Color Grading Script (.py).
    Works in BOTH Resolve Free 19+ (via Workspace -> Scripts -> Utility) and Resolve Studio 19+!
    Configures DaVinci Wide Gamut RCM v2 (optional), Profile Bins, Input Color Space, Clip Colors & Markers!
    """
    payload = _build_resolve_payload(items)
    out_script_path.parent.mkdir(parents=True, exist_ok=True)

    script_body = f'''"""Auto-generated DaVinci Resolve 19+ Sync & Color Grading Script by v-Lap V1.1.
Run inside DaVinci Resolve 19/20/21+: Workspace -> Scripts -> Utility -> vLap_V1_1_Sync
"""
import json

TIMELINE_NAME = {json.dumps(timeline_name, ensure_ascii=False)}
ENABLE_DWG_RCM = {repr(bool(enable_dwg_rcm))}
CLIPS = json.loads({json.dumps(json.dumps(payload, ensure_ascii=False))})


def run_in_resolve(resolve_app=None):
    if resolve_app is None:
        # Inside Resolve Workspace -> Scripts, `resolve` global is injected automatically!
        resolve_app = globals().get("resolve")
    if resolve_app is None:
        try:
            import DaVinciResolveScript as dvr
            resolve_app = dvr.scriptapp("Resolve")
        except Exception as exc:
            print("[v-Lap V1.1] Khong ket noi duoc DaVinci Resolve API:", exc)
            return False
    if resolve_app is None:
        print("[v-Lap V1.1] Hay mo DaVinci Resolve 19+ truoc khi chay script.")
        return False

    pm = resolve_app.GetProjectManager()
    project = pm.GetCurrentProject()
    if not project:
        print("[v-Lap V1.1] Chua mo Project nao trong DaVinci Resolve.")
        return False

    # Optional: Configure Resolve 19+ DaVinci Wide Gamut / Intermediate RCM v2
    if ENABLE_DWG_RCM:
        try:
            project.SetSetting("colorScienceMode", "davinciYRGBColorManagedv2")
            project.SetSetting("rcmPresetMode", "Custom")
            project.SetSetting("colorSpaceTimeline", "DaVinci WG/Intermediate")
            project.SetSetting("colorSpaceOutput", "Rec.709 Gamma 2.4")
        except Exception:
            pass

    mp = project.GetMediaPool()
    root_folder = mp.GetRootFolder()
    parent_bin = mp.AddSubFolder(root_folder, "vLap_V1_1_Sync") or root_folder
    profile_bins = {{}}
    append_specs = []

    for c in CLIPS:
        prof = c["profile"]
        if prof not in profile_bins:
            profile_bins[prof] = mp.AddSubFolder(parent_bin, prof) or parent_bin
        mp.SetCurrentFolder(profile_bins[prof])
        imported = mp.ImportMedia([c["path"]])
        if not imported:
            continue
        mpi = imported[0]
        mpi.SetClipProperty("Input Color Space", c["cst"])
        mpi.SetClipColor(c["color"])
        if c["note"]:
            mpi.SetMetadata("Comments", c["note"])
        if c.get("good_take"):
            mpi.SetMetadata("Good Take", "1")
        kws = [prof, f"CST:{{c['cst']}}"]
        if c["rating"] > 0:
            kws.append(f"{{c['rating']}}Star")
        mpi.SetMetadata("Keywords", ", ".join(kws))

        fps = float(c["fps"] or 25.0)
        start_f = int(round(float(c["in_sec"]) * fps))
        end_f = max(start_f + 1, int(round(float(c["out_sec"]) * fps)))
        for fb in c["feedbacks"]:
            fb_f = int(round(float(fb["ts"]) * fps)) if fb["ts"] is not None else start_f
            mpi.AddMarker(fb_f, fb["color"], f"[{{fb['cat']}}]", fb["text"], 1)

        append_specs.append({{"mediaPoolItem": mpi, "startFrame": start_f, "endFrame": end_f}})

    if append_specs:
        mp.SetCurrentFolder(parent_bin)
        tl = mp.CreateEmptyTimeline(TIMELINE_NAME)
        if tl:
            mp.AppendToTimeline(append_specs)
            project.SetCurrentTimeline(tl)
            print(f"[v-Lap V1.1] Da dong bo thanh cong {{len(append_specs)}} clip vao '{{TIMELINE_NAME}}'!")
            return True
    return False


if __name__ == "__main__":
    run_in_resolve()
'''
    out_script_path.write_text(script_body, encoding="utf-8")


def install_resolve_utility_script(
    items: Sequence[VideoAnalysisResult],
    nles: InstalledNLEs,
    timeline_name: str = "vLap_V1_1_Resolve19_Timeline",
    enable_dwg_rcm: bool = True,
) -> Tuple[bool, str]:
    """
    Install the generated sync script straight into DaVinci Resolve 19+'s Utility Scripts folder
    so it appears in `Workspace -> Scripts -> Utility -> vLap_V1_1_Sync` (works on Resolve FREE & Studio!).
    """
    if not nles.resolve_utility_scripts_dir:
        return False, "Không xác định được thư mục Utility Scripts của DaVinci Resolve."
    target = Path(nles.resolve_utility_scripts_dir) / "vLap_V1_1_Sync.py"
    try:
        export_resolve_sync_script(items, target, timeline_name=timeline_name, enable_dwg_rcm=enable_dwg_rcm)
        return True, (
            f"Đã cài đặt thành công vào menu DaVinci Resolve 19+!\n"
            f"File: {target}\n\n"
            "Mở DaVinci Resolve → chọn Workspace → Scripts → Utility → vLap_V1_1_Sync để tự động dựng Bin, "
            "gán Input Color Space (RCM v2), Clip Color và toàn bộ Feedback Markers (dùng được cho cả bản Free & Studio!)."
        )
    except Exception as exc:
        return False, str(exc)


def push_live_to_resolve(
    items: Sequence[VideoAnalysisResult],
    nles: InstalledNLEs,
    timeline_name: str = "vLap_V1_1_Resolve19_Timeline",
    enable_dwg_rcm: bool = True,
) -> Tuple[bool, str]:
    """Attempt live external API push straight into a running DaVinci Resolve 19+ Studio instance."""
    if not nles.resolve_script_modules:
        return False, "Không tìm thấy thư viện DaVinci Resolve Scripting API trên máy."
    if nles.resolve_script_modules not in sys.path:
        sys.path.append(nles.resolve_script_modules)
    try:
        import DaVinciResolveScript as dvr  # type: ignore

        resolve_app = dvr.scriptapp("Resolve")
        if resolve_app is None:
            return False, (
                "Không kết nối được Resolve Live API (Resolve chưa mở hoặc đang dùng bản Free không bật External Scripting).\n"
                "Mẹo: Dùng nút 'Cài vào Menu Scripts Resolve 19+' để chạy 1-click ngay trong Workspace → Scripts của bản Free!"
            )
        pm = resolve_app.GetProjectManager()
        project = pm.GetCurrentProject()
        if not project:
            return False, "Chưa có Project nào đang mở trong DaVinci Resolve."

        if enable_dwg_rcm:
            try:
                project.SetSetting("colorScienceMode", "davinciYRGBColorManagedv2")
                project.SetSetting("rcmPresetMode", "Custom")
                project.SetSetting("colorSpaceTimeline", "DaVinci WG/Intermediate")
                project.SetSetting("colorSpaceOutput", "Rec.709 Gamma 2.4")
            except Exception:
                pass

        mp = project.GetMediaPool()
        root_folder = mp.GetRootFolder()
        parent_bin = mp.AddSubFolder(root_folder, "vLap_V1_1_Sync") or root_folder
        profile_bins = {}
        append_specs = []
        for item in items:
            prof = item.metadata.camera_profile
            pname = prof.profile_name
            if pname not in profile_bins:
                profile_bins[pname] = mp.AddSubFolder(parent_bin, pname) or parent_bin
            mp.SetCurrentFolder(profile_bins[pname])
            imported = mp.ImportMedia([str(item.file_path.resolve())])
            if not imported:
                continue
            mpi = imported[0]
            cst = resolve_input_color_space(prof)
            _pc, rc, _j = nle_clip_colors(prof, item.rating)
            mpi.SetClipProperty("Input Color Space", cst)
            mpi.SetClipColor(rc)
            if item.user_note.strip():
                mpi.SetMetadata("Comments", item.user_note.strip())
            if item.decision == ClipDecision.PICKED or item.rating >= 4:
                mpi.SetMetadata("Good Take", "1")
            fps = float(item.metadata.fps or 25.0)
            s_f = int(round(item.trim_in_sec * fps))
            e_f = max(s_f + 1, int(round(item.effective_out_sec * fps)))
            for fb in item.feedbacks:
                fb_f = int(round(fb.timestamp_sec * fps)) if fb.timestamp_sec is not None else s_f
                mpi.AddMarker(fb_f, _feedback_marker_color(fb.category)[0], f"[{fb.category}]", fb.text, 1)
            append_specs.append({"mediaPoolItem": mpi, "startFrame": s_f, "endFrame": e_f})

        if append_specs:
            mp.SetCurrentFolder(parent_bin)
            tl = mp.CreateEmptyTimeline(timeline_name)
            if tl:
                mp.AppendToTimeline(append_specs)
                project.SetCurrentTimeline(tl)
                return True, f"Đã đẩy trực tiếp {len(append_specs)} clip + RCM v2 Input Color Space + Markers vào DaVinci Resolve 19+!"
        return False, "Không thể tạo timeline trong DaVinci Resolve."
    except Exception as exc:
        return False, f"Lỗi kết nối Resolve API: {exc}"


def export_premiere_jsx_helper(
    xml_path: Path,
    out_jsx_path: Path,
    items: Optional[Sequence[VideoAnalysisResult]] = None,
    seq_name: str = "vLap_V1_1_RoundTrip",
) -> None:
    """
    Generate an Adobe Premiere Pro 2022–2026+ ExtendScript (.jsx) that:
    - Creates a dedicated `vLap_V1_1` bin,
    - Imports the round-trip XML,
    - Applies Premiere Color Labels by Camera Profile,
    - Automatically opens the imported Sequence in the Timeline!
    """
    escaped_xml = str(xml_path.resolve()).replace("\\", "\\\\")
    label_map = {}
    if items:
        for it in items:
            _pn, _rn, idx = nle_clip_colors(it.metadata.camera_profile, it.rating)
            label_map[it.filename.lower()] = idx

    jsx = f"""// Auto-generated Adobe Premiere Pro 2022+ Quick-Import & Label Script by v-Lap V1.1
// Compatible with Adobe Premiere Pro 2022, 2023, 2024, 2025, 2026+
(function() {{
    var xmlFile = "{escaped_xml}";
    var seqTargetName = {json.dumps(seq_name, ensure_ascii=False)};
    var colorMap = {json.dumps(label_map, ensure_ascii=False)};

    if (!app.project) {{
        alert("v-Lap V1.1: Hay mo mot Project trong Adobe Premiere Pro 2022+ truoc.");
        return;
    }}

    var rootBin = app.project.rootItem;
    var targetBin = rootBin.createBin("vLap_V1_1_Import");
    var ok = app.project.importFiles([xmlFile], true, targetBin || rootBin, false);
    if (!ok) {{
        alert("v-Lap V1.1: Khong the import file XML: " + xmlFile);
        return;
    }}

    function applyColorsRecursive(binItem) {{
        if (!binItem || !binItem.children) return;
        for (var i = 0; i < binItem.children.numItems; i++) {{
            var ch = binItem.children[i];
            if (ch.type === ProjectItemType.BIN) {{
                applyColorsRecursive(ch);
            }} else if (ch.type === ProjectItemType.CLIP) {{
                var key = (ch.name || "").toLowerCase();
                if (colorMap.hasOwnProperty(key) && ch.setColorLabel) {{
                    try {{ ch.setColorLabel(colorMap[key]); }} catch (e) {{}}
                }}
            }}
        }}
    }}
    applyColorsRecursive(targetBin || rootBin);

    // Automatically open the imported sequence in Premiere Timeline
    for (var s = 0; s < app.project.sequences.numSequences; s++) {{
        var seq = app.project.sequences[s];
        if (seq && seq.name === seqTargetName) {{
            app.project.openSequence(seq.sequenceID);
            break;
        }}
    }}
    alert("v-Lap V1.1: Da import thanh cong timeline & nhan mau Camera Profile vao Premiere Pro!");
}})();
"""
    out_jsx_path.write_text(jsx, encoding="utf-8")


# ==================== 4. BI-DIRECTIONAL SYNC BACK (IMPORT FROM PREMIERE 2022+ / RESOLVE 19+) ====================

def _parse_fcpxml_time_to_sec(t_str: str) -> float:
    if not t_str:
        return 0.0
    s = t_str.strip().rstrip("s")
    try:
        if "/" in s:
            return float(Fraction(s))
        return float(s)
    except Exception:
        return 0.0


def _tc_to_sec(tc: str, fps: float = 25.0) -> float:
    parts = re.split(r"[:;]", tc.strip())
    if len(parts) != 4:
        return 0.0
    try:
        h, m, s, f = [int(x) for x in parts]
        return h * 3600.0 + m * 60.0 + s + (f / max(1.0, fps))
    except Exception:
        return 0.0


def _decode_pathurl(url: str) -> str:
    if not url:
        return ""
    u = urllib.parse.unquote(url.strip())
    for prefix in ("file://localhost/", "file:///"):
        if u.lower().startswith(prefix):
            u = u[len(prefix):]
            break
    if len(u) >= 3 and u[0] == "/" and u[2] == ":":
        u = u[1:]
    return u


def _match_source_clip(
    clip_name: str,
    clip_path_str: str,
    by_path: Dict[str, VideoAnalysisResult],
    by_name: Dict[str, VideoAnalysisResult],
    by_stem: Dict[str, VideoAnalysisResult],
) -> Optional[VideoAnalysisResult]:
    if clip_path_str:
        norm = str(Path(clip_path_str)).lower()
        if norm in by_path:
            return by_path[norm]
        bn = Path(clip_path_str).name.lower()
        if bn in by_name:
            return by_name[bn]
        st = Path(clip_path_str).stem.lower()
        if st in by_stem:
            return by_stem[st]
    if clip_name:
        cn = clip_name.lower()
        if cn in by_name:
            return by_name[cn]
        st = Path(clip_name).stem.lower()
        if st in by_stem:
            return by_stem[st]
    return None


def _append_unique_feedback(item: VideoAnalysisResult, ts: Optional[float], cat: str, text: str) -> bool:
    clean_text = text.strip()
    if not clean_text:
        return False
    for existing in item.feedbacks:
        if existing.text.strip() == clean_text and (
            existing.timestamp_sec is None and ts is None
            or (existing.timestamp_sec is not None and ts is not None and abs(existing.timestamp_sec - ts) < 0.15)
        ):
            return False
    item.feedbacks.append(
        FeedbackItem(
            timestamp_sec=(round(ts, 2) if ts is not None else None),
            category=cat,
            text=clean_text,
            created_at=dt.datetime.now().strftime("%H:%M:%S"),
        )
    )
    return True


def import_nle_timeline(
    nle_file: Path,
    existing_clips: Sequence[VideoAnalysisResult],
) -> NLEImportSummary:
    """Sync edits, cuts (In/Out), sequence order, and markers BACK from Premiere 2022+ / Resolve 19+."""
    by_path = {str(c.file_path.resolve()).lower(): c for c in existing_clips}
    by_name = {c.filename.lower(): c for c in existing_clips}
    by_stem = {c.file_path.stem.lower(): c for c in existing_clips}

    ext = nle_file.suffix.lower()
    if ext == ".edl":
        return _import_edl(nle_file, by_path, by_name, by_stem)

    tree = ET.parse(nle_file)
    root = tree.getroot()
    if root.tag.lower() == "fcpxml":
        return _import_fcpxml(root, by_path, by_name, by_stem)
    return _import_fcp7_xml(root, by_path, by_name, by_stem)


def _import_fcp7_xml(
    root: ET.Element,
    by_path: Dict[str, VideoAnalysisResult],
    by_name: Dict[str, VideoAnalysisResult],
    by_stem: Dict[str, VideoAnalysisResult],
) -> NLEImportSummary:
    seq = root.find(".//sequence")
    seq_name = (seq.findtext("name") if seq is not None else None) or "Premiere/Resolve XML"
    summary = NLEImportSummary(source_format="FCP7 XML (Premiere 2022+ / Resolve 19+)", sequence_name=seq_name)

    file_urls: Dict[str, str] = {}
    for f_el in root.findall(".//file"):
        fid = f_el.attrib.get("id")
        purl = f_el.findtext("pathurl")
        if fid and purl:
            file_urls[fid] = _decode_pathurl(purl)

    seq_tb = 25.0
    if seq is not None and seq.findtext("rate/timebase"):
        try:
            seq_tb = float(seq.findtext("rate/timebase") or 25.0)
        except Exception:
            seq_tb = 25.0

    v_tracks = seq.findall("media/video/track") if seq is not None else root.findall(".//video/track")
    seen_in_seq = set()
    order_idx = 0

    for trk in v_tracks:
        for ci in trk.findall("clipitem"):
            cname = ci.findtext("name") or ""
            f_el = ci.find("file")
            path_str = ""
            if f_el is not None:
                purl = f_el.findtext("pathurl")
                if purl:
                    path_str = _decode_pathurl(purl)
                elif f_el.attrib.get("id") in file_urls:
                    path_str = file_urls[f_el.attrib["id"]]

            matched = _match_source_clip(cname, path_str, by_path, by_name, by_stem)
            if not matched:
                if cname:
                    summary.unmatched_names.append(cname)
                continue

            tb = seq_tb
            if ci.findtext("rate/timebase"):
                try:
                    tb = float(ci.findtext("rate/timebase") or seq_tb)
                except Exception:
                    pass

            in_txt = ci.findtext("in")
            out_txt = ci.findtext("out")
            if in_txt is not None and out_txt is not None:
                try:
                    in_s = max(0.0, int(in_txt) / tb)
                    out_s = max(in_s + 0.1, int(out_txt) / tb)
                    matched.trim_in_sec = round(in_s, 2)
                    dur = matched.metadata.duration_sec
                    matched.trim_out_sec = None if (dur > 0 and out_s >= dur - 0.05) else round(out_s, 2)
                    summary.synced_trims += 1
                except Exception:
                    pass

            for m_el in ci.findall("marker"):
                m_name = (m_el.findtext("name") or "").strip()
                m_comm = (m_el.findtext("comment") or "").strip()
                if "CST:" in m_name and "AI " in m_name:
                    continue
                m_in = m_el.findtext("in")
                ts = round(int(m_in) / tb, 2) if (m_in and m_in.lstrip("-").isdigit() and int(m_in) >= 0) else None
                cat = "NLE Marker"
                if m_name.startswith("[") and "]" in m_name:
                    cat = m_name[1 : m_name.index("]")]
                fb_text = m_comm or m_name
                if _append_unique_feedback(matched, ts, cat, fb_text):
                    summary.imported_markers += 1

            matched.decision = ClipDecision.PICKED
            if matched.file_path not in seen_in_seq:
                order_idx += 1
                matched.custom_order = order_idx
                summary.ordered_clips.append(matched)
                seen_in_seq.add(matched.file_path)

    summary.matched_count = len(summary.ordered_clips)
    return summary


def _import_fcpxml(
    root: ET.Element,
    by_path: Dict[str, VideoAnalysisResult],
    by_name: Dict[str, VideoAnalysisResult],
    by_stem: Dict[str, VideoAnalysisResult],
) -> NLEImportSummary:
    proj = root.find(".//project")
    proj_name = proj.attrib.get("name", "DaVinci Resolve 19+ FCPXML") if proj is not None else "DaVinci Resolve 19+ FCPXML"
    summary = NLEImportSummary(source_format="FCPXML 1.11 (DaVinci Resolve 19+)", sequence_name=proj_name)

    assets: Dict[str, Tuple[str, str]] = {}
    for a in root.findall(".//resources/asset"):
        aid = a.attrib.get("id", "")
        aname = a.attrib.get("name", "")
        src = a.attrib.get("src", "")
        if not src:
            rep = a.find("media-rep")
            if rep is not None:
                src = rep.attrib.get("src", "")
        if aid:
            assets[aid] = (aname, _decode_pathurl(src))

    seen_in_seq = set()
    order_idx = 0
    for ac in root.findall(".//spine/asset-clip"):
        ref = ac.attrib.get("ref", "")
        aname, apath = assets.get(ref, (ac.attrib.get("name", ""), ""))
        cname = ac.attrib.get("name") or aname
        matched = _match_source_clip(cname, apath, by_path, by_name, by_stem)
        if not matched:
            if cname:
                summary.unmatched_names.append(cname)
            continue

        start_s = _parse_fcpxml_time_to_sec(ac.attrib.get("start", "0s"))
        dur_s = _parse_fcpxml_time_to_sec(ac.attrib.get("duration", "0s"))
        if dur_s > 0.05:
            matched.trim_in_sec = round(start_s, 2)
            end_s = start_s + dur_s
            full_d = matched.metadata.duration_sec
            matched.trim_out_sec = None if (full_d > 0 and end_s >= full_d - 0.05) else round(end_s, 2)
            summary.synced_trims += 1

        note_txt = (ac.findtext("note") or "").strip()
        if note_txt and not matched.user_note.strip():
            matched.user_note = note_txt

        for m_el in ac.findall("marker"):
            val = (m_el.attrib.get("value") or "").strip()
            ts = _parse_fcpxml_time_to_sec(m_el.attrib.get("start", "0s"))
            cat = "Resolve Marker"
            if val.startswith("[") and "]" in val:
                cat = val[1 : val.index("]")]
                val = val[val.index("]") + 1 :].strip()
            if _append_unique_feedback(matched, ts, cat, val):
                summary.imported_markers += 1

        matched.decision = ClipDecision.PICKED
        if matched.file_path not in seen_in_seq:
            order_idx += 1
            matched.custom_order = order_idx
            summary.ordered_clips.append(matched)
            seen_in_seq.add(matched.file_path)

    summary.matched_count = len(summary.ordered_clips)
    return summary


def _import_edl(
    edl_path: Path,
    by_path: Dict[str, VideoAnalysisResult],
    by_name: Dict[str, VideoAnalysisResult],
    by_stem: Dict[str, VideoAnalysisResult],
) -> NLEImportSummary:
    lines = edl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    summary = NLEImportSummary(source_format="CMX 3600 EDL", sequence_name="EDL Timeline")

    cur_in: Optional[float] = None
    cur_out: Optional[float] = None
    cur_clip: Optional[VideoAnalysisResult] = None
    seen = set()
    order_idx = 0

    for line in lines:
        s = line.strip()
        if s.upper().startswith("TITLE:"):
            summary.sequence_name = s.split(":", 1)[1].strip()
            continue
        m = re.match(r"^\d{3}\s+\S+\s+\S+\s+\S+\s+(\d{2}:\d{2}:\d{2}[:;]\d{2})\s+(\d{2}:\d{2}:\d{2}[:;]\d{2})", s)
        if m:
            cur_in = _tc_to_sec(m.group(1), 25.0)
            cur_out = _tc_to_sec(m.group(2), 25.0)
            cur_clip = None
            continue
        if s.upper().startswith("* FROM CLIP NAME:") or s.upper().startswith("* SOURCE FILE:"):
            val = s.split(":", 1)[1].strip()
            matched = _match_source_clip(Path(val).name, val, by_path, by_name, by_stem)
            if matched:
                cur_clip = matched
                if cur_in is not None and cur_out is not None and cur_out > cur_in:
                    matched.trim_in_sec = round(cur_in, 2)
                    full_d = matched.metadata.duration_sec
                    matched.trim_out_sec = None if (full_d > 0 and cur_out >= full_d - 0.05) else round(cur_out, 2)
                    summary.synced_trims += 1
                matched.decision = ClipDecision.PICKED
                if matched.file_path not in seen:
                    order_idx += 1
                    matched.custom_order = order_idx
                    summary.ordered_clips.append(matched)
                    seen.add(matched.file_path)
            else:
                summary.unmatched_names.append(val)
        elif cur_clip is not None and s.upper().startswith("* FEEDBACK"):
            text = s.split(":", 1)[1].strip() if ":" in s else s
            if _append_unique_feedback(cur_clip, None, "EDL Feedback", text):
                summary.imported_markers += 1

    summary.matched_count = len(summary.ordered_clips)
    return summary


def launch_in_nle(exe_path: str, file_to_open: Optional[Path] = None) -> Tuple[bool, str]:
    try:
        if not exe_path or not Path(exe_path).exists():
            return False, "Không tìm thấy file thực thi phần mềm NLE."
        cmd = [exe_path]
        if file_to_open and file_to_open.exists():
            cmd.append(str(file_to_open))
        subprocess.Popen(cmd)
        return True, f"Đã khởi chạy {Path(exe_path).name}"
    except Exception as exc:
        return False, str(exc)
