"""Real-Time Capture Timestamp, Time-of-Day Classification (Rạng sáng / Sáng / Trưa / Chiều / Tối / Đêm),
Multi-Camera Unit Grouping, Scene Session Clustering & Multi-Cam Overlap Sync Engine for v-Lap.

Designed for large multi-camera shoots (hundreds to 2,000+ clips from Sony, Canon, DJI, Fujifilm,
Nikon, Panasonic, Apple, ARRI, RED, GoPro) dumped into a single job folder so editors can effortlessly
browse, filter, sync, sort chronologically, and auto-organize footage by real shooting schedule!
"""

from __future__ import annotations

import datetime as dt
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from core.models import CameraProfileInfo, ClipDecision, VideoAnalysisResult

# Canonical 6 Vietnamese Time-of-Day slots requested by filmmakers/editors
# Tuple: (key, short_label, hour_range_label, icon, folder_prefix, bg_hex, fg_hex)
TIME_SLOT_SPECS: Tuple[Tuple[str, str, str, str, str, str, str], ...] = (
    ("Rạng sáng", "Rạng sáng (04h–06h)", "04:00–05:59", "🌅", "01_RangSang_04h-06h", "#312E81", "#C7D2FE"),
    ("Sáng", "Sáng (06h–11h)", "06:00–10:59", "☀️", "02_Sang_06h-11h", "#065F46", "#A7F3D0"),
    ("Trưa", "Trưa (11h–14h)", "11:00–13:59", "🌤️", "03_Trua_11h-14h", "#92400E", "#FEF3C7"),
    ("Chiều", "Chiều (14h–18h)", "14:00–17:59", "🌇", "04_Chieu_14h-18h", "#9A3412", "#FFEDD5"),
    ("Tối", "Tối (18h–22h)", "18:00–21:59", "🌆", "05_Toi_18h-22h", "#581C87", "#F3E8FF"),
    ("Đêm", "Đêm (22h–04h)", "22:00–03:59", "🌙", "06_Dem_22h-04h", "#1E293B", "#94A3B8"),
)

TIME_SLOT_ORDER: Dict[str, int] = {spec[0]: idx for idx, spec in enumerate(TIME_SLOT_SPECS)}
TIME_SLOT_META: Dict[str, Tuple[str, str, str, str, str, str, str]] = {spec[0]: spec for spec in TIME_SLOT_SPECS}


def classify_time_of_day(hour: int) -> str:
    """Classify local 24h shooting hour into 1 of 6 Vietnamese real-time periods."""
    h = int(hour) % 24
    if 4 <= h < 6:
        return "Rạng sáng"
    if 6 <= h < 11:
        return "Sáng"
    if 11 <= h < 14:
        return "Trưa"
    if 14 <= h < 18:
        return "Chiều"
    if 18 <= h < 22:
        return "Tối"
    return "Đêm"


def time_slot_badge(slot: str) -> Tuple[str, str, str]:
    """Return (icon, bg_hex, fg_hex) for a Time-of-Day slot."""
    spec = TIME_SLOT_META.get(slot)
    if spec:
        return spec[3], spec[5], spec[6]
    return "🕒", "#1F2937", "#D1D5DB"


def time_slot_folder_name(slot: str) -> str:
    spec = TIME_SLOT_META.get(slot)
    return spec[4] if spec else "99_Unknown_Time"


def _parse_iso_to_local_dt(raw: str) -> Optional[dt.datetime]:
    """
    Parse ISO-8601 capture time from FFprobe / QuickTime / Sony XML into naive local wall-clock datetime.
    - Explicit timezone offset (e.g. `+07:00`, `+09:00`): preserves camera's exact shooting wall-clock time!
    - UTC `Z` (e.g. `2026-12-28T01:30:00.000000Z`): converts UTC -> local system timezone cleanly.
    - Naive timestamp (no Z/offset): treats directly as local shooting time.
    """
    s = (raw or "").strip()
    if not s:
        return None
    s_norm = s.replace("/", "-").replace(" ", "T")
    # Handle fractional seconds & Z suffix
    is_utc_z = s_norm.endswith("Z") or s_norm.endswith("z")
    try:
        if is_utc_z:
            # Remove fractional precision beyond microseconds if any
            core = re.sub(r"(\.\d{6})\d+", r"\1", s_norm[:-1])
            parsed_utc = dt.datetime.fromisoformat(core).replace(tzinfo=dt.timezone.utc)
            local_dt = parsed_utc.astimezone().replace(tzinfo=None)
            return local_dt if local_dt.year >= 2000 else None
        # Check explicit offset like +07:00 or -05:00 or +0700
        m_off = re.search(r"([+-])(\d{2}):?(\d{2})$", s_norm)
        if m_off:
            # Camera already recorded its local wall-clock time at location (Sony XML / Apple QuickTime)!
            base = re.sub(r"(\.\d{6})\d+", r"\1", s_norm[: m_off.start()])
            parsed = dt.datetime.fromisoformat(base)
            return parsed if parsed.year >= 2000 else None
        core = re.sub(r"(\.\d{6})\d+", r"\1", s_norm)
        parsed = dt.datetime.fromisoformat(core)
        return parsed if parsed.year >= 2000 else None
    except Exception:
        return None


def _parse_sidecar_xml_time(sidecar_xml: Optional[Path]) -> Optional[dt.datetime]:
    """Extract exact camera local shooting timestamp from Sony M01.XML / NonRealTimeMeta sidecar."""
    if not sidecar_xml or not sidecar_xml.exists():
        return None
    try:
        tree = ET.parse(sidecar_xml)
        root = tree.getroot()
        for elem in root.iter():
            tag_l = elem.tag.lower().split("}")[-1]
            if tag_l == "creationdate":
                val = elem.attrib.get("value") or (elem.text or "")
                parsed = _parse_iso_to_local_dt(val)
                if parsed:
                    return parsed
    except Exception:
        pass
    return None


_FILENAME_DT_PATTERNS = (
    # DJI_20261228143022_0001_D.MP4 or VID_20261228_184512.mp4 or PXL_20261228_061500
    re.compile(r"(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)[-_T ]?([0-2]\d)[:-]?([0-5]\d)[:-]?([0-5]\d)"),
)


def _parse_filename_time(video_path: Path) -> Optional[dt.datetime]:
    stem = video_path.stem
    for pat in _FILENAME_DT_PATTERNS:
        m = pat.search(stem)
        if m:
            try:
                y, mo, d, hh, mm, ss = (int(g) for g in m.groups())
                parsed = dt.datetime(y, mo, d, hh, mm, ss)
                if 2000 <= parsed.year <= 2100:
                    return parsed
            except Exception:
                continue
    return None


def resolve_capture_time(
    video_path: Path,
    raw_creation_time: str = "",
    apple_creation_date: str = "",
    sidecar_xml: Optional[Path] = None,
    file_mtime: float = 0.0,
) -> Tuple[float, str, str, str, str]:
    """
    Resolve real-world shooting timestamp using the most trustworthy camera source available.
    Returns: `(capture_timestamp, capture_datetime_str, shoot_date, time_of_day, capture_time_source)`.
    """
    chosen_dt: Optional[dt.datetime] = None
    source = "File mtime"

    # 1. Sony / Cinema Sidecar XML (stores exact camera wall-clock time + timezone!)
    xml_dt = _parse_sidecar_xml_time(sidecar_xml)
    if xml_dt is not None:
        chosen_dt = xml_dt
        source = "Sidecar XML"

    # 2. Apple QuickTime creationdate (stores exact local timezone offset!)
    if chosen_dt is None and apple_creation_date:
        qt_dt = _parse_iso_to_local_dt(apple_creation_date)
        if qt_dt is not None:
            chosen_dt = qt_dt
            source = "QuickTime Metadata"

    # 3. Standard FFprobe container/stream creation_time
    if chosen_dt is None and raw_creation_time:
        meta_dt = _parse_iso_to_local_dt(raw_creation_time)
        if meta_dt is not None:
            chosen_dt = meta_dt
            source = "Metadata"

    # 4. Timestamp embedded in filename (DJI / Android / Insta360 / Screen captures)
    if chosen_dt is None:
        fn_dt = _parse_filename_time(video_path)
        if fn_dt is not None:
            chosen_dt = fn_dt
            source = "Filename"

    # 5. File system mtime fallback (always valid even if metadata was stripped)
    if chosen_dt is None:
        ts_fallback = file_mtime
        if ts_fallback <= 0 and video_path.exists():
            try:
                st = video_path.stat()
                ts_fallback = st.st_mtime
            except Exception:
                ts_fallback = 0.0
        if ts_fallback > 0:
            chosen_dt = dt.datetime.fromtimestamp(ts_fallback)
            source = "File mtime"
        else:
            chosen_dt = dt.datetime.now()
            source = "System"

    ts = chosen_dt.timestamp()
    dt_str = chosen_dt.strftime("%Y-%m-%d %H:%M:%S")
    date_str = chosen_dt.strftime("%Y-%m-%d")
    slot = classify_time_of_day(chosen_dt.hour)
    return ts, dt_str, date_str, slot, source


def detect_camera_unit(
    video_path: Path,
    profile: CameraProfileInfo,
    root_folder: Optional[Path] = None,
) -> str:
    """
    Build a clean, human-readable camera unit label for multi-camera jobs
    (e.g. 'Sony FX3', 'Canon EOS R5', 'DJI Mavic 3 Pro', or subfolder 'CAM_A' / 'FLYCAM').
    """
    make = (profile.camera_make or "").strip()
    model = (profile.camera_model or "").strip()

    # Check if clip lives inside a camera-labeled subfolder (e.g. "CAM_A", "Cam 2", "Flycam", "A7S3")
    cam_folder_hint = ""
    try:
        parent_name = video_path.parent.name.strip()
        if root_folder is not None:
            rel_parts = video_path.resolve().relative_to(root_folder.resolve()).parts[:-1]
            for part in rel_parts:
                pl = part.lower()
                if any(k in pl for k in ("cam", "may", "máy", "sony", "canon", "dji", "fly", "drone", "gopro", "fuji", "iphone", "fx", "a7", "r5", "r6", "gh", "pocket", "osmo", "insta", "b-cam", "a-cam")):
                    cam_folder_hint = part.strip()
                    break
            if not cam_folder_hint and rel_parts:
                # Ignore generic SD card internal folders like PRIVATE/M4ROOT/CLIP/DCIM/100MEDIA
                skip_sd = {"private", "m4root", "clip", "dcim", "100media", "100msdcf", "100canon", "video", "clips", "footage", "raw"}
                for part in rel_parts:
                    if part.lower() not in skip_sd and not re.match(r"^\d{3}[a-z]+$", part.lower()):
                        cam_folder_hint = part.strip()
                        break
        elif parent_name and parent_name.lower() not in {"clip", "m4root", "dcim", "video", "footage"}:
            if any(k in parent_name.lower() for k in ("cam", "may", "máy", "drone", "fly", "gopro", "sony", "canon", "dji")):
                cam_folder_hint = parent_name
    except Exception:
        pass

    base_model = ""
    if make and model:
        base_model = model if model.lower().startswith(make.lower()) else f"{make} {model}"
    elif model:
        base_model = model
    elif make:
        base_model = make

    if base_model and cam_folder_hint and cam_folder_hint.lower() not in base_model.lower():
        # Include short folder tag if editor organized cards as CAM_A / CAM_B with identical camera bodies!
        if re.search(r"(cam|may|máy|card|the|thẻ|a-cam|b-cam|c-cam)", cam_folder_hint, re.IGNORECASE):
            return f"{cam_folder_hint} ({base_model})"
        return base_model
    if base_model:
        return base_model
    if cam_folder_hint:
        return cam_folder_hint

    # Prefix heuristic for common cameras without metadata tags
    u = video_path.stem.upper()
    if u.startswith("DJI_"):
        return "DJI Drone / Osmo"
    if u.startswith(("GX", "GH", "GOPR")):
        return "GoPro Action"
    if u.startswith("DSCF"):
        return "Fujifilm"
    if u.startswith("IMG_"):
        return "iPhone / Mobile"
    if re.match(r"^C\d{4}", u):
        return "Sony Camera"
    if re.match(r"^MVI_|^GL\d", u):
        return "Canon Camera"
    return "Máy quay chung"


def ensure_clip_time_and_camera(item: VideoAnalysisResult, root_folder: Optional[Path] = None) -> None:
    """Backfill capture timestamp, time_of_day slot, and camera_unit cleanly for older cached clips (zero rescan!)."""
    meta = item.metadata
    if meta.capture_timestamp <= 0 or not meta.time_of_day:
        sc = Path(meta.sidecar_xml) if meta.sidecar_xml else None
        ts, dt_str, date_str, slot, src = resolve_capture_time(
            item.file_path,
            raw_creation_time=meta.creation_time,
            sidecar_xml=sc,
            file_mtime=item.mtime,
        )
        if meta.time_offset_sec:
            ts += meta.time_offset_sec
            adj = dt.datetime.fromtimestamp(ts)
            dt_str = adj.strftime("%Y-%m-%d %H:%M:%S")
            date_str = adj.strftime("%Y-%m-%d")
            slot = classify_time_of_day(adj.hour)
            src = f"{src} ({meta.time_offset_sec // 60:+d}m)"
        meta.capture_timestamp = ts
        meta.capture_datetime_str = dt_str
        meta.shoot_date = date_str
        meta.time_of_day = slot
        meta.capture_time_source = src

    if not meta.camera_unit:
        meta.camera_unit = detect_camera_unit(item.file_path, meta.camera_profile, root_folder=root_folder)


def apply_camera_clock_offset(
    clips: Sequence[VideoAnalysisResult],
    camera_unit: str,
    delta_minutes: int,
) -> int:
    """
    Shift real-world capture timestamps for ALL clips belonging to `camera_unit` by `delta_minutes`
    (fixes wrong camera timezone / daylight-saving / clock drift between Cam A and Cam B in 1 click!).
    Returns number of adjusted clips.
    """
    if delta_minutes == 0:
        return 0
    delta_sec = int(delta_minutes) * 60
    count = 0
    for c in clips:
        ensure_clip_time_and_camera(c)
        if c.metadata.camera_unit != camera_unit:
            continue
        c.metadata.time_offset_sec += delta_sec
        c.metadata.capture_timestamp += delta_sec
        adj = dt.datetime.fromtimestamp(c.metadata.capture_timestamp)
        c.metadata.capture_datetime_str = adj.strftime("%Y-%m-%d %H:%M:%S")
        c.metadata.shoot_date = adj.strftime("%Y-%m-%d")
        c.metadata.time_of_day = classify_time_of_day(adj.hour)
        base_src = c.metadata.capture_time_source.split(" (")[0] or "Metadata"
        tot_min = c.metadata.time_offset_sec // 60
        c.metadata.capture_time_source = f"{base_src} ({tot_min:+d}m)" if tot_min != 0 else base_src
        count += 1
    return count


def find_multicam_overlaps(clips: Sequence[VideoAnalysisResult], tolerance_sec: float = 2.0) -> Dict[Path, int]:
    """
    Fast O(N log N) sweep-line detector finding clips recorded simultaneously by >= 2 different cameras.
    Returns mapping `{clip.file_path: overlap_partner_count}`.
    """
    intervals: List[Tuple[float, float, str, Path]] = []
    for c in clips:
        ensure_clip_time_and_camera(c)
        start = c.metadata.capture_timestamp
        if start <= 0:
            continue
        dur = max(1.0, c.metadata.duration_sec)
        intervals.append((start - tolerance_sec, start + dur + tolerance_sec, c.metadata.camera_unit, c.file_path))

    intervals.sort(key=lambda x: x[0])
    overlaps: Dict[Path, int] = defaultdict(int)
    active: List[Tuple[float, float, str, Path]] = []

    for cur in intervals:
        cs, ce, ccam, cpath = cur
        # Drop intervals that already ended before cur starts
        active = [a for a in active if a[1] >= cs]
        for a in active:
            if a[2] != ccam:
                overlaps[cpath] += 1
                overlaps[a[3]] += 1
        active.append(cur)

    return dict(overlaps)


@dataclass
class SceneSessionBlock:
    """A continuous chronological shooting session (e.g., 'Phiên 1 · 05:10–05:48 · Rạng sáng · 2 máy')."""

    session_index: int
    shoot_date: str
    time_of_day: str
    start_ts: float
    end_ts: float
    start_time_str: str
    end_time_str: str
    cameras: List[str] = field(default_factory=list)
    clips: List[VideoAnalysisResult] = field(default_factory=list)
    total_duration_sec: float = 0.0
    picked_count: int = 0
    bad_count: int = 0
    multicam_count: int = 0


@dataclass
class TimeSlotSummary:
    slot_key: str
    label: str
    icon: str
    bg_hex: str
    fg_hex: str
    clip_count: int = 0
    picked_count: int = 0
    bad_count: int = 0
    total_duration_sec: float = 0.0
    cameras: List[str] = field(default_factory=list)


@dataclass
class JobScheduleReport:
    total_clips: int = 0
    total_duration_sec: float = 0.0
    shoot_dates: List[str] = field(default_factory=list)
    camera_units: Dict[str, int] = field(default_factory=dict)
    time_slots: List[TimeSlotSummary] = field(default_factory=list)
    sessions: List[SceneSessionBlock] = field(default_factory=list)
    multicam_overlaps: Dict[Path, int] = field(default_factory=dict)


def build_job_schedule_report(
    clips: Sequence[VideoAnalysisResult],
    root_folder: Optional[Path] = None,
    session_gap_minutes: float = 30.0,
) -> JobScheduleReport:
    """Analyze hundreds/thousands of clips across multiple cameras into a crisp chronological Job Schedule."""
    rep = JobScheduleReport(total_clips=len(clips))
    if not clips:
        return rep

    for c in clips:
        ensure_clip_time_and_camera(c, root_folder=root_folder)

    overlaps = find_multicam_overlaps(clips)
    rep.multicam_overlaps = overlaps

    ordered = sorted(clips, key=lambda x: (x.metadata.capture_timestamp, x.filename.lower()))
    rep.total_duration_sec = sum(max(0.0, c.metadata.duration_sec) for c in ordered)
    rep.shoot_dates = sorted({c.metadata.shoot_date for c in ordered if c.metadata.shoot_date})
    rep.camera_units = dict(Counter(c.metadata.camera_unit for c in ordered).most_common())

    # 1. Per Time-of-Day Slot summaries (always in canonical Rạng sáng -> Đêm order)
    by_slot: Dict[str, List[VideoAnalysisResult]] = defaultdict(list)
    for c in ordered:
        by_slot[c.metadata.time_of_day or "Sáng"].append(c)

    for key, label, _hr, icon, _fp, bg, fg in TIME_SLOT_SPECS:
        sc = by_slot.get(key, [])
        cams = [k for k, _ in Counter(x.metadata.camera_unit for x in sc).most_common()]
        rep.time_slots.append(
            TimeSlotSummary(
                slot_key=key,
                label=label,
                icon=icon,
                bg_hex=bg,
                fg_hex=fg,
                clip_count=len(sc),
                picked_count=sum(1 for x in sc if x.decision == ClipDecision.PICKED),
                bad_count=sum(1 for x in sc if len(x.bad_reasons) > 0),
                total_duration_sec=sum(max(0.0, x.metadata.duration_sec) for x in sc),
                cameras=cams,
            )
        )

    # 2. Chronological Scene / Session Clustering (splits whenever date/time_slot changes or gap > session_gap_minutes)
    gap_sec = max(5.0, float(session_gap_minutes)) * 60.0
    sessions: List[SceneSessionBlock] = []
    cur_group: List[VideoAnalysisResult] = []
    prev_end_ts: float = 0.0
    prev_date: str = ""
    prev_slot: str = ""

    def _flush_group(grp: List[VideoAnalysisResult]) -> None:
        if not grp:
            return
        st_ts = grp[0].metadata.capture_timestamp
        en_ts = max(x.metadata.capture_timestamp + max(0.0, x.metadata.duration_sec) for x in grp)
        st_str = dt.datetime.fromtimestamp(st_ts).strftime("%H:%M") if st_ts > 0 else "—"
        en_str = dt.datetime.fromtimestamp(en_ts).strftime("%H:%M") if en_ts > 0 else "—"
        cams = [k for k, _ in Counter(x.metadata.camera_unit for x in grp).most_common()]
        sessions.append(
            SceneSessionBlock(
                session_index=len(sessions) + 1,
                shoot_date=grp[0].metadata.shoot_date,
                time_of_day=grp[0].metadata.time_of_day,
                start_ts=st_ts,
                end_ts=en_ts,
                start_time_str=st_str,
                end_time_str=en_str,
                cameras=cams,
                clips=list(grp),
                total_duration_sec=sum(max(0.0, x.metadata.duration_sec) for x in grp),
                picked_count=sum(1 for x in grp if x.decision == ClipDecision.PICKED),
                bad_count=sum(1 for x in grp if len(x.bad_reasons) > 0),
                multicam_count=sum(1 for x in grp if overlaps.get(x.file_path, 0) > 0),
            )
        )

    for c in ordered:
        ts = c.metadata.capture_timestamp
        d_str = c.metadata.shoot_date
        sl = c.metadata.time_of_day
        if cur_group and (d_str != prev_date or sl != prev_slot or (ts - prev_end_ts) > gap_sec):
            _flush_group(cur_group)
            cur_group = []
        cur_group.append(c)
        prev_date = d_str
        prev_slot = sl
        prev_end_ts = max(prev_end_ts, ts + max(0.0, c.metadata.duration_sec)) if cur_group[:-1] else (ts + max(0.0, c.metadata.duration_sec))
    _flush_group(cur_group)

    rep.sessions = sessions
    return rep
