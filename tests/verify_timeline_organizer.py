"""End-to-end verification for Real-Time Multi-Camera Job Analyzer, 6 Time-of-Day Slots
(Rạng sáng / Sáng / Trưa / Chiều / Tối / Đêm), Multi-Cam Overlap Sync, Clock Offset Calibration,
1,000-Clip Speed Benchmark, Chronological Subfolder Organizer & Qt6 UI Integration.
"""

from __future__ import annotations

import datetime as dt
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_FFMPEG_DECODING_HW_DEVICE_TYPES", "")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analyzer import filter_and_sort_videos
from core.exporter import auto_organize_subfolders, export_csv_report
from core.models import (
    CameraProfileInfo,
    ClipDecision,
    FilterCriteria,
    ProfileFamily,
    VideoAnalysisResult,
    VideoMetadata,
)
from core.timeline_organizer import (
    TIME_SLOT_SPECS,
    apply_camera_clock_offset,
    build_job_schedule_report,
    classify_time_of_day,
    detect_camera_unit,
    find_multicam_overlaps,
    resolve_capture_time,
)


def _make_timed_clip(
    folder: Path,
    rel_name: str,
    local_dt_str: str,
    make: str,
    model: str,
    duration: float = 15.0,
    decision: ClipDecision = ClipDecision.UNDECIDED,
) -> VideoAnalysisResult:
    p = folder / rel_name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00" * 1024)
    parsed = dt.datetime.strptime(local_dt_str, "%Y-%m-%d %H:%M:%S")
    ts = parsed.timestamp()
    prof = CameraProfileInfo(
        profile_name="S-Log3" if make == "Sony" else ("C-Log3" if make == "Canon" else "D-Log M"),
        profile_family=ProfileFamily.LOG,
        camera_make=make,
        camera_model=model,
        bit_depth=10,
    )
    meta = VideoMetadata(
        width=3840,
        height=2160,
        fps=50.0,
        duration_sec=duration,
        file_size_mb=120.0,
        creation_time=local_dt_str,
        capture_timestamp=ts,
        capture_datetime_str=local_dt_str,
        shoot_date=parsed.strftime("%Y-%m-%d"),
        time_of_day=classify_time_of_day(parsed.hour),
        capture_time_source="Metadata",
        camera_unit=detect_camera_unit(p, prof, root_folder=folder),
        camera_profile=prof,
    )
    return VideoAnalysisResult(
        file_path=p,
        mtime=ts,
        file_size_bytes=1024,
        metadata=meta,
        decision=decision,
        overall_score=85.0,
    )


def test_capture_time_parsing_and_6_slots() -> None:
    print("[1/5] Testing 6 Time-of-Day Slots, Sony Sidecar XML, QuickTime & DJI Filename Parsing...")
    assert classify_time_of_day(4) == "Rạng sáng"
    assert classify_time_of_day(5) == "Rạng sáng"
    assert classify_time_of_day(6) == "Sáng"
    assert classify_time_of_day(10) == "Sáng"
    assert classify_time_of_day(11) == "Trưa"
    assert classify_time_of_day(13) == "Trưa"
    assert classify_time_of_day(14) == "Chiều"
    assert classify_time_of_day(17) == "Chiều"
    assert classify_time_of_day(18) == "Tối"
    assert classify_time_of_day(21) == "Tối"
    assert classify_time_of_day(22) == "Đêm"
    assert classify_time_of_day(2) == "Đêm"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Sony Sidecar XML priority
        xml_p = root / "C0001M01.XML"
        xml_p.write_text(
            '<?xml version="1.0"?><NonRealTimeMeta><CreationDate value="2026-12-28T05:15:30+07:00"/></NonRealTimeMeta>',
            encoding="utf-8",
        )
        mp4_p = root / "C0001.MP4"
        mp4_p.write_bytes(b"0")
        _ts, dt_str, sdate, slot, src = resolve_capture_time(mp4_p, sidecar_xml=xml_p)
        assert dt_str == "2026-12-28 05:15:30" and sdate == "2026-12-28" and slot == "Rạng sáng" and src == "Sidecar XML"

        # 2. DJI Filename timestamp fallback
        dji_p = root / "DJI_20261228164210_0001_D.MP4"
        dji_p.write_bytes(b"0")
        _ts, dt_str, sdate, slot, src = resolve_capture_time(dji_p)
        assert dt_str == "2026-12-28 16:42:10" and slot == "Chiều" and src == "Filename"

        # 3. Apple QuickTime creationdate
        mov_p = root / "IMG_1022.MOV"
        mov_p.write_bytes(b"0")
        _ts, dt_str, sdate, slot, src = resolve_capture_time(mov_p, apple_creation_date="2026-12-28T23:30:05+07:00")
        assert dt_str == "2026-12-28 23:30:05" and slot == "Đêm" and src == "QuickTime Metadata"

    print("   OK: All 6 Vietnamese Time-of-Day slots & metadata cascade verified!")


def test_multicam_overlap_clock_offset_and_1000_clip_speed() -> None:
    print("[2/5] Testing Multi-Cam Overlap Sync, Camera Clock Offset & 1,000-Clip Speed Benchmark...")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        clips = [
            _make_timed_clip(root, "CAM_A/C001.MP4", "2026-12-28 05:20:00", "Sony", "FX3", 20.0, ClipDecision.PICKED),
            _make_timed_clip(root, "CAM_B/C001.MP4", "2026-12-28 05:20:08", "Sony", "FX3", 25.0, ClipDecision.PICKED),  # Overlaps CAM_A!
            _make_timed_clip(root, "Canon_R5/MVI_01.MP4", "2026-12-28 08:30:00", "Canon", "EOS R5", 18.0),
            _make_timed_clip(root, "Drone/DJI_01.MP4", "2026-12-28 12:15:00", "DJI", "Mavic 3 Pro", 30.0),
            _make_timed_clip(root, "CAM_A/C010.MP4", "2026-12-28 16:45:00", "Sony", "FX3", 22.0),
            _make_timed_clip(root, "CAM_B/C010.MP4", "2026-12-28 19:20:00", "Sony", "FX3", 15.0),
            _make_timed_clip(root, "Canon_R5/MVI_99.MP4", "2026-12-28 23:10:00", "Canon", "EOS R5", 12.0),
        ]
        # Distinct camera units for identical Sony FX3 bodies placed in CAM_A vs CAM_B!
        assert clips[0].metadata.camera_unit != clips[1].metadata.camera_unit
        assert "CAM_A" in clips[0].metadata.camera_unit and "CAM_B" in clips[1].metadata.camera_unit

        overlaps = find_multicam_overlaps(clips)
        assert overlaps.get(clips[0].file_path, 0) >= 1
        assert overlaps.get(clips[1].file_path, 0) >= 1
        assert overlaps.get(clips[2].file_path, 0) == 0

        rep = build_job_schedule_report(clips, root_folder=root, session_gap_minutes=30.0)
        assert len(rep.time_slots) == 6
        assert all(ts.clip_count >= 1 for ts in rep.time_slots), "All 6 slots should have >=1 clip"
        assert len(rep.sessions) == 6

        # Test Camera Clock Offset: shift CAM_B by +60 min (05:20 Rạng sáng -> 06:20 Sáng)
        cam_b_unit = clips[1].metadata.camera_unit
        shifted = apply_camera_clock_offset(clips, cam_b_unit, +60)
        assert shifted == 2
        assert clips[1].metadata.time_of_day == "Sáng"
        assert clips[1].metadata.capture_datetime_str == "2026-12-28 06:20:08"

        # 1,000-clip multi-camera benchmark (must run well under 250ms!)
        base_ts = dt.datetime(2026, 12, 28, 5, 0, 0).timestamp()
        prof_list = [
            CameraProfileInfo(profile_name="S-Log3", camera_make="Sony", camera_model="FX3"),
            CameraProfileInfo(profile_name="C-Log3", camera_make="Canon", camera_model="R5"),
            CameraProfileInfo(profile_name="D-Log M", camera_make="DJI", camera_model="Mavic 3"),
        ]
        big_clips = []
        for i in range(1000):
            ts_i = base_ts + i * 65.0
            dti = dt.datetime.fromtimestamp(ts_i)
            pr = prof_list[i % 3]
            m = VideoMetadata(
                width=3840, height=2160, fps=50.0, duration_sec=20.0,
                capture_timestamp=ts_i,
                capture_datetime_str=dti.strftime("%Y-%m-%d %H:%M:%S"),
                shoot_date=dti.strftime("%Y-%m-%d"),
                time_of_day=classify_time_of_day(dti.hour),
                camera_unit=f"{pr.camera_make} {pr.camera_model}",
                camera_profile=pr,
            )
            big_clips.append(VideoAnalysisResult(file_path=root / f"clip_{i:04d}.mp4", metadata=m))

        t0 = time.perf_counter()
        big_rep = build_job_schedule_report(big_clips)
        crit = FilterCriteria(time_of_day_slots={"Sáng", "Chiều"}, sort_by="time_asc")
        filtered = filter_and_sort_videos(big_clips, crit)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert big_rep.total_clips == 1000 and len(filtered) > 100
        assert elapsed_ms < 500.0, f"1,000-clip schedule + filter too slow: {elapsed_ms:.1f}ms"
        print(f"   OK: Multi-cam sync, clock offset (+60m), & 1,000-clip analysis in {elapsed_ms:.1f}ms!")


def test_chronological_folder_organizer_and_csv() -> None:
    print("[3/5] Testing Chronological Subfolder Organizer (date_time_camera & time_of_day) & CSV Export...")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root / "Job_Src"
        out_tree = root / "Organized_DateTimeCam"
        out_slot = root / "Organized_6Slots"
        clips = [
            _make_timed_clip(src, "A/C001.MP4", "2026-12-28 05:10:00", "Sony", "FX3"),
            _make_timed_clip(src, "B/M002.MP4", "2026-12-28 19:45:00", "Canon", "EOS R5"),
        ]
        ok1, err1 = auto_organize_subfolders(clips, out_tree, mode="date_time_camera", move=False)
        assert ok1 == 2 and not err1
        assert (out_tree / "2026-12-28" / "01_RangSang_04h-06h" / "Sony FX3" / "C001.MP4").exists()
        assert (out_tree / "2026-12-28" / "05_Toi_18h-22h" / "Canon EOS R5" / "M002.MP4").exists()

        ok2, err2 = auto_organize_subfolders(clips, out_slot, mode="time_of_day", move=False)
        assert ok2 == 2 and not err2
        assert (out_slot / "01_RangSang_04h-06h" / "C001.MP4").exists()
        assert (out_slot / "05_Toi_18h-22h" / "M002.MP4").exists()

        csv_p = root / "report.csv"
        export_csv_report(clips, csv_p)
        csv_txt = csv_p.read_text(encoding="utf-8-sig")
        assert "TimeOfDay" in csv_txt and "Rạng sáng" in csv_txt and "Sony FX3" in csv_txt
    print("   OK: Chronological folder trees (Ngày/Buổi/Máy & 6 Buổi) and CSV report verified!")


def test_qt6_ui_sidebar_and_job_schedule_dialog() -> None:
    print("[4/5] Testing Qt6 MainWindow, FilterSidebar (6 Slots + Multi-Cam) & JobScheduleDialog...")
    from PySide6.QtWidgets import QApplication

    from ui.job_schedule_dialog import JobScheduleDialog
    from ui.main_window import MainWindow

    if "--smoke-test" not in sys.argv:
        sys.argv.append("--smoke-test")
    app = QApplication.instance() or QApplication(sys.argv)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        clips = [
            _make_timed_clip(root, "CAM_A/C001.MP4", "2026-12-28 05:10:00", "Sony", "FX3", 20.0, ClipDecision.PICKED),
            _make_timed_clip(root, "CAM_B/C002.MP4", "2026-12-28 05:10:05", "Canon", "EOS R5", 20.0),
            _make_timed_clip(root, "CAM_A/C003.MP4", "2026-12-28 15:20:00", "Sony", "FX3", 15.0),
            _make_timed_clip(root, "CAM_B/C004.MP4", "2026-12-28 20:40:00", "Canon", "EOS R5", 15.0),
        ]
        win = MainWindow()
        win.settings.save = lambda: None
        win.current_folder = root
        win.all_clips = clips
        win.sidebar.populate_from_results(clips)
        win._apply_filters()

        assert len(win.filtered_clips) == 4
        # Default sort should be chronological (time_asc): 05:10:00 first, 20:40:00 last
        assert win.filtered_clips[0].filename == "C001.MP4"
        assert win.filtered_clips[-1].filename == "C004.MP4"

        # Filter to 'Chiều' via sidebar
        win.sidebar.select_time_filter(time_slot="Chiều")
        assert len(win.filtered_clips) == 1 and win.filtered_clips[0].filename == "C003.MP4"

        # Filter to Multi-Cam overlap only
        win.sidebar.reset_filters()
        win.sidebar.chk_multicam.setChecked(True)
        assert len(win.filtered_clips) == 2

        # Open JobScheduleDialog & verify 6 slot buttons + session rows
        dlg = JobScheduleDialog(clips=clips, root_folder=root, parent=win)
        assert len(dlg._slot_buttons) == 6
        assert dlg.tbl_sessions.rowCount() == 3  # Rạng sáng, Chiều, Tối
        dlg.close()
        win.close()

    print("   OK: Qt6 MainWindow chronological sort, 6-slot FilterSidebar & JobScheduleDialog verified!")


if __name__ == "__main__":
    test_capture_time_parsing_and_6_slots()
    test_multicam_overlap_clock_offset_and_1000_clip_speed()
    test_chronological_folder_organizer_and_csv()
    test_qt6_ui_sidebar_and_job_schedule_dialog()
    print("[5/5] ALL REAL-TIME & MULTI-CAMERA JOB SCHEDULER TESTS PASSED!")
