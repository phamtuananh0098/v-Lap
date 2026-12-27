"""End-to-End Verification Test for Automatic Audio Channel Detection (Mono / L-Only / R-Only / Dual-Mono / Stereo)
and In-App Lossless-Video Mono -> Stereo Converter + Qt6 UI integration.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analyzer import VideoAnalysisPipeline, filter_and_sort_videos
from core.audio_analyzer import analyze_audio
from core.audio_converter import (
    batch_convert_mono_to_stereo,
    convert_video_audio_to_stereo,
    refresh_clip_audio_analysis,
)
from core.exporter import export_csv_report
from core.hardware import detect_hardware
from core.models import FilterCriteria, VideoCullSettings
from core.paths import find_executable
from core.video_io import probe_video_metadata


def _make_clip(ffmpeg: str, out_path: Path, audio_filter: str, channels: int) -> None:
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=2.5",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.5",
        "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=2.5",
        "-filter_complex", audio_filter,
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ac", str(channels), "-ar", "48000",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ffmpeg = find_executable("ffmpeg")
    ffprobe = find_executable("ffprobe")
    assert ffmpeg and ffprobe, "FFmpeg/FFprobe not found!"

    with tempfile.TemporaryDirectory(prefix="vlap_audio_test_") as tmp:
        root = Path(tmp)
        src_dir = root / "clips"
        src_dir.mkdir()

        print("1) Synthesizing 5 test video clips with different audio channel layouts...")
        p_mono = src_dir / "01_mono_1ch.mp4"
        p_left = src_dir / "02_left_only_2ch.mp4"
        p_right = src_dir / "03_right_only_2ch.mp4"
        p_dual = src_dir / "04_dual_mono_2ch.mp4"
        p_stereo = src_dir / "05_true_stereo_2ch.mp4"

        _make_clip(ffmpeg, p_mono, "[1:a]aformat=channel_layouts=mono[aout]", 1)
        _make_clip(ffmpeg, p_left, "[1:a]pan=stereo|c0=c0|c1=0*c0[aout]", 2)
        _make_clip(ffmpeg, p_right, "[1:a]pan=stereo|c0=0*c0|c1=c0[aout]", 2)
        _make_clip(ffmpeg, p_dual, "[1:a]pan=stereo|c0=c0|c1=c0[aout]", 2)
        _make_clip(ffmpeg, p_stereo, "[1:a][2:a]amerge=inputs=2[aout]", 2)

        print("2) Running VideoAnalysisPipeline audio & metadata analysis...")
        hw = detect_hardware()
        settings = VideoCullSettings(
            enable_clip_ai=False,
            enable_face_ai=False,
            enable_audio_ai=True,
            use_gpu=False,
        )
        pipeline = VideoAnalysisPipeline(hw, settings)
        results = pipeline.scan_and_analyze_folder(src_dir, force_rescan=True)
        by_name = {r.filename: r for r in results}
        assert len(results) == 5, f"Expected 5 clips, got {len(results)}"

        for name, item in sorted(by_name.items()):
            print(
                f"   - {name}: ch={item.metadata.audio_channels} mode={item.audio_channel_mode} "
                f"L={item.audio_left_rms_db:.1f}dB R={item.audio_right_rms_db:.1f}dB "
                f"needs_fix={item.needs_stereo_fix} ({item.audio_mode_label})"
            )

        assert by_name["01_mono_1ch.mp4"].audio_channel_mode == "mono"
        assert by_name["01_mono_1ch.mp4"].needs_stereo_fix is True
        assert by_name["02_left_only_2ch.mp4"].audio_channel_mode == "one_sided_left"
        assert by_name["02_left_only_2ch.mp4"].needs_stereo_fix is True
        assert by_name["03_right_only_2ch.mp4"].audio_channel_mode == "one_sided_right"
        assert by_name["03_right_only_2ch.mp4"].needs_stereo_fix is True
        assert by_name["04_dual_mono_2ch.mp4"].audio_channel_mode == "dual_mono"
        assert by_name["04_dual_mono_2ch.mp4"].needs_stereo_fix is False
        assert by_name["05_true_stereo_2ch.mp4"].audio_channel_mode == "stereo"
        assert by_name["05_true_stereo_2ch.mp4"].needs_stereo_fix is False

        print("3) Verifying filter_and_sort_videos (mono_fix & stereo_ok)...")
        mono_only = filter_and_sort_videos(results, FilterCriteria(audio_filter="mono_fix"))
        assert {c.filename for c in mono_only} == {
            "01_mono_1ch.mp4",
            "02_left_only_2ch.mp4",
            "03_right_only_2ch.mp4",
        }, f"Unexpected mono_fix set: {[c.filename for c in mono_only]}"

        stereo_only = filter_and_sort_videos(results, FilterCriteria(audio_filter="stereo_ok"))
        assert {c.filename for c in stereo_only} == {
            "04_dual_mono_2ch.mp4",
            "05_true_stereo_2ch.mp4",
        }, f"Unexpected stereo_ok set: {[c.filename for c in stereo_only]}"

        print("4) Testing single conversions (balanced_stereo & spatial_stereo + loudnorm)...")
        out_dir = root / "converted"
        out_dir.mkdir()

        # 4a. Mono 1ch -> Balanced Stereo
        out_mono_bal = out_dir / "mono_balanced.mp4"
        ok, msg = convert_video_audio_to_stereo(
            by_name["01_mono_1ch.mp4"], out_mono_bal, conversion_mode="balanced_stereo", ffmpeg_path=ffmpeg, ffprobe_path=ffprobe
        )
        assert ok, msg
        m1 = probe_video_metadata(out_mono_bal, ffprobe_path=ffprobe)
        a1 = analyze_audio(out_mono_bal, True, m1.duration_sec, m1.audio_channels, ffmpeg_path=ffmpeg)
        print(f"   - Mono -> Balanced: ch={m1.audio_channels} mode={a1.channel_mode} L={a1.left_rms_db:.1f}dB R={a1.right_rms_db:.1f}dB")
        assert m1.audio_channels == 2 and m1.width == 640 and m1.height == 360
        assert a1.left_rms_db > -25.0 and a1.right_rms_db > -25.0
        assert abs(a1.left_rms_db - a1.right_rms_db) < 1.0

        # 4b. Left-Only 2ch -> Spatial Stereo + Loudnorm (-16 LUFS)
        out_left_sp = out_dir / "left_spatial.mp4"
        ok, msg = convert_video_audio_to_stereo(
            by_name["02_left_only_2ch.mp4"],
            out_left_sp,
            conversion_mode="spatial_stereo",
            normalize_loudness=True,
            ffmpeg_path=ffmpeg,
            ffprobe_path=ffprobe,
        )
        assert ok, msg
        m2 = probe_video_metadata(out_left_sp, ffprobe_path=ffprobe)
        a2 = analyze_audio(out_left_sp, True, m2.duration_sec, m2.audio_channels, ffmpeg_path=ffmpeg)
        print(f"   - L-Only -> Spatial+Loudnorm: ch={m2.audio_channels} mode={a2.channel_mode} L={a2.left_rms_db:.1f}dB R={a2.right_rms_db:.1f}dB")
        assert m2.audio_channels == 2
        assert a2.channel_mode == "stereo", f"Expected spatial stereo output, got {a2.channel_mode}"
        assert a2.left_rms_db > -25.0 and a2.right_rms_db > -25.0
        assert abs(a2.left_rms_db - a2.right_rms_db) < 2.5

        # 4c. Right-Only 2ch -> Balanced Stereo
        out_right_bal = out_dir / "right_balanced.mp4"
        ok, msg = convert_video_audio_to_stereo(
            by_name["03_right_only_2ch.mp4"], out_right_bal, conversion_mode="balanced_stereo", ffmpeg_path=ffmpeg, ffprobe_path=ffprobe
        )
        assert ok, msg
        m3 = probe_video_metadata(out_right_bal, ffprobe_path=ffprobe)
        a3 = analyze_audio(out_right_bal, True, m3.duration_sec, m3.audio_channels, ffmpeg_path=ffmpeg)
        print(f"   - R-Only -> Balanced: ch={m3.audio_channels} mode={a3.channel_mode} L={a3.left_rms_db:.1f}dB R={a3.right_rms_db:.1f}dB")
        assert m3.audio_channels == 2
        assert a3.left_rms_db > -25.0 and a3.right_rms_db > -25.0
        assert abs(a3.left_rms_db - a3.right_rms_db) < 1.0

        print("5) Testing batch_convert_mono_to_stereo() + refresh_clip_audio_analysis() + CSV export...")
        batch_dir = root / "batch_stereo"
        ok_n, errs = batch_convert_mono_to_stereo(mono_only, batch_dir, conversion_mode="balanced_stereo", ffmpeg_path=ffmpeg, ffprobe_path=ffprobe)
        assert ok_n == 3 and not errs, f"Batch failed: ok={ok_n}, errs={errs}"
        assert len(list(batch_dir.glob("*_stereo.mp4"))) == 3

        # Refresh clip analysis on converted file
        ref_item = by_name["01_mono_1ch.mp4"]
        orig_fp = ref_item.file_path
        ref_item.file_path = out_left_sp
        refresh_clip_audio_analysis(ref_item, ffmpeg_path=ffmpeg, ffprobe_path=ffprobe)
        assert ref_item.audio_channel_mode == "stereo" and ref_item.needs_stereo_fix is False
        ref_item.file_path = orig_fp
        refresh_clip_audio_analysis(ref_item, ffmpeg_path=ffmpeg, ffprobe_path=ffprobe)
        assert ref_item.audio_channel_mode == "mono" and ref_item.needs_stereo_fix is True

        csv_path = root / "report.csv"
        export_csv_report(results, csv_path)
        with csv_path.open("r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 5
        assert "AudioChannelMode" in rows[0] and "AudioLeft_dB" in rows[0] and "AudioRight_dB" in rows[0]
        row_map = {r["Filename"]: r for r in rows}
        assert row_map["01_mono_1ch.mp4"]["AudioChannelMode"] == "mono"
        assert row_map["02_left_only_2ch.mp4"]["AudioChannelMode"] == "one_sided_left"

        print("6) Headless Qt6 UI smoke test (MainWindow, Inspector, FilterSidebar, StereoConvertDialog, CardDelegate)...")
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QPainter, QPixmap
        from PySide6.QtWidgets import QApplication, QStyleOptionViewItem
        from ui.main_window import MainWindow
        from ui.stereo_convert_dialog import StereoConvertDialog

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        win.all_clips = results
        win.sidebar.populate_from_results(results)
        win._apply_filters()

        assert "(3)" in win.btn_mono_stereo.text(), f"Expected (3) mono badge, got {win.btn_mono_stereo.text()}"

        # Load Left-Only clip into inspector
        win.inspector.load_clip(by_name["02_left_only_2ch.mp4"], autoplay=False)
        assert win.inspector.btn_convert_stereo.isEnabled()
        assert "Lệch Trái" in win.inspector.btn_convert_stereo.text()
        assert "L:" in win.inspector.lbl_av_details.text() and "R:" in win.inspector.lbl_av_details.text()

        # Paint Mono card onto QPixmap
        pm = QPixmap(320, 260)
        painter = QPainter(pm)
        opt = QStyleOptionViewItem()
        opt.rect = QRect(0, 0, 296, 248)
        win.grid.delegate.paint(painter, opt, win.grid.video_model.index(0, 0))
        painter.end()

        # StereoConvertDialog single & batch
        dlg_single = StereoConvertDialog([by_name["01_mono_1ch.mp4"]], default_dir=src_dir)
        mode, loud, rep, target = dlg_single.get_config()
        assert mode == "balanced_stereo" and loud is False and rep is False
        assert target.name == "01_mono_1ch_stereo.mp4"

        dlg_batch = StereoConvertDialog(mono_only, default_dir=src_dir)
        mode_b, loud_b, rep_b, target_b = dlg_batch.get_config()
        assert mode_b == "balanced_stereo" and rep_b is False
        assert target_b.name == "_Stereo_Converted"

        win.inspector.stop_playback()
        win.close()
        app.processEvents()

    print("\nALL AUDIO MONO/STEREO DETECTION & CONVERSION TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
