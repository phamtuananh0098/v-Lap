"""Automated verification for VideoPickLab Editing, Storyboard Sequencing, Star Ratings, Notes & Feedback."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analyzer import filter_and_sort_videos
from core.exporter import export_csv_report, export_edl, export_fcp7_xml, export_feedback_report
from core.hardware import detect_hardware
from core.models import ClipDecision, FeedbackItem, FilterCriteria, VideoAnalysisResult
from core.video_editor import render_storyboard_sequence, trim_single_clip
from core.video_io import probe_video_metadata


def _run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    hw = detect_hardware()
    assert hw.ffmpeg_path and hw.ffprobe_path, "FFmpeg missing"

    tmp = Path(tempfile.mkdtemp(prefix="videopicklab_edit_test_"))
    try:
        # Synthesize 3 diverse clips:
        # 1) 5s 1280x720 30fps WITH audio
        # 2) 4s 720x1280 Portrait 25fps WITHOUT audio
        # 3) 4s 1920x1080 24fps WITH audio
        c1 = tmp / "Clip_A_Interview.mp4"
        c2 = tmp / "Clip_B_Portrait_Silent.mp4"
        c3 = tmp / "Clip_C_Broll.mp4"

        _run([
            hw.ffmpeg_path, "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=5",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=5:sample_rate=48000",
            "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-c:a", "aac", "-b:a", "128k",
            str(c1),
        ])
        _run([
            hw.ffmpeg_path, "-y",
            "-f", "lavfi", "-i", "testsrc2=size=720x1280:rate=25:duration=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            str(c2),
        ])
        _run([
            hw.ffmpeg_path, "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=24:duration=4",
            "-f", "lavfi", "-i", "sine=frequency=520:duration=4:sample_rate=48000",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-c:a", "aac", "-b:a", "128k",
            str(c3),
        ])

        items = []
        for p in (c1, c2, c3):
            r = VideoAnalysisResult(file_path=p, metadata=probe_video_metadata(p, hw.ffprobe_path))
            items.append(r)

        # 1. Set Star Ratings, Notes, Timestamped Feedback, Trim In/Out, and Custom Order
        items[0].rating = 5
        items[0].decision = ClipDecision.PICKED
        items[0].user_note = "Cảnh mở đầu rất đẹp, giữ lại đoạn giữa"
        items[0].feedbacks.append(FeedbackItem(timestamp_sec=1.5, category="Màu sắc", text="Kéo ấm thêm chút da mặt"))
        items[0].feedbacks.append(FeedbackItem(timestamp_sec=3.2, category="Dựng / Cắt", text="Cắt ngay sau câu nói này"))
        items[0].trim_in_sec = 1.0
        items[0].trim_out_sec = 3.5  # 2.5s
        items[0].custom_order = 2

        items[1].rating = 4
        items[1].decision = ClipDecision.PICKED
        items[1].user_note = "Góc dọc Reels"
        items[1].trim_in_sec = 0.5
        items[1].trim_out_sec = 2.5  # 2.0s
        items[1].custom_order = 1

        items[2].rating = 2
        items[2].trim_in_sec = 0.0
        items[2].trim_out_sec = None

        # 2. Cache Round-trip Persistence Check
        restored = VideoAnalysisResult.from_cache_dict(items[0].to_cache_dict())
        assert restored.rating == 5
        assert restored.user_note == items[0].user_note
        assert len(restored.feedbacks) == 2
        assert restored.feedbacks[0].timestamp_sec == 1.5
        assert restored.trim_in_sec == 1.0 and restored.trim_out_sec == 3.5
        assert restored.custom_order == 2
        print("OK: Star rating, note, timestamped feedback, trim & cache persistence")

        # 3. Filter & Sort Checks (by Stars, Notes, Trimmed, Feedback text search, Custom order)
        assert len(filter_and_sort_videos(items, FilterCriteria(min_rating=4))) == 2
        assert len(filter_and_sort_videos(items, FilterCriteria(only_with_notes=True))) == 2
        assert len(filter_and_sort_videos(items, FilterCriteria(only_trimmed=True))) == 2
        fb_hits = filter_and_sort_videos(items, FilterCriteria(search_query="da mặt", use_ai_semantic_search=False))
        assert len(fb_hits) == 1 and fb_hits[0].filename == "Clip_A_Interview.mp4"
        by_stars = filter_and_sort_videos(items, FilterCriteria(sort_by="rating_desc"))
        assert [x.rating for x in by_stars] == [5, 4, 2]
        print("OK: Filtering & sorting by stars, notes, trim & feedback text")

        # 4. Direct Single-Clip Trim Tests (Lossless + GPU NVENC Frame-Accurate)
        cut_lossless = tmp / "cut_lossless.mp4"
        ok, msg = trim_single_clip(items[0], cut_lossless, lossless=True, ffmpeg_path=hw.ffmpeg_path)
        assert ok and cut_lossless.exists(), f"Lossless trim failed: {msg}"
        m_ll = probe_video_metadata(cut_lossless, hw.ffprobe_path)
        assert 1.8 <= m_ll.duration_sec <= 3.5, f"Unexpected lossless dur: {m_ll.duration_sec}"
        print(f"OK: Lossless trim -> {msg} (dur={m_ll.duration_sec}s)")

        cut_acc = tmp / "cut_nvenc.mp4"
        ok, msg = trim_single_clip(items[0], cut_acc, lossless=False, use_gpu_nvenc=True, ffmpeg_path=hw.ffmpeg_path)
        assert ok and cut_acc.exists(), f"Accurate trim failed: {msg}"
        m_acc = probe_video_metadata(cut_acc, hw.ffprobe_path)
        assert 2.2 <= m_acc.duration_sec <= 2.8, f"Unexpected accurate dur: {m_acc.duration_sec}"
        print(f"OK: Frame-accurate trim -> {msg} (dur={m_acc.duration_sec}s)")

        # 5. Multi-Clip Storyboard Rough-Cut Render (Mixed Portrait Silent + Landscape Audio!)
        seq_order = [items[1], items[0]]  # Expected total dur: 2.0s + 2.5s = 4.5s
        merged_mp4 = tmp / "rough_cut.mp4"
        ok, msg = render_storyboard_sequence(
            seq_order,
            merged_mp4,
            target_width=1280,
            target_height=720,
            target_fps=30.0,
            use_gpu_nvenc=True,
            ffmpeg_path=hw.ffmpeg_path,
            progress_cb=lambda c, t, m: print(f"  [Render {c}/{t}] {m}"),
        )
        assert ok and merged_mp4.exists(), f"Sequence render failed: {msg}"
        m_seq = probe_video_metadata(merged_mp4, hw.ffprobe_path)
        assert m_seq.width == 1280 and m_seq.height == 720
        assert m_seq.has_audio, "Merged video should have unified stereo audio track!"
        assert 4.1 <= m_seq.duration_sec <= 4.9, f"Expected ~4.5s merged duration, got {m_seq.duration_sec}s"
        print(f"OK: Multi-clip rough-cut render -> {msg} ({m_seq.width}x{m_seq.height}, dur={m_seq.duration_sec}s)")

        # 6. Export Verification (XML trim + feedback markers, EDL, CSV, Feedback MD)
        xml_p = tmp / "seq.xml"
        edl_p = tmp / "seq.edl"
        csv_p = tmp / "report.csv"
        md_p = tmp / "feedback.md"

        export_fcp7_xml(seq_order, xml_p)
        export_edl(seq_order, edl_p)
        export_csv_report(seq_order, csv_p)
        export_feedback_report(seq_order, md_p)

        root_xml = ET.parse(xml_p).getroot()
        clipitems = root_xml.findall(".//clipitem")
        assert len(clipitems) == 2
        # Second clip in sequence is items[0], which has 1 summary marker + 2 timecoded feedback markers = 3 markers!
        markers_c2 = clipitems[1].findall("marker")
        assert len(markers_c2) == 3, f"Expected 3 markers, got {len(markers_c2)}"
        assert int(clipitems[1].find("in").text) > 0, "Expected non-zero trim IN frame in XML!"
        assert "Kéo ấm thêm chút da mặt" in md_p.read_text(encoding="utf-8")
        assert "StarRating" in csv_p.read_text(encoding="utf-8-sig")
        assert "FEEDBACK" in edl_p.read_text(encoding="utf-8")
        print("OK: XML timecoded markers + trim In/Out, EDL, CSV, and Feedback Markdown verified!")

        # 7. Headless Qt6 UI Integration Smoke Test (MainWindow + SequencePanel + Inspector + Dialog)
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.theme import DARK_STUDIO_QSS

        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(DARK_STUDIO_QSS)
        win = MainWindow()
        win.all_clips = items
        win.sidebar.populate_from_results(items)
        win._apply_filters()
        win._add_clips_to_sequence(seq_order)
        assert win.sequence_panel.count() == 2
        win._switch_tab("sequence")
        assert win.center_stack.currentIndex() == 1
        win.inspector.load_clip(items[0], autoplay=False)
        assert win.inspector.list_fb.count() == 2
        assert win.inspector.txt_note.toPlainText() == items[0].user_note
        win.close()
        print("OK: Qt6 UI integration (Grid + SequencePanel + Inspector Stars/Trim/Feedback)")

        print("\n✅ ALL EDITING, RATING & FEEDBACK VERIFICATION CHECKS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
