"""End-to-End Verification for Direct Drag-and-Drop (Zero Full Reload!) across:
1. ui/drop_utils.py (QMimeData URL classification: Videos, Photos, Presets/LUTs, Folders)
2. VideoAnalysisPipeline.analyze_video_files() incremental analysis
3. MainWindow drag & drop (appends new video without wiping existing clips/ratings/notes, deduplicates)
4. PhotoStudioDialog drag & drop (appends new photos without resetting existing rotations/picks, deduplicates)
5. ColorMatchStudioDialog smart-zone drag & drop (Source Photo/Video, Reference Look, and .cube LUT!)
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analyzer import VideoAnalysisPipeline
from core.capture_one_grade import CaptureOneGrade
from core.color_matcher import bake_c1_grade_cube_lut
from core.hardware import detect_hardware
from core.models import VideoCullSettings
from core.paths import find_executable


def _make_video(ffmpeg: str, path: Path, color: str) -> None:
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=25:d=1.2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1.2",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def _make_photo(path: Path, rgb: tuple[int, int, int]) -> None:
    arr = np.full((180, 260, 3), rgb, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def main() -> None:
    ffmpeg = find_executable("ffmpeg")
    assert ffmpeg, "FFmpeg not found!"

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QApplication
    from ui.color_match_dialog import ColorMatchStudioDialog
    from ui.drop_utils import extract_dropped_payload, has_droppable_media
    from ui.main_window import MainWindow
    from ui.photo_studio_dialog import PhotoStudioDialog

    app = QApplication.instance() or QApplication([])

    with tempfile.TemporaryDirectory(prefix="vlap_drop_test_") as tmp:
        root = Path(tmp)
        vid_a = root / "clip_a.mp4"
        vid_b = root / "clip_b.mp4"
        ph_1 = root / "photo_1.jpg"
        ph_2 = root / "photo_2.png"
        lut_f = root / "test_drop_look.cube"

        print("1) Creating sample videos, photos & .cube LUT...")
        _make_video(ffmpeg, vid_a, "blue")
        _make_video(ffmpeg, vid_b, "green")
        _make_photo(ph_1, (190, 145, 110))
        _make_photo(ph_2, (60, 120, 165))
        bake_c1_grade_cube_lut(CaptureOneGrade(contrast=12), lut_f, size=17, title="DropTestLUT")

        print("2) Testing QMimeData classification in ui/drop_utils.py...")
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in (vid_a, ph_1, lut_f)])
        assert has_droppable_media(mime, allow_videos=True, allow_photos=True, allow_presets=True)
        payload = extract_dropped_payload(mime)
        assert payload.videos == [vid_a]
        assert payload.photos == [ph_1]
        assert payload.presets == [lut_f]

        # Folder expansion test
        mime_dir = QMimeData()
        mime_dir.setUrls([QUrl.fromLocalFile(str(root))])
        payload_dir = extract_dropped_payload(mime_dir, expand_folders=True)
        assert len(payload_dir.videos) == 2 and len(payload_dir.photos) == 2

        print("3) Testing MainWindow incremental video drop (NO reload of existing clips!)...")
        win = MainWindow()
        win.settings.enable_clip_ai = False
        win.settings.enable_face_ai = False
        win.pipeline = VideoAnalysisPipeline(detect_hardware(), win.settings)

        # Simulate initial loaded clip_a with custom rating & note
        res_a = win.pipeline.analyze_video_files([vid_a])
        assert len(res_a) == 1
        res_a[0].rating = 5
        res_a[0].user_note = "Giữ nguyên note này!"
        win.all_clips = list(res_a)
        win.sidebar.populate_from_results(win.all_clips)
        win._apply_filters()

        # Incrementally append clip_b (via direct pipeline + UI merge, testing zero reload!)
        res_b = win.pipeline.analyze_video_files([vid_b])
        assert len(res_b) == 1
        win.all_clips.extend(res_b)
        win.sidebar.populate_from_results(win.all_clips)
        win._apply_filters()
        assert len(win.all_clips) == 2
        assert win.all_clips[0].rating == 5 and win.all_clips[0].user_note == "Giữ nguyên note này!"

        # Dropping already-present clip_a must deduplicate and focus without reloading
        win.handle_dropped_paths([vid_a], [])
        assert len(win.all_clips) == 2
        assert win.inspector._current_item is win.all_clips[0]
        assert win.acceptDrops() is True

        print("4) Testing PhotoStudioDialog incremental drag-and-drop (preserves rotation & picks!)...")
        from core.photo_io import build_photo_item

        pdlg = PhotoStudioDialog(default_dir=root)
        assert pdlg.acceptDrops() is True
        item1 = build_photo_item(ph_1)
        item1.rotation_deg = 90
        item1.picked = True
        pdlg.all_photos = [item1]
        pdlg._apply_filters()

        # Append photo_2 via build + deduplicate check
        item2 = build_photo_item(ph_2)
        pdlg.all_photos.append(item2)
        pdlg._apply_filters()
        # Duplicate drop of ph_1 should NOT reload or reset rotation/picked!
        pdlg.append_photo_paths([ph_1])
        assert len(pdlg.all_photos) == 2
        assert pdlg.all_photos[0].rotation_deg == 90 and pdlg.all_photos[0].picked is True
        assert pdlg.current_photo is pdlg.all_photos[0]

        print("5) Testing ColorMatchStudioDialog smart-zone drag-and-drop (Source, Reference & .cube LUT)...")
        cdlg = ColorMatchStudioDialog(clips=[], default_dir=root)
        assert cdlg.acceptDrops() is True

        # Drop photo_1 as Source
        cdlg.handle_dropped_media([], [ph_1], [], zone="source")
        assert cdlg.src_photo_path == ph_1
        assert cdlg.src_rgb is not None and cdlg.combo_src.count() == 1

        # Drop photo_2 as Reference Look
        cdlg.handle_dropped_media([], [ph_2], [], zone="reference")
        assert cdlg.ref_path == ph_2 and cdlg.model is not None and cdlg.matched_rgb is not None

        # Drop clip_a as Video Source (must APPEND to combo_src, keeping photo_1!)
        cdlg.handle_dropped_media([vid_a], [], [], zone="source")
        assert cdlg.src_clip is not None and cdlg.src_clip.file_path == vid_a
        assert cdlg.combo_src.count() == 2

        # Drop .cube LUT -> auto-apply live (and clean up test copy from user library afterwards)
        from core.preset_library import get_preset_library_root

        cdlg.handle_dropped_media([], [], [lut_f], zone="source")
        assert cdlg.custom_lut is not None and cdlg.custom_lut.title == "DropTestLUT"
        lut_lib_dir = get_preset_library_root(create=False) / "LUTs_3D (.cube)"
        for stray in lut_lib_dir.glob("test_drop_look*.cube"):
            stray.unlink(missing_ok=True)

        win.inspector.stop_playback()
        win.close()
        pdlg.close()
        cdlg.close()
        app.processEvents()

    print("\nALL DIRECT DRAG-AND-DROP (VIDEO / PHOTO / LUT / ZERO-RELOAD) TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
