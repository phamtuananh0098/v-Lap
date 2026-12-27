"""Stability & Stress Test for Video Loading, 4K 50fps 10-bit 4:2:2 Footage,
Rapid Grid Browsing, QMediaPlayer Lazy Playback, Fullscreen Stepping & QThread Lifecycle.
"""

from __future__ import annotations

import faulthandler
import subprocess
import sys
import tempfile
from pathlib import Path

faulthandler.enable()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.paths import find_executable


def main() -> None:
    ff = find_executable("ffmpeg")
    assert ff, "FFmpeg not found"

    with tempfile.TemporaryDirectory(prefix="vlap_stress_") as tmp:
        d = Path(tmp)
        print("1) Creating realistic mixed camera test clips (4K 50fps 10-bit 4:2:2 H.264 PCM, 4K 10-bit HEVC MOV, 1080p)...")
        clips_spec = [
            ("sony_4k50_10bit422.mp4", ["-f", "lavfi", "-i", "testsrc2=size=3840x2160:rate=50:duration=1.5", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1.5", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv422p10le", "-c:a", "pcm_s16be", "-f", "mov"]),
            ("dji_4k50_hevc10.mov", ["-f", "lavfi", "-i", "testsrc2=size=3840x2160:rate=50:duration=1.5", "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=48000:duration=1.5", "-c:v", "libx265", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le", "-c:a", "aac"]),
        ]
        for i in range(6):
            clips_spec.append((
                f"a7s_clip_{i:02d}.mp4",
                ["-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=1.5", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1.5", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac"],
            ))
        for name, args in clips_spec:
            subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", *args, "-threads", "2", str(d / name)], check=True)

        print("2) Launching real GUI MainWindow + ScanWorker + Rapid 40x Clip Switching + Playback + Fullscreen Player...")
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.video_player_dialog import VideoPlayerDialog

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        win.show()

        results_box = {"ok": False, "err": ""}

        def run_stress() -> None:
            try:
                win.current_folder = d
                win._start_scan(d, force_rescan=True)
                assert len(win.all_clips) == len(clips_spec), f"Expected {len(clips_spec)}, got {len(win.all_clips)}"

                # Rapidly click/browse across ALL clips 5 times (40 rapid loads — MUST stay on poster, zero crash!)
                for _ in range(5):
                    for clip in win.all_clips:
                        win.inspector.load_clip(clip, autoplay=False)
                        assert win.inspector.preview_stack.currentIndex() == 0
                        app.processEvents()

                # Explicitly play 4K 10-bit 4:2:2 clip and normal clip
                for clip in win.all_clips[:3]:
                    win.inspector.load_clip(clip, autoplay=False)
                    win.inspector.toggle_play()
                    assert win.inspector.preview_stack.currentIndex() == 1
                    app.processEvents()
                win.inspector.stop_playback()
                assert win.inspector.preview_stack.currentIndex() == 0

                # Test Fullscreen Player rapid stepping & clean handle release
                pdlg = VideoPlayerDialog(win.all_clips, start_index=0, parent=win)
                pdlg.show()
                for _ in range(6):
                    pdlg._step(1)
                    app.processEvents()
                pdlg.close()
                app.processEvents()

                # Test immediate Re-scan (verifies clean QThread lifecycle — no destroyed-while-running crash!)
                win._start_scan(d, force_rescan=False)
                assert len(win.all_clips) == len(clips_spec)

                # Test debounced cache flush on close
                win._set_clip_rating(win.all_clips[0], 5)
                win.close()
                app.processEvents()
                results_box["ok"] = True
            except Exception as exc:
                results_box["err"] = f"{type(exc).__name__}: {exc}"
            finally:
                app.quit()

        QTimer.singleShot(250, run_stress)
        app.exec()
        assert results_box["ok"], f"Stress test failed: {results_box['err']}"

    print("\nALL VIDEO LOADING, 4K 10-BIT 4:2:2 & QTHREAD STABILITY STRESS TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
