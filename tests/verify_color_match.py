"""End-to-end verification for v-Lap V1.1 Color DNA Analyzer, 4-Algorithm Color Matching ('Fake Màu'),
33x33x33 .cube 3D LUT Baking, FFmpeg lut3d Video Rendering, and ColorMatchStudioDialog UI.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.color_matcher import (
    ColorMatchModel,
    ColorMatchParams,
    analyze_color_dna,
    batch_match_and_render,
    load_reference_frame,
    render_graded_video,
)
from core.hardware import detect_hardware
from core.models import CameraProfileInfo, ProfileFamily, VideoAnalysisResult
from core.video_io import probe_video_metadata


def _run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _make_teal_orange_reference(path: Path) -> np.ndarray:
    """Create a rich synthetic Teal-Shadows & Warm-Golden-Highlights cinema reference image."""
    h, w = 360, 640
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_grad = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    # Shadows (bottom/left): deep cinema teal; Highlights (top/right): warm golden amber
    t = 0.6 * (1.0 - y_grad) + 0.4 * x_grad
    r = np.clip(0.06 + 0.88 * (t ** 1.15), 0.0, 1.0)
    g = np.clip(0.16 + 0.62 * (t ** 1.05), 0.0, 1.0)
    b = np.clip(0.24 + 0.28 * (1.0 - t) + 0.12 * t, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8).save(path, format="JPEG", quality=95)
    return u8


def main() -> int:
    hw = detect_hardware()
    assert hw.ffmpeg_path and hw.ffprobe_path, "FFmpeg missing"

    tmp = Path(tempfile.mkdtemp(prefix="vlap_colormatch_test_"))
    try:
        # 1. Create Reference Teal-Orange Cinema Photo & analyze Color DNA
        ref_img_path = tmp / "ref_cinema_teal_orange.jpg"
        ref_rgb = _make_teal_orange_reference(ref_img_path)
        dna = analyze_color_dna(ref_rgb)
        print(f"Reference Color DNA: {dna.style_summary} | Palette={dna.palette_hex[:4]}")
        assert len(dna.palette_hex) == 6
        assert "Teal & Orange" in dna.style_summary or dna.warmth_b > 0.0

        # 2. Create 2 test videos: flat Sony S-Log3 10-bit & neutral Rec.709
        slog_mp4 = tmp / "Sony_SLog3_Clip.mp4"
        rec_mp4 = tmp / "Canon_Rec709_Clip.mp4"
        _run([
            hw.ffmpeg_path, "-y",
            "-f", "lavfi", "-i", "testsrc2=size=960x540:rate=25:duration=2.0",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2.0:sample_rate=48000",
            "-vf", "lutrgb=r='75+(val*0.42)':g='75+(val*0.42)':b='75+(val*0.42)',eq=saturation=0.35",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-c:a", "aac", "-b:a", "128k",
            str(slog_mp4),
        ])
        _run([
            hw.ffmpeg_path, "-y",
            "-f", "lavfi", "-i", "testsrc2=size=960x540:rate=25:duration=1.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            str(rec_mp4),
        ])

        c_slog = VideoAnalysisResult(file_path=slog_mp4, metadata=probe_video_metadata(slog_mp4, hw.ffprobe_path))
        c_slog.metadata.camera_profile = CameraProfileInfo(
            profile_name="S-Log3 (S-Gamut3.Cine)", profile_family=ProfileFamily.LOG, camera_make="Sony", bit_depth=10
        )
        c_rec = VideoAnalysisResult(file_path=rec_mp4, metadata=probe_video_metadata(rec_mp4, hw.ffprobe_path))
        c_rec.metadata.camera_profile = CameraProfileInfo(
            profile_name="Rec.709", profile_family=ProfileFamily.REC709, camera_make="Canon", bit_depth=8
        )

        # 3. Fit ColorMatchModel & test all 4 algorithms on S-Log3 source frame
        src_frame = load_reference_frame(slog_mp4, timestamp_sec=1.0, ffmpeg_path=hw.ffmpeg_path)
        assert src_frame is not None
        src_dna = analyze_color_dna(src_frame)
        model = ColorMatchModel(src_frame, ref_rgb, src_profile=c_slog.metadata.camera_profile)

        for algo in ("mkl", "hybrid", "idt", "reinhard"):
            p = ColorMatchParams(algorithm=algo, strength=0.9, luma_match=0.8, color_match=0.95, skin_protect=0.55, auto_delog=True)
            out_rgb = model.transform_u8(src_frame, params=p)
            out_dna = analyze_color_dna(out_rgb)
            assert out_rgb.shape == src_frame.shape
            # Contrast & saturation should jump noticeably above flat S-Log3 input!
            assert out_dna.contrast_span > src_dna.contrast_span, f"{algo} did not expand flat S-Log3 contrast"
            print(f"OK [{algo:8s}]: contrast {src_dna.contrast_span:.2f}->{out_dna.contrast_span:.2f}, warmth {src_dna.warmth_b:+.2f}->{out_dna.warmth_b:+.2f}")

        # 4. Bake 33x33x33 .cube 3D LUT and validate exact Iridas syntax & speed
        lut_path = tmp / "vLap_SLog3_TealOrange.cube"
        t0 = time.monotonic()
        model.bake_cube_lut(lut_path, size=33, title="vLap_Test_TealOrange")
        dt_bake = time.monotonic() - t0
        lut_lines = [ln.strip() for ln in lut_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        assert any("LUT_3D_SIZE 33" in ln for ln in lut_lines)
        data_lines = [ln for ln in lut_lines if ln[0].isdigit()]
        assert len(data_lines) == 33 ** 3, f"Expected 35937 triplets, got {len(data_lines)}"
        print(f"OK: Baked 33x33x33 .cube 3D LUT (35,937 entries) in {dt_bake:.3f}s")

        # 5. Direct FFmpeg lut3d Graded Video Render + Mathematical Parity Check (.cube vs Python)
        graded_mp4 = tmp / "Sony_SLog3_Graded.mp4"
        ok, msg = render_graded_video(c_slog, lut_path, graded_mp4, ffmpeg_path=hw.ffmpeg_path)
        assert ok and graded_mp4.exists(), f"FFmpeg lut3d render failed: {msg}"
        gm = probe_video_metadata(graded_mp4, hw.ffprobe_path)
        assert gm.has_audio and gm.duration_sec >= 1.8
        graded_frame = load_reference_frame(graded_mp4, timestamp_sec=1.0, ffmpeg_path=hw.ffmpeg_path)
        assert graded_frame is not None
        diff_mean = float(np.mean(np.abs(graded_frame.astype(np.float32) - src_frame.astype(np.float32))))
        assert diff_mean > 8.0, f"Expected significant visual grade change, got diff={diff_mean}"

        # Verify Iridas .cube axis order (R fastest, G mid, B slowest) matches Python transform closely!
        py_expected = model.transform_u8(src_frame)
        parity_err = float(np.mean(np.abs(graded_frame.astype(np.float32) - py_expected.astype(np.float32))))
        assert parity_err < 6.0, f".cube LUT axis mismatch vs Python preview! parity_err={parity_err}"
        print(f"OK: Direct FFmpeg lut3d render verified (grade shift={diff_mean:.1f}/255, .cube vs Preview parity err={parity_err:.2f}/255)")

        # 6. Mixed-Camera Batch Match & Render (S-Log3 + Rec.709 -> same Reference Look!)
        batch_dir = tmp / "batch_out"
        ok_n, errs = batch_match_and_render(
            [c_slog, c_rec], ref_rgb, ColorMatchParams(algorithm="mkl"), batch_dir, export_luts_alongside=True, ffmpeg_path=hw.ffmpeg_path
        )
        assert ok_n == 2 and not errs, f"Batch failed: {errs}"
        assert (batch_dir / "Sony_SLog3_Clip_matched.cube").exists()
        assert (batch_dir / "Canon_Rec709_Clip_matched.cube").exists()
        assert (batch_dir / "Sony_SLog3_Clip_graded.mp4").exists()
        assert (batch_dir / "Canon_Rec709_Clip_graded.mp4").exists()
        print("OK: Mixed-Camera Batch Match & Render (2 videos + 2 tailored .cube LUTs)")

        # 7. Headless Qt6 UI smoke test of ColorMatchStudioDialog
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from ui.color_match_dialog import ColorMatchStudioDialog
        from ui.theme import DARK_STUDIO_QSS

        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(DARK_STUDIO_QSS)
        dlg = ColorMatchStudioDialog(
            clips=[c_slog, c_rec],
            initial_clip=c_slog,
            ffmpeg_path=hw.ffmpeg_path,
            ffprobe_path=hw.ffprobe_path,
            default_dir=tmp,
        )
        dlg._load_reference(ref_img_path)
        assert dlg.ref_rgb is not None and dlg.matched_rgb is not None
        assert dlg.ref_dna is not None and len(dlg.ref_dna.palette_hex) == 6
        dlg.close()
        print("OK: Qt6 ColorMatchStudioDialog UI smoke test passed")

        print("\n✅ ALL COLOR DNA, FAKE MAU, .CUBE LUT & VIDEO RENDER TESTS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
