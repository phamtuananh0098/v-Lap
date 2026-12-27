"""End-to-end automated verification for VideoPickLab:
- Synthesizes 6 test videos covering Sony S-Log3 10-bit 4:2:2 (+XML sidecar), DJI D-Log M 4K60,
  Canon HLG Rec.2020 Portrait, Shaky+Blurred+Clipped Audio, Short+Black, and Stripped Flat Log.
- Runs full local CUDA AI + FFmpeg + Optical Flow + Audio VAD pipeline.
- Tests real-time filters, NLE XML/EDL/CSV/TXT exports, auto-organize by profile, and Qt6 UI launch!
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analyzer import VideoAnalysisPipeline, filter_and_sort_videos
from core.exporter import auto_organize_subfolders, export_csv_report, export_edl, export_fcp7_xml, export_txt_list
from core.hardware import detect_hardware
from core.models import ClipDecision, FilterCriteria, VideoBadReason, VideoCullSettings


def _run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _create_test_suite(work_dir: Path, ffmpeg: str) -> None:
    # 1. Sony FX3 S-Log3 10-bit 4:2:2 + Sony NonRealTimeMeta XML Sidecar (clean, sharp, mid-tone flat, speech-band audio)
    sony_mp4 = work_dir / "C0001_SonyFX3.mp4"
    _run([
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3:sample_rate=48000",
        "-vf", "eq=contrast=0.65:saturation=0.55:brightness=0.04",
        "-c:v", "libx264", "-pix_fmt", "yuv422p10le", "-preset", "ultrafast",
        "-c:a", "aac", "-b:a", "128k", "-af", "volume=-14dB",
        str(sony_mp4),
    ])
    sony_xml = work_dir / "C0001_SonyFX3M01.XML"
    sony_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<NonRealTimeMeta>\n'
        '  <Device manufacturer="Sony" modelName="ILME-FX3"/>\n'
        '  <AcquisitionRecord>\n'
        '    <Group name="CameraUnitMetadataSet">\n'
        '      <Item name="CaptureGammaEquation" value="s-log3-cine"/>\n'
        '      <Item name="CaptureColorPrimaries" value="s-gamut3-cine"/>\n'
        '    </Group>\n'
        '  </AcquisitionRecord>\n'
        '</NonRealTimeMeta>\n',
        encoding="utf-8",
    )

    # 2. DJI D-Log M 4K 60fps smooth horizontal pan
    dji_mp4 = work_dir / "DJI_0042.mp4"
    _run([
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc2=size=4096x2160:rate=60:duration=2",
        "-vf", "crop=3840:2160:'min(256,n*2)':0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
        "-metadata", "make=DJI",
        "-metadata", "model=Osmo Pocket 3",
        "-metadata", "comment=color_mode=D-Log M",
        str(dji_mp4),
    ])

    # 3. Canon HLG Rec.2020 10-bit HEVC Portrait (9:16 vertical)
    hlg_mp4 = work_dir / "Canon_R5_Vertical.mp4"
    _run([
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc2=size=720x1280:rate=30:duration=2.5",
        "-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-preset", "ultrafast",
        "-x265-params", "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:log-level=error",
        "-metadata", "make=Canon", "-metadata", "model=EOS R5",
        str(hlg_mp4),
    ])

    # 4. Shaky + Severely Blurred + Audio Clipping Rec.709 clip
    bad_mp4 = work_dir / "Clip_Shaky_Blur_Clipped.mp4"
    _run([
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc2=size=960x540:rate=25:duration=2.5",
        "-f", "lavfi", "-i", "sine=frequency=300:duration=2.5:sample_rate=48000",
        "-vf", "crop=820:460:70+45*sin(n*2.7):40+35*cos(n*3.1),gblur=sigma=12",
        "-af", "volume=28dB,alimiter=limit=1.0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "aac", "-b:a", "128k",
        str(bad_mp4),
    ])

    # 5. Short & Black silent clip
    black_mp4 = work_dir / "Clip_Black_Short.mp4"
    _run([
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "color=c=black:s=640x360:r=25:d=0.8",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
        str(black_mp4),
    ])

    # 6. Stripped Flat/Log clip (no metadata tags, lifted blacks & muted saturation)
    flat_mp4 = work_dir / "Clip_Unlabeled_Flat.mp4"
    _run([
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "testsrc2=size=960x540:rate=25:duration=2.5",
        "-vf", "lutrgb=r='85+(val*0.32)':g='85+(val*0.32)':b='85+(val*0.32)',eq=saturation=0.25",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
        str(flat_mp4),
    ])


def main() -> int:
    hw = detect_hardware()
    print("=== HARDWARE ===")
    print(hw.summary_badge)
    assert hw.ffmpeg_path and hw.ffprobe_path, "FFmpeg/FFprobe missing!"
    assert hw.cuda_available, "CUDA should be available on RTX 2070 SUPER!"

    tmp = Path(tempfile.mkdtemp(prefix="videopicklab_test_"))
    try:
        src_dir = tmp / "footage"
        src_dir.mkdir()
        print(f"Generating 6 synthetic multi-profile videos in {src_dir}...")
        _create_test_suite(src_dir, hw.ffmpeg_path)

        settings = VideoCullSettings(keyframes_per_clip=5, use_gpu=True, use_nvdec=True)
        pipeline = VideoAnalysisPipeline(hw, settings)

        print("Running full local CUDA AI + FFmpeg + Optical Flow + Audio pipeline...")
        results = pipeline.scan_and_analyze_folder(
            src_dir,
            force_rescan=True,
            progress_cb=lambda c, t, m: print(f"  [{c}/{t}] {m}"),
        )
        assert len(results) == 6, f"Expected 6 clips, got {len(results)}"

        by_name = {r.filename: r for r in results}
        print("\n=== ANALYSIS SUMMARY ===")
        for r in results:
            p = r.metadata.camera_profile
            print(
                f"{r.filename:28s} | Profile={p.profile_name:24s} ({p.bit_depth}b {p.chroma_subsampling}, {p.detection_method}) | "
                f"Res={r.metadata.resolution_tier:5s} {r.metadata.fps:4.0f}fps | Score={r.overall_score:5.1f} | "
                f"Blur={r.blur_score:.2f} Shake={r.shake_score:.2f} Aes={r.aesthetic_score:.1f} | "
                f"Bad={[b.value for b in r.bad_reasons]}"
            )

        # Assertions on Camera Color Profile Detection
        assert "S-Log3" in by_name["C0001_SonyFX3.mp4"].metadata.camera_profile.profile_name
        assert by_name["C0001_SonyFX3.mp4"].metadata.camera_profile.bit_depth == 10
        assert by_name["C0001_SonyFX3.mp4"].metadata.camera_profile.chroma_subsampling == "4:2:2"
        assert by_name["DJI_0042.mp4"].metadata.camera_profile.profile_name == "D-Log M"
        assert by_name["DJI_0042.mp4"].metadata.resolution_tier == "4K"
        assert "HLG" in by_name["Canon_R5_Vertical.mp4"].metadata.camera_profile.profile_name
        assert "Dọc" in by_name["Canon_R5_Vertical.mp4"].metadata.orientation
        assert "Log" in by_name["Clip_Unlabeled_Flat.mp4"].metadata.camera_profile.profile_name or "Flat" in by_name["Clip_Unlabeled_Flat.mp4"].metadata.camera_profile.profile_name

        # Assertions on Technical Defects
        bad_clip = by_name["Clip_Shaky_Blur_Clipped.mp4"]
        assert VideoBadReason.SEVERE_BLUR in bad_clip.bad_reasons, f"Expected SEVERE_BLUR, got {bad_clip.bad_reasons}"
        assert VideoBadReason.SHAKY_CAMERA in bad_clip.bad_reasons, f"Expected SHAKY_CAMERA, got {bad_clip.bad_reasons}"
        assert VideoBadReason.AUDIO_CLIPPING in bad_clip.bad_reasons, f"Expected AUDIO_CLIPPING, got {bad_clip.bad_reasons}"

        blk_clip = by_name["Clip_Black_Short.mp4"]
        assert VideoBadReason.BLACK_FRAMES in blk_clip.bad_reasons
        assert VideoBadReason.TOO_SHORT in blk_clip.bad_reasons

        # Assertions on Local CUDA OpenCLIP embeddings
        assert pipeline.clip_engine.device == "cuda", f"Expected cuda, got {pipeline.clip_engine.device}"
        assert len(by_name["C0001_SonyFX3.mp4"].clip_embedding) == 512

        # Assertions on Filtering
        c_log = FilterCriteria(profile_families={"Log"})
        log_hits = filter_and_sort_videos(results, c_log)
        assert len(log_hits) >= 2, f"Expected >=2 Log clips, got {[x.filename for x in log_hits]}"

        c_10b = FilterCriteria(min_bit_depth=10)
        b10_hits = filter_and_sort_videos(results, c_10b)
        assert len(b10_hits) == 2, f"Expected 2 10-bit clips, got {[x.filename for x in b10_hits]}"

        # Assertions on Exports & Auto-Organize
        out_dir = tmp / "exports"
        out_dir.mkdir()
        export_fcp7_xml(results[:3], out_dir / "selects.xml")
        export_edl(results[:3], out_dir / "selects.edl")
        export_csv_report(results, out_dir / "report.csv")
        export_txt_list(results, out_dir / "list.txt")
        assert (out_dir / "selects.xml").stat().st_size > 500
        assert (out_dir / "selects.edl").stat().st_size > 100
        assert (out_dir / "report.csv").stat().st_size > 200

        org_dir = tmp / "organized_by_profile"
        ok_n, errs = auto_organize_subfolders(results, org_dir, mode="profile", move=False)
        assert ok_n == 6 and not errs
        # Verify Sony sidecar XML was also copied alongside C0001_SonyFX3.mp4!
        assert any(org_dir.rglob("C0001_SonyFX3M01.XML")), "Sony XML sidecar was not copied!"

        # Headless Qt6 UI smoke test
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.theme import DARK_STUDIO_QSS

        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(DARK_STUDIO_QSS)
        win = MainWindow()
        win.all_clips = results
        win.sidebar.populate_from_results(results)
        win._apply_filters()
        assert win.grid.video_model.rowCount() == 6
        win.close()

        print("\n✅ ALL END-TO-END VERIFICATION CHECKS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
