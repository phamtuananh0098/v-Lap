"""End-to-end verification of Bi-Directional NLE Round-Trip (VideoPickLab <-> Premiere Pro <-> DaVinci Resolve)."""

from __future__ import annotations

import os
import py_compile
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.models import (
    CameraProfileInfo,
    ClipDecision,
    FeedbackItem,
    ProfileFamily,
    VideoAnalysisResult,
    VideoMetadata,
)
from core.nle_bridge import (
    detect_installed_nles,
    export_premiere_jsx_helper,
    export_premiere_xml_pro,
    export_resolve_color_csv,
    export_resolve_fcpxml,
    export_resolve_sync_script,
    import_nle_timeline,
    resolve_input_color_space,
)


def main() -> int:
    nles = detect_installed_nles()
    print("Detected NLEs:", nles.summary)
    assert nles.premiere_exe and Path(nles.premiere_exe).exists(), "Expected Premiere Pro 2025 detected"
    assert nles.resolve_exe and Path(nles.resolve_exe).exists(), "Expected DaVinci Resolve detected"
    assert nles.resolve_script_modules, "Expected DaVinci Resolve Scripting Modules detected"

    tmp = Path(tempfile.mkdtemp(prefix="videopicklab_nle_test_"))
    try:
        src_dir = tmp / "raw_sources"
        src_dir.mkdir()
        f_sony = src_dir / "Sony_SLog3_001.mp4"
        f_dji = src_dir / "DJI_DLogM_002.mp4"
        f_canon = src_dir / "Canon_HLG_003.mp4"
        for f in (f_sony, f_dji, f_canon):
            f.write_bytes(b"mock-video-bytes")

        c1 = VideoAnalysisResult(
            file_path=f_sony,
            metadata=VideoMetadata(
                width=3840, height=2160, fps=24.0, duration_sec=10.0,
                has_audio=True, audio_channels=2,
                camera_profile=CameraProfileInfo(
                    profile_name="S-Log3 (S-Gamut3.Cine)",
                    profile_family=ProfileFamily.LOG,
                    camera_make="Sony", camera_model="FX3", bit_depth=10, chroma_subsampling="4:2:2",
                ),
            ),
            rating=5,
            decision=ClipDecision.PICKED,
            user_note="Hero shot mở đầu",
            trim_in_sec=1.5,
            trim_out_sec=6.5,
            feedbacks=[FeedbackItem(timestamp_sec=2.5, category="Màu sắc", text="Giữ skintone ấm")],
        )
        c2 = VideoAnalysisResult(
            file_path=f_dji,
            metadata=VideoMetadata(
                width=3840, height=2160, fps=60.0, duration_sec=8.0,
                has_audio=False, audio_channels=0,
                camera_profile=CameraProfileInfo(
                    profile_name="D-Log M",
                    profile_family=ProfileFamily.LOG,
                    camera_make="DJI", camera_model="Mavic 3 Pro", bit_depth=10,
                ),
            ),
            rating=4,
            decision=ClipDecision.PICKED,
            trim_in_sec=0.5,
            trim_out_sec=4.5,
        )
        c3 = VideoAnalysisResult(
            file_path=f_canon,
            metadata=VideoMetadata(
                width=1920, height=1080, fps=25.0, duration_sec=6.0,
                has_audio=True, audio_channels=2,
                camera_profile=CameraProfileInfo(
                    profile_name="HLG (Rec.2020)",
                    profile_family=ProfileFamily.HLG,
                    camera_make="Canon", camera_model="EOS R5", bit_depth=10,
                ),
            ),
            rating=3,
        )
        all_clips = [c1, c2, c3]

        # 1. Verify DaVinci Resolve 19+ RCM v2 Input Color Space mapping
        assert resolve_input_color_space(c1.metadata.camera_profile) == "S-Gamut3.Cine/S-Log3"
        assert resolve_input_color_space(c3.metadata.camera_profile) == "Rec.2100 HLG (Scene)"
        assert nles.premiere_supported and nles.resolve_supported
        print("OK: Resolve 19+ RCM v2 Input Color Space & NLE version support verified")

        # 2. Export Premiere Pro 2022+ Production XML (SMPTE Timecode + logginginfo + Stereo A1/A2 + Bins + Markers) + JSX
        prem_xml = tmp / "to_premiere.xml"
        prem_jsx = tmp / "to_premiere.jsx"
        n_exp, _ = export_premiere_xml_pro(all_clips, prem_xml, seq_name="Edit_v1", include_profile_bins=True)
        export_premiere_jsx_helper(prem_xml, prem_jsx, items=all_clips, seq_name="Edit_v1")
        assert n_exp == 3 and prem_jsx.exists()
        root_p = ET.parse(prem_xml).getroot()
        assert len(root_p.findall(".//sequence/media/video/track/clipitem")) == 3
        assert len(root_p.findall(".//sequence/media/audio/track/clipitem")) == 4
        assert root_p.find(".//sequence/timecode/string").text == "01:00:00:00"
        assert root_p.find(".//clipitem/logginginfo/lognote") is not None
        assert len(root_p.findall(".//project/children/bin/children/bin")) == 3
        assert "openSequence" in prem_jsx.read_text(encoding="utf-8")
        print("OK: Premiere Pro 2022+ XML (Timecode + LoggingInfo + V1/A1/A2 + Bins + JSX) verified")

        # 3. Export DaVinci Resolve 19+ Bundle (FCPXML 1.11 + Color CSV + RCM v2 Python Sync Script)
        res_fcpxml = tmp / "to_resolve.fcpxml"
        res_csv = tmp / "resolve_color.csv"
        res_py = tmp / "resolve_sync.py"
        assert export_resolve_fcpxml(all_clips, res_fcpxml) == 3
        export_resolve_color_csv(all_clips, res_csv)
        export_resolve_sync_script(all_clips, res_py, enable_dwg_rcm=True)
        py_compile.compile(str(res_py), doraise=True)
        csv_txt = res_csv.read_text(encoding="utf-8")
        fcpxml_txt = res_fcpxml.read_text(encoding="utf-8")
        assert "S-Gamut3.Cine/S-Log3" in csv_txt and "Rec.2100 HLG (Scene)" in csv_txt
        assert 'version="1.11"' in fcpxml_txt and "<!DOCTYPE fcpxml>" in fcpxml_txt
        assert "davinciYRGBColorManagedv2" in res_py.read_text(encoding="utf-8")
        print("OK: DaVinci Resolve 19+ Bundle (FCPXML 1.11 + RCM v2 CSV + Python Sync Script) verified")

        # 4. Simulate Premiere Pro Editor modifying cuts, reordering, and adding a NEW Marker -> Sync Back!
        seq_v_track = root_p.find(".//sequence/media/video/track")
        cis = list(seq_v_track.findall("clipitem"))
        # Editor trims Sony clip differently (in=48 frames = 2.0s, out=120 frames = 5.0s) and adds a marker at frame 72 (3.0s)
        cis[0].find("in").text = "48"
        cis[0].find("out").text = "120"
        new_m = ET.SubElement(cis[0], "marker")
        ET.SubElement(new_m, "name").text = "[Khách hàng]"
        ET.SubElement(new_m, "comment").text = "Editor Premiere: thêm slow-mo đoạn này"
        ET.SubElement(new_m, "in").text = "72"
        ET.SubElement(new_m, "out").text = "-1"
        # Editor reverses sequence order: c2 first, then c1!
        seq_v_track.remove(cis[0])
        seq_v_track.remove(cis[2])
        seq_v_track.append(cis[0])
        edited_prem_xml = tmp / "edited_from_premiere.xml"
        ET.ElementTree(root_p).write(str(edited_prem_xml), encoding="utf-8", xml_declaration=True)

        sync_sum = import_nle_timeline(edited_prem_xml, all_clips)
        assert sync_sum.matched_count == 2
        assert [c.filename for c in sync_sum.ordered_clips] == ["DJI_DLogM_002.mp4", "Sony_SLog3_001.mp4"]
        assert abs(c1.trim_in_sec - 2.0) < 0.05 and abs(c1.effective_out_sec - 5.0) < 0.05
        assert any("Editor Premiere: thêm slow-mo" in fb.text for fb in c1.feedbacks)
        print("OK: Bi-directional Sync Back from Premiere Pro XML (order + cuts + new marker) verified")

        # 5. Bi-directional Sync Back from DaVinci Resolve FCPXML!
        sync_res = import_nle_timeline(res_fcpxml, all_clips)
        assert sync_res.matched_count == 3
        print("OK: Bi-directional Sync Back from DaVinci Resolve FCPXML verified")

        # 6. Resolve Graded Renders -> Premiere Pro Automatic Relink!
        graded_dir = tmp / "Graded_From_Resolve"
        graded_dir.mkdir()
        (graded_dir / "V1-0001_Sony_SLog3_001.mov").write_bytes(b"graded-prores-1")
        (graded_dir / "DJI_DLogM_002_graded.mov").write_bytes(b"graded-prores-2")
        (graded_dir / "Canon_HLG_003.mov").write_bytes(b"graded-prores-3")

        relinked_xml = tmp / "back_to_premiere_graded.xml"
        tot, relinked = export_premiere_xml_pro(all_clips, relinked_xml, relink_graded_folder=graded_dir)
        assert tot == 3 and relinked == 3
        xml_txt = relinked_xml.read_text(encoding="utf-8")
        assert "V1-0001_Sony_SLog3_001.mov" in xml_txt
        assert "DJI_DLogM_002_graded.mov" in xml_txt
        assert "Canon_HLG_003.mov" in xml_txt
        print("OK: Resolve Graded Renders -> Premiere Pro Auto-Relink (3/3 clips relinked!) verified")

        # 7. Headless Qt6 UI smoke test of NLERoundTripDialog
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from ui.nle_roundtrip_dialog import NLERoundTripDialog
        from ui.theme import DARK_STUDIO_QSS

        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(DARK_STUDIO_QSS)
        dlg = NLERoundTripDialog(all_clips, all_clips, default_dir=tmp)
        assert dlg.tbl_cst.rowCount() == 3
        dlg.close()
        print("OK: Qt6 NLERoundTripDialog UI smoke test passed")

        print("\n✅ ALL PREMIERE PRO <-> DAVINCI RESOLVE ROUND-TRIP CHECKS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
