"""End-to-end verification for reading Adobe Premiere Pro (.prproj), DaVinci Resolve (.drp / .dra / .fcpxml),
and Proxy media (_Proxy, Proxy/, Proxies/, .LRV) across core pipeline, filters, and Qt6 UI.
"""

from __future__ import annotations

import gzip
import os
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("QT_FFMPEG_DECODING_HW_DEVICE_TYPES", "")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analyzer import filter_and_sort_videos
from core.models import FilterCriteria, VideoAnalysisResult, VideoMetadata
from core.nle_project_reader import (
    canonical_media_stem,
    is_proxy_video_path,
    pair_originals_and_proxies,
    read_nle_project,
    select_project_files_to_load,
)
from core.video_io import scan_video_files


def test_premiere_prproj_gzip_and_proxies() -> None:
    print("[1/5] Testing Adobe Premiere Pro (.prproj gzip XML) + Linked/Offline/Standalone Proxies...")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        footage = root / "Footage"
        proxies = root / "Proxies"
        footage.mkdir()
        proxies.mkdir()

        a_orig = footage / "A001.MP4"
        a_prox = proxies / "A001_Proxy.mov"
        b_prox = proxies / "B002_Proxy.mp4"   # Original B002.MXF is offline on another drive!
        c_prox = proxies / "C003_Proxy.mov"   # Standalone proxy discovered in Proxies/ folder!
        for fp in (a_orig, a_prox, b_prox, c_prox):
            fp.write_bytes(b"\x00" * 1024)

        xml_str = f"""<?xml version="1.0" encoding="UTF-8"?>
<PremiereData Version="3">
  <Sequence ObjectUID="seq-1"><Name>Wedding_Master_Edit</Name></Sequence>
  <BinProjectItem ObjectUID="bin-1">
    <Name>CAM A</Name>
    <Items><Item ObjectURef="media-a"/><Item ObjectURef="media-b"/></Items>
  </BinProjectItem>
  <Media ObjectUID="media-a">
    <Title>A001.MP4</Title>
    <ActualMediaFilePath>{a_orig}</ActualMediaFilePath>
    <ProxyMedia ObjectURef="media-a-prx"/>
  </Media>
  <Media ObjectUID="media-a-prx">
    <Title>A001_Proxy.mov</Title>
    <ActualMediaFilePath>{a_prox}</ActualMediaFilePath>
    <IsProxy>true</IsProxy>
  </Media>
  <Media ObjectUID="media-b">
    <Title>B002.MXF</Title>
    <ActualMediaFilePath>Z:\\OfflineStudioDrive\\B002.MXF</ActualMediaFilePath>
    <ProxyMedia ObjectURef="media-b-prx"/>
  </Media>
  <Media ObjectUID="media-b-prx">
    <Title>B002_Proxy.mp4</Title>
    <ActualMediaFilePath>{b_prox}</ActualMediaFilePath>
    <IsProxy>true</IsProxy>
  </Media>
</PremiereData>
"""
        prproj = root / "Wedding_2026.prproj"
        prproj.write_bytes(gzip.compress(xml_str.encode("utf-8")))

        res = read_nle_project(prproj)
        assert res.nle_app == "Adobe Premiere Pro"
        assert "Wedding_Master_Edit" in res.sequences
        assert res.total_entries == 3  # A001 (orig+prx), B002 (offline orig + online prx), C003 (standalone prx)
        assert res.online_originals == 1
        assert res.online_proxies == 3
        assert res.proxy_fallback_only == 2

        # Verify all 4 load modes
        all_plan = select_project_files_to_load(res, "all_with_proxies")
        assert len(all_plan) == 4  # A001 orig + A001 prx + B002 prx + C003 prx
        pref_prx = select_project_files_to_load(res, "prefer_proxy")
        assert len(pref_prx) == 3 and all(tags["is_proxy"] == "1" for _, tags in pref_prx)
        orig_only = select_project_files_to_load(res, "originals_only")
        assert len(orig_only) == 1 and orig_only[0][0].name == "A001.MP4"
        prx_only = select_project_files_to_load(res, "proxies_only")
        assert len(prx_only) == 3

        # Verify Relink recovers offline B002.MXF when user points to relink folder!
        relink_dir = root / "BackupDrive"
        relink_dir.mkdir()
        (relink_dir / "B002.MXF").write_bytes(b"\x00" * 1024)
        res_relinked = read_nle_project(prproj, relink_dir=relink_dir)
        assert res_relinked.online_originals == 2
    print("   OK: Premiere .prproj (gzip XML), Proxy pairing, offline fallback & Relink verified!")


def test_resolve_drp_dra_and_fcpxml() -> None:
    print("[2/5] Testing DaVinci Resolve (.drp ZIP, .dra Archive folder & .fcpxml with Proxy reps)...")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        media = root / "Media"
        prx_dir = root / "Proxy"
        media.mkdir()
        prx_dir.mkdir()

        r1 = media / "R001_SLog3.MP4"
        r1_prx = prx_dir / "R001_SLog3_Proxy.mov"
        r1.write_bytes(b"\x00" * 1024)
        r1_prx.write_bytes(b"\x00" * 1024)

        # 1) .drp ZIP archive
        drp = root / "TVC_Grade_19.drp"
        clips_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<MediaPool>
  <Sm2Sequence><Name>TVC_Color_Timeline</Name></Sm2Sequence>
  <Sm2MpMedia>
    <BinName>S-Log3 Master</BinName>
    <DirPath>{media}</DirPath>
    <ClipName>{r1.name}</ClipName>
    <ProxyMediaPath>{r1_prx}</ProxyMediaPath>
  </Sm2MpMedia>
</MediaPool>
"""
        with zipfile.ZipFile(drp, "w") as zf:
            zf.writestr("MediaPool/Master/clips.xml", clips_xml)

        res_drp = read_nle_project(drp)
        assert res_drp.nle_app == "DaVinci Resolve"
        assert "TVC_Color_Timeline" in res_drp.sequences
        assert res_drp.online_originals == 1 and res_drp.online_proxies == 1
        assert res_drp.entries[0].bin_name == "S-Log3 Master"

        # 2) .dra Resolve Archive folder
        dra = root / "ClientJob.dra"
        (dra / "MediaFiles").mkdir(parents=True)
        (dra / "Proxy").mkdir(parents=True)
        (dra / "MediaFiles" / "C010.MOV").write_bytes(b"\x00" * 1024)
        (dra / "Proxy" / "C010_Proxy.mov").write_bytes(b"\x00" * 1024)
        res_dra = read_nle_project(dra)
        assert res_dra.nle_app == "DaVinci Resolve"
        assert res_dra.online_originals == 1 and res_dra.online_proxies == 1

        # 3) Resolve .fcpxml with original-media + proxy-media
        fcpxml = root / "Timeline.fcpxml"
        fcpxml.write_text(
            f"""<?xml version="1.0" encoding="UTF-8"?>
<fcpxml version="1.11">
  <resources>
    <asset id="r1" name="R001_SLog3.MP4">
      <media-rep kind="original-media" src="{r1.as_uri()}"/>
      <media-rep kind="proxy-media" src="{r1_prx.as_uri()}"/>
    </asset>
  </resources>
  <library><event><project name="Resolve_FCPXML_Seq"/></event></library>
</fcpxml>
""",
            encoding="utf-8",
        )
        res_fcp = read_nle_project(fcpxml)
        assert res_fcp.online_originals == 1 and res_fcp.online_proxies == 1
        assert "Resolve_FCPXML_Seq" in res_fcp.sequences
    print("   OK: DaVinci Resolve .drp, .dra archive folder & .fcpxml proxy parsing verified!")


def test_folder_scan_lrv_proxy_pairing_and_filters() -> None:
    print("[3/5] Testing Folder Scan (skip_proxies=False), GoPro .LRV Pairing & Media Role Filters...")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "Proxies").mkdir()
        f_orig = root / "A001.MP4"
        f_prx = root / "Proxies" / "A001_Proxy.mov"
        f_gp_orig = root / "GX010042.MP4"
        f_gp_lrv = root / "GL010042.LRV"
        for f in (f_orig, f_prx, f_gp_orig, f_gp_lrv):
            f.write_bytes(b"\x00" * 512)

        assert is_proxy_video_path(f_prx) is True
        assert is_proxy_video_path(f_gp_lrv) is True
        assert is_proxy_video_path(f_orig) is False
        assert canonical_media_stem(f_gp_orig) == canonical_media_stem(f_gp_lrv)

        found_with_prx = scan_video_files(root, recursive=True, skip_proxies=False)
        found_no_prx = scan_video_files(root, recursive=True, skip_proxies=True)
        assert len(found_with_prx) == 4
        assert len(found_no_prx) == 2

        clips = [
            VideoAnalysisResult(
                file_path=p,
                metadata=VideoMetadata(
                    is_proxy=is_proxy_video_path(p),
                    nle_source_app="Adobe Premiere Pro" if "A001" in p.name else "",
                    nle_bin_name="CAM A" if "A001" in p.name else "",
                ),
            )
            for p in found_with_prx
        ]
        prx_n, paired_n = pair_originals_and_proxies(clips)
        assert prx_n == 2 and paired_n == 2

        # Filter tests
        assert len(filter_and_sort_videos(clips, FilterCriteria(media_role_filter="proxies_only"))) == 2
        assert len(filter_and_sort_videos(clips, FilterCriteria(media_role_filter="originals_only"))) == 2
        assert len(filter_and_sort_videos(clips, FilterCriteria(media_role_filter="has_proxy"))) == 2
        assert len(filter_and_sort_videos(clips, FilterCriteria(media_role_filter="nle_only"))) == 2
        assert len(filter_and_sort_videos(clips, FilterCriteria(nle_bins={"CAM A"}))) == 2
    print("   OK: Folder proxy scanning (.LRV / _Proxy / Proxies/), pairing & sidebar filters verified!")


def test_qt6_ui_nle_loader_drop_and_inspector() -> None:
    print("[4/5] Testing Qt6 NLEProjectLoaderDialog, Drag-Drop Classification & MainWindow Integration...")
    from PySide6.QtWidgets import QApplication

    from ui.drop_utils import classify_paths
    from ui.main_window import MainWindow
    from ui.nle_project_dialog import NLEProjectLoaderDialog

    if "--smoke-test" not in sys.argv:
        sys.argv.append("--smoke-test")
    app = QApplication.instance() or QApplication(sys.argv)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "Proxies").mkdir()
        a_orig = root / "A001.MP4"
        a_prx = root / "Proxies" / "A001_Proxy.mov"
        a_orig.write_bytes(b"\x00" * 512)
        a_prx.write_bytes(b"\x00" * 512)
        prproj = root / "Demo.prproj"
        prproj.write_bytes(
            gzip.compress(
                f'<PremiereData><Media ObjectUID="1"><ActualMediaFilePath>{a_orig}</ActualMediaFilePath></Media></PremiereData>'.encode("utf-8")
            )
        )
        dra = root / "Archive.dra"
        dra.mkdir()

        payload = classify_paths([prproj, dra, a_prx], skip_proxies=False)
        assert len(payload.nle_projects) == 2
        assert len(payload.videos) == 1

        win = MainWindow()
        win.settings.save = lambda: None
        dlg = NLEProjectLoaderDialog(prproj, parent=win)
        assert dlg.tbl.rowCount() == 1
        proj_data, plan, _merge = dlg.get_load_plan()
        assert proj_data is not None and len(plan) == 2  # A001 orig + auto-paired A001_Proxy.mov!
        dlg.close()

        # Verify sidebar & inspector show Proxy info cleanly
        clips = [
            VideoAnalysisResult(
                file_path=a_orig,
                metadata=VideoMetadata(is_proxy=False, proxy_file_path=str(a_prx), nle_source_app="Adobe Premiere Pro", nle_bin_name="CAM A"),
            ),
            VideoAnalysisResult(
                file_path=a_prx,
                metadata=VideoMetadata(is_proxy=True, original_source_path=str(a_orig), nle_source_app="Adobe Premiere Pro", nle_bin_name="Proxies"),
            ),
        ]
        win.all_clips = clips
        win.sidebar.populate_from_results(clips)
        win._apply_filters()
        assert len(win.filtered_clips) == 2
        win.inspector.load_clip(clips[1], autoplay=False)
        assert "FILE PROXY" in win.inspector.lbl_profile_details.text()
        win.close()

    print("   OK: Qt6 NLEProjectLoaderDialog, Drag-Drop & MainWindow Proxy/NLE UI verified!")


if __name__ == "__main__":
    test_premiere_prproj_gzip_and_proxies()
    test_resolve_drp_dra_and_fcpxml()
    test_folder_scan_lrv_proxy_pairing_and_filters()
    test_qt6_ui_nle_loader_drop_and_inspector()
    print("[5/5] ALL PREMIERE, RESOLVE & PROXY READER TESTS PASSED!")
