"""End-to-end verification for v-Lap Project Persistence (Zero-Reset), Action History, Undo,
and Multi-Cloud Storage Backup + Live Storage Quota Dashboard (Google Drive / Dropbox / OneDrive / Sync Folder).
"""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_FFMPEG_DECODING_HW_DEVICE_TYPES", "")

from core.cloud_storage import (
    CloudAccountConfig,
    CloudAccountStore,
    estimate_project_upload_bytes,
    fetch_cloud_quota,
    upload_projects_to_cloud,
)
from core.models import (
    CameraProfileInfo,
    ClipDecision,
    FeedbackItem,
    ProfileFamily,
    VideoAnalysisResult,
    VideoCullSettings,
    VideoMetadata,
)
from core.project_manager import ActionLogEntry, ProjectManager, project_id_for_folder


def _make_clip(path: Path, decision: ClipDecision, rating: int, note: str, order: int) -> VideoAnalysisResult:
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 4096)
    st = path.stat()
    meta = VideoMetadata(
        file_size_mb=round(st.st_size / (1024 * 1024), 4),
        duration_sec=12.5,
        width=1920,
        height=1080,
        fps=50.0,
        codec="h264",
        camera_profile=CameraProfileInfo(
            camera_make="Sony",
            profile_name="S-Log3 / S-Gamut3.Cine",
            profile_family=ProfileFamily.LOG,
            bit_depth=10,
        ),
    )
    return VideoAnalysisResult(
        file_path=path,
        mtime=st.st_mtime,
        file_size_bytes=st.st_size,
        metadata=meta,
        decision=decision,
        rating=rating,
        user_note=note,
        feedbacks=[FeedbackItem(timestamp_sec=2.5, category="Màu sắc", text="Góc quay rất đẹp, giữ lại!")],
        trim_in_sec=1.2,
        trim_out_sec=6.8,
        custom_order=order,
        overall_score=0.88,
    )


def test_project_persistence_and_history() -> None:
    print("[1/4] Testing Persistent Project Save / Zero-Reset Reload / Action History...")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        proj_dir = root / "vlap_projects"
        src_dir = root / "Wedding_Shoot_2026"
        src_dir.mkdir()

        c1 = _make_clip(src_dir / "A001_Bride.mp4", ClipDecision.PICKED, 5, "Cảnh mở đầu cực nét", 1)
        c2 = _make_clip(src_dir / "A002_Shaky.mp4", ClipDecision.REJECTED, 2, "Hơi rung đầu clip", 2)

        actions = [
            ActionLogEntry(timestamp="2026-12-27 20:00:00", category="Mở dự án", action="Quét thư mục", target="Wedding_Shoot_2026"),
            ActionLogEntry(timestamp="2026-12-27 20:01:05", category="Chấm sao", action="Đánh giá 5★", target="A001_Bride.mp4", details="0★ → 5★"),
            ActionLogEntry(timestamp="2026-12-27 20:01:20", category="Cắt Trim", action="Đặt In/Out", target="A001_Bride.mp4", details="1.2s–6.8s"),
        ]

        pm1 = ProjectManager(base_dir=proj_dir)
        summary = pm1.save_project(
            folder=src_dir,
            clips=[c1, c2],
            sequence_clips=[c1, c2],
            action_history=actions,
            active_tab="picked",
            sort_by="rating_desc",
            selected_clip=c1,
        )
        assert summary.total_clips == 2
        assert summary.picked_count == 1
        assert summary.rejected_count == 1
        assert summary.starred_count == 2
        assert summary.sequence_count == 2

        # Simulate complete app restart with a fresh ProjectManager instance
        pm2 = ProjectManager(base_dir=proj_dir)
        listed = pm2.list_projects()
        assert len(listed) == 1 and listed[0].project_id == summary.project_id

        snap = pm2.load_snapshot(summary.project_id)
        assert snap is not None
        assert snap.active_tab == "picked"
        assert snap.sort_by == "rating_desc"
        assert len(snap.action_history) == 3
        assert len(snap.sequence_paths) == 2

        restored = pm2.restore_clips_from_snapshot(snap)
        assert len(restored) == 2
        r1 = next(x for x in restored if x.filename == "A001_Bride.mp4")
        assert r1.decision == ClipDecision.PICKED
        assert r1.rating == 5
        assert r1.user_note == "Cảnh mở đầu cực nét"
        assert abs(r1.trim_in_sec - 1.2) < 1e-6 and abs(r1.trim_out_sec - 6.8) < 1e-6
        assert len(r1.feedbacks) == 1 and r1.feedbacks[0].category == "Màu sắc"

        # Rename, Pin, CSV export, and Remove from history (source media must remain intact!)
        pm2.rename_project(summary.project_id, "Wedding VIP 2026")
        assert pm2.toggle_pin(summary.project_id) is True
        csv_out = root / "history.csv"
        pm2.export_action_history_csv(snap.action_history, csv_out)
        assert csv_out.exists() and "A001_Bride.mp4" in csv_out.read_text(encoding="utf-8-sig")

        pm2.remove_project_from_history(summary.project_id)
        assert pm2.list_projects() == []
        assert (src_dir / "A001_Bride.mp4").exists(), "Removing from history MUST NEVER delete user video files!"
    print("   OK: Project persistence, zero-reset reload, pin/rename/CSV & safe history removal passed!")


def test_cloud_sync_folder_and_mock_apis() -> None:
    print("[2/4] Testing Cloud Quota + Upload for Sync Folder, Google Drive v3, Dropbox v2 & OneDrive Graph...")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pm = ProjectManager(base_dir=root / "projects")
        src_dir = root / "TVC_Project"
        src_dir.mkdir()
        c1 = _make_clip(src_dir / "Hero_Shot.mp4", ClipDecision.PICKED, 5, "Best hero take", 1)
        c2 = _make_clip(src_dir / "Unused.mp4", ClipDecision.UNDECIDED, 0, "", 0)
        summary = pm.save_project(
            folder=src_dir,
            clips=[c1, c2],
            sequence_clips=[c1],
            action_history=[ActionLogEntry("2026-12-27 21:00:00", "Chọn/Loại", "Gắn nhãn picked", "Hero_Shot.mp4")],
        )
        snap = pm.load_snapshot(summary.project_id)
        assert snap is not None

        # A) Local Desktop Sync Folder (Google Drive Desktop / Dropbox / OneDrive PC)
        sync_root = root / "GoogleDrive_Desktop"
        sync_root.mkdir()
        acc_local = CloudAccountConfig(
            label="Drive PC",
            provider="sync_folder",
            local_sync_path=str(sync_root),
            remote_root_folder="v-Lap_Projects",
        )
        q_local = fetch_cloud_quota(acc_local)
        assert not q_local.error and q_local.total_bytes > 0
        assert abs((q_local.used_percent + q_local.free_percent) - 100.0) < 0.05
        est_meta, cnt_meta = estimate_project_upload_bytes([snap], pm, "metadata_only")
        est_picked, cnt_picked = estimate_project_upload_bytes([snap], pm, "picked_and_metadata")
        assert est_picked > est_meta and cnt_picked > cnt_meta

        ok, msg, nfiles = upload_projects_to_cloud(acc_local, [snap], pm, upload_mode="picked_and_metadata")
        assert ok and nfiles >= 6, f"Sync folder upload failed: {msg}"
        proj_remote = sync_root / "v-Lap_Projects" / f"TVC_Project_{summary.project_id[:6]}"
        assert (proj_remote / "Project_Data" / "vLap_Project_Snapshot.json").exists()
        assert (proj_remote / "Project_Data" / "Action_History.csv").exists()
        assert (proj_remote / "Project_Data" / "Clips_Report.csv").exists()
        assert (proj_remote / "Project_Data" / "Notes_and_Feedback.md").exists()
        assert (proj_remote / "Project_Data" / "Premiere_Resolve_Selects.xml").exists()
        assert (proj_remote / "Picked_Videos" / "Hero_Shot.mp4").exists()
        assert not (proj_remote / "Picked_Videos" / "Unused.mp4").exists()

        # Verify ProjectManager marked project as synced
        updated_sum = pm.get_summary(summary.project_id)
        assert updated_sum and updated_sum.cloud_synced_at and updated_sum.cloud_provider == "Drive PC"

        # B) Unified Mock HTTP Server simulating Google Drive API v3, Dropbox API v2, and OneDrive Graph API!
        uploaded_log = {"gdrive": [], "dropbox": [], "onedrive": []}

        class MockCloudHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send_json(self, code: int, payload: dict, extra_headers: dict | None = None):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for k, v in (extra_headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.startswith("/drive/v3/about"):
                    self._send_json(200, {
                        "user": {"displayName": "Test Editor", "emailAddress": "editor@gmail.com"},
                        "storageQuota": {
                            "limit": str(15 * 1024**3),
                            "usage": str(6 * 1024**3),
                            "usageInDriveTrash": str(512 * 1024**2),
                        },
                    })
                elif self.path.startswith("/drive/v3/files"):
                    self._send_json(200, {"files": []})
                elif self.path.startswith("/v1.0/me/drive"):
                    self._send_json(200, {
                        "owner": {"user": {"displayName": "OneDrive Pro", "email": "pro@outlook.com"}},
                        "quota": {
                            "total": 1000 * 1024**3,
                            "used": 250 * 1024**3,
                            "remaining": 750 * 1024**3,
                            "deleted": 10 * 1024**3,
                        },
                    })
                else:
                    self._send_json(404, {"error": self.path})

            def do_POST(self):
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b""
                if self.path.startswith("/drive/v3/files"):
                    meta = json.loads(raw.decode("utf-8"))
                    self._send_json(200, {"id": f"folder_{meta.get('name', 'x')}"})
                elif self.path.startswith("/upload/drive/v3/files"):
                    meta = json.loads(raw.decode("utf-8"))
                    fname = meta.get("name", "unknown")
                    host = f"http://127.0.0.1:{self.server.server_address[1]}"
                    self._send_json(200, {}, {"Location": f"{host}/gdrive_put/{fname}"})
                elif self.path.startswith("/2/users/get_current_account"):
                    self._send_json(200, {"name": {"display_name": "Dropbox Pro"}, "email": "pro@dropbox.test"})
                elif self.path.startswith("/2/users/get_space_usage"):
                    self._send_json(200, {
                        "used": 256 * 1024**2,
                        "allocation": {".tag": "individual", "allocated": 2048 * 1024**2},
                    })
                elif self.path.startswith("/2/files/upload"):
                    api_arg = json.loads(self.headers.get("Dropbox-API-Arg", "{}"))
                    uploaded_log["dropbox"].append((api_arg.get("path", ""), len(raw)))
                    self._send_json(200, {"id": "id:dbx_ok"})
                else:
                    self._send_json(404, {"error": self.path})

            def do_PUT(self):
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b""
                if self.path.startswith("/gdrive_put/"):
                    uploaded_log["gdrive"].append((self.path.split("/gdrive_put/", 1)[1], len(raw)))
                    self._send_json(200, {"id": "gdrive_file_ok"})
                elif self.path.startswith("/v1.0/me/drive/root:/"):
                    uploaded_log["onedrive"].append((self.path, len(raw)))
                    self._send_json(200, {"id": "onedrive_file_ok"})
                else:
                    self._send_json(404, {"error": self.path})

        with socketserver.TCPServer(("127.0.0.1", 0), MockCloudHandler) as srv:
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1) Google Drive API v3 Quota & Resumable Upload
                acc_gd = CloudAccountConfig(
                    label="My Google Drive",
                    provider="google_drive",
                    access_token="mock_gd_token",
                    api_base_override=base,
                )
                q_gd = fetch_cloud_quota(acc_gd)
                assert not q_gd.error, q_gd.error
                assert q_gd.total_bytes == 15 * 1024**3
                assert q_gd.used_bytes == 6 * 1024**3
                assert q_gd.free_bytes == 9 * 1024**3
                assert abs(q_gd.used_percent - 40.0) < 0.01
                assert abs(q_gd.free_percent - 60.0) < 0.01
                ok_gd, msg_gd, n_gd = upload_projects_to_cloud(acc_gd, [snap], pm, upload_mode="picked_and_metadata")
                assert ok_gd and n_gd >= 6 and len(uploaded_log["gdrive"]) >= 6, msg_gd

                # 2) Dropbox API v2 Quota & Upload
                acc_dbx = CloudAccountConfig(
                    label="My Dropbox",
                    provider="dropbox",
                    access_token="mock_dbx_token",
                    api_base_override=base,
                )
                q_dbx = fetch_cloud_quota(acc_dbx)
                assert not q_dbx.error, q_dbx.error
                assert abs(q_dbx.used_percent - 12.5) < 0.01
                assert abs(q_dbx.free_percent - 87.5) < 0.01
                ok_dbx, msg_dbx, n_dbx = upload_projects_to_cloud(acc_dbx, [snap], pm, upload_mode="metadata_only")
                assert ok_dbx and n_dbx >= 5 and len(uploaded_log["dropbox"]) >= 5, msg_dbx

                # 3) OneDrive Graph API Quota & Upload
                acc_od = CloudAccountConfig(
                    label="My OneDrive",
                    provider="onedrive",
                    access_token="mock_od_token",
                    api_base_override=base,
                )
                q_od = fetch_cloud_quota(acc_od)
                assert not q_od.error, q_od.error
                assert abs(q_od.used_percent - 25.0) < 0.01
                assert abs(q_od.free_percent - 75.0) < 0.01
                ok_od, msg_od, n_od = upload_projects_to_cloud(acc_od, [snap], pm, upload_mode="metadata_only")
                assert ok_od and n_od >= 5 and len(uploaded_log["onedrive"]) >= 5, msg_od
            finally:
                srv.shutdown()

    print("   OK: Google Drive (40%/60%), Dropbox (12.5%/87.5%), OneDrive (25%/75%) & Sync Folder verified!")


def test_ui_main_window_auto_resume_undo_and_dialogs() -> None:
    print("[3/4] Testing MainWindow Zero-Reset Auto-Resume, Action Log, Undo & Dialogs (Headless Qt6)...")
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication

    from ui.cloud_sync_dialog import CloudSyncDialog
    from ui.main_window import MainWindow
    from ui.project_history_dialog import ProjectHistoryDialog

    if "--smoke-test" not in sys.argv:
        sys.argv.append("--smoke-test")
    app = QApplication.instance() or QApplication(sys.argv)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pm = ProjectManager(base_dir=root / "projects")
        cstore = CloudAccountStore(path=root / "cloud_accounts.json")
        src_dir = root / "Client_Film_01"
        src_dir.mkdir()
        c1 = _make_clip(src_dir / "Scene01.mp4", ClipDecision.UNDECIDED, 0, "", 0)
        c2 = _make_clip(src_dir / "Scene02.mp4", ClipDecision.UNDECIDED, 0, "", 0)

        # Window 1: perform edits, ratings, pick, timeline, undo, then close
        w1 = MainWindow()
        w1.settings.save = lambda: None  # Keep user's real ~/.vlap/settings.json untouched during test
        w1.project_manager = pm
        w1.cloud_store = cstore
        w1.current_folder = src_dir
        w1.current_project_id = project_id_for_folder(src_dir)
        w1.current_project_name = "Client_Film_01"
        w1.all_clips = [c1, c2]
        w1._apply_filters()

        w1._set_clip_decision(c1, ClipDecision.PICKED)
        w1._set_clip_rating(c1, 5)
        w1._set_clip_rating(c1, 3)
        assert c1.rating == 3

        # Undo should revert rating 3 -> 5!
        ok_undo, msg_undo = w1._undo_last_action()
        assert ok_undo and c1.rating == 5, f"Undo failed: {msg_undo}"

        w1.sequence_panel.add_clips([c1, c2])
        w1._on_sequence_changed(w1.sequence_panel.clips())
        w1._switch_tab("picked")
        w1._flush_cache_now()
        saved_pid = w1.current_project_id
        assert saved_pid and len(w1.action_history) >= 5
        w1.close()

        # Window 2: simulate fresh restart -> auto-restore saved project!
        w2 = MainWindow()
        w2.settings.save = lambda: None
        w2.project_manager = pm
        w2.cloud_store = cstore
        w2.settings.auto_reopen_last_project = True
        w2.settings.last_project_id = saved_pid
        w2._auto_restore_last_project()

        assert w2.current_project_id == saved_pid
        assert len(w2.all_clips) == 2
        restored_c1 = next(x for x in w2.all_clips if x.filename == "Scene01.mp4")
        assert restored_c1.decision == ClipDecision.PICKED
        assert restored_c1.rating == 5
        assert w2.sequence_panel.count() == 2
        assert w2.criteria.tab_mode == "picked"
        assert len(w2.action_history) >= 5

        # Test ProjectHistoryDialog
        hdlg = ProjectHistoryDialog(
            pm=pm,
            settings=w2.settings,
            current_project_id=w2.current_project_id,
            current_action_history=w2.action_history,
            parent=w2,
        )
        assert hdlg.tbl_proj.rowCount() == 1
        assert hdlg.tbl_act.rowCount() >= 5
        hdlg.close()

        # Test CloudSyncDialog + CloudQuotaBarWidget rendering + Quota readout
        sync_dir = root / "CloudDrive"
        sync_dir.mkdir()
        cstore.upsert_account(
            CloudAccountConfig(
                label="Google Drive PC",
                provider="sync_folder",
                local_sync_path=str(sync_dir),
            )
        )
        cdlg = CloudSyncDialog(pm=pm, store=cstore, selected_project_ids=[saved_pid], parent=w2)
        if cdlg._quota_worker and cdlg._quota_worker.isRunning():
            cdlg._quota_worker.wait(4000)
        q_live = fetch_cloud_quota(cstore.list_accounts()[0])
        cdlg._on_quota_ready(q_live)
        assert cdlg.lbl_m_total[1].text() not in ("", "—")
        assert "%" in cdlg.lbl_m_used[1].text()
        assert "%" in cdlg.lbl_m_free[1].text()
        assert "%" in cdlg.lbl_m_after[1].text() or "Thiếu" in cdlg.lbl_m_after[1].text()

        # Render visual quota bar offscreen to confirm zero paint errors
        pmap = QPixmap(600, 32)
        cdlg.quota_bar.resize(600, 32)
        cdlg.quota_bar.render(pmap)
        assert not pmap.isNull()
        cdlg.close()
        w2.close()

    print("   OK: Headless Qt6 MainWindow auto-resume, Undo, ProjectHistoryDialog & CloudSyncDialog passed!")


if __name__ == "__main__":
    test_project_persistence_and_history()
    test_cloud_sync_folder_and_mock_apis()
    test_ui_main_window_auto_resume_undo_and_dialogs()
    print("[4/4] ALL PROJECT PERSISTENCE, ACTION HISTORY & CLOUD STORAGE TESTS PASSED!")
