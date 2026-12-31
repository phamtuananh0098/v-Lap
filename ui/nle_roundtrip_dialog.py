"""Bi-Directional NLE Round-Trip Hub Dialog (VideoPickLab <-> Adobe Premiere Pro <-> DaVinci Resolve)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import VideoAnalysisResult
from core.nle_bridge import (
    InstalledNLEs,
    NLEImportSummary,
    detect_installed_nles,
    export_premiere_jsx_helper,
    export_premiere_xml_pro,
    export_resolve_color_csv,
    export_resolve_fcpxml,
    export_resolve_sync_script,
    import_nle_timeline,
    install_resolve_utility_script,
    launch_in_nle,
    nle_clip_colors,
    push_live_to_resolve,
    resolve_input_color_space,
)


class NLERoundTripDialog(QDialog):
    """Studio Round-Trip Hub between VideoPickLab, Adobe Premiere Pro, and DaVinci Resolve."""

    timeline_synced = Signal(object)  # NLEImportSummary
    open_nle_project_requested = Signal(object)  # Path (.prproj / .drp / .dra)

    def __init__(
        self,
        export_clips: Sequence[VideoAnalysisResult],
        all_folder_clips: Sequence[VideoAnalysisResult],
        default_dir: Optional[Path] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("v-Lap V1.1 — ⇄ Đồng bộ 2 chiều: Adobe Premiere Pro 2022+ ↔ DaVinci Resolve 19+")
        self.resize(900, 700)

        self.export_clips: List[VideoAnalysisResult] = list(export_clips)
        self.all_folder_clips: List[VideoAnalysisResult] = list(all_folder_clips)
        self.default_dir = default_dir or Path.home()
        self.nles: InstalledNLEs = detect_installed_nles()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        # Header NLE Detection Status
        hdr = QFrame()
        hdr.setStyleSheet("background:#161A23; border:1px solid #2A3142; border-radius:8px;")
        h_lay = QHBoxLayout(hdr)
        h_lay.setContentsMargins(12, 8, 12, 8)
        lbl_h = QLabel(f"🎬 Phát hiện trên máy:  <b>{self.nles.summary}</b>")
        lbl_h.setStyleSheet("color:#38BDF8; font-size:12px; border:none;")
        lbl_cnt = QLabel(f"Đang chuẩn bị: {len(self.export_clips)} clip")
        lbl_cnt.setStyleSheet("color:#34D399; font-weight:700; font-size:12px; border:none;")
        h_lay.addWidget(lbl_h, 1)
        h_lay.addWidget(lbl_cnt)
        lay.addWidget(hdr)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_export_tab(), "📤 1. Đẩy sang Premiere / Resolve")
        self.tabs.addTab(self._build_import_tab(), "📥 2. Đồng bộ ngược từ Premiere / Resolve")
        self.tabs.addTab(self._build_relink_tab(), "🔄 3. Premiere ↔ Resolve & Relink Chỉnh Màu")
        lay.addWidget(self.tabs, 1)

        # Close button
        bot = QHBoxLayout()
        bot.addStretch()
        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)
        bot.addWidget(btn_close)
        lay.addLayout(bot)

    # ==================== TAB 1: EXPORT TO PREMIERE & RESOLVE ====================
    def _build_export_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(9)

        # Sequence Name & Options
        opt_row = QHBoxLayout()
        opt_row.addWidget(QLabel("Tên Sequence / Timeline:"))
        self.ed_seq_name = QLineEdit("vLap_V1_1_RoundTrip")
        opt_row.addWidget(self.ed_seq_name, 1)
        self.chk_bins = QCheckBox("Tự tạo Bin chia theo Camera Color Profile (S-Log3 / C-Log / D-Log / Rec.709)")
        self.chk_bins.setChecked(True)
        opt_row.addWidget(self.chk_bins)
        lay.addLayout(opt_row)

        # Color Space Transform (CST) Preview Table
        lbl_tbl = QLabel("Bảng ánh xạ Camera Profile → DaVinci Resolve Input Color Space & Nhãn màu NLE:")
        lbl_tbl.setStyleSheet("color:#9CA3AF; font-size:11px; font-weight:600;")
        lay.addWidget(lbl_tbl)

        self.tbl_cst = QTableWidget(len(self.export_clips), 6)
        self.tbl_cst.setHorizontalHeaderLabels([
            "Tên file", "Profile phát hiện", "Resolve Input Color Space", "Nhãn màu", "Cắt In→Out", "Feedback"
        ])
        self.tbl_cst.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_cst.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl_cst.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_cst.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_cst.setMaximumHeight(220)

        for row, item in enumerate(self.export_clips):
            prof = item.metadata.camera_profile
            cst = resolve_input_color_space(prof)
            p_col, r_col, _j = nle_clip_colors(prof, item.rating)
            trim_txt = f"{item.trim_in_sec:.1f}s → {item.effective_out_sec:.1f}s" if item.has_trim else f"Full ({item.metadata.duration_sec:.1f}s)"
            vals = [
                item.filename,
                prof.short_badge,
                cst,
                f"{p_col} / {r_col}",
                trim_txt,
                f"{len(item.feedbacks)} mốc" if item.feedbacks else "—",
            ]
            for col, v in enumerate(vals):
                self.tbl_cst.setItem(row, col, QTableWidgetItem(v))
        lay.addWidget(self.tbl_cst)

        # --- Adobe Premiere Pro 2022+ Card ---
        g_prem = QGroupBox("Adobe Premiere Pro 2022+ (SMPTE Timecode + Video & Stereo Audio + Metadata Panel + Label Colors)")
        gp_lay = QHBoxLayout(g_prem)
        self.chk_open_prem = QCheckBox("Mở Premiere Pro ngay sau khi xuất")
        self.chk_open_prem.setEnabled(bool(self.nles.premiere_exe))
        btn_prem = QPushButton("🟣 Xuất gói Premiere Pro 2022+ (.xml + .jsx)")
        btn_prem.setObjectName("PrimaryBtn")
        btn_prem.clicked.connect(self._export_premiere_bundle)
        gp_lay.addWidget(self.chk_open_prem)
        gp_lay.addStretch()
        gp_lay.addWidget(btn_prem)
        lay.addWidget(g_prem)

        # --- DaVinci Resolve 19+ Card ---
        g_res = QGroupBox("DaVinci Resolve 19+ (FCPXML 1.11 · RCM v2 DaVinci Wide Gamut · Free & Studio)")
        gr_lay = QVBoxLayout(g_res)
        self.chk_dwg_rcm = QCheckBox("Tự bật chuẩn màu DaVinci Wide Gamut / Intermediate (RCM v2 — Resolve 19+)")
        self.chk_dwg_rcm.setChecked(True)
        gr_lay.addWidget(self.chk_dwg_rcm)

        gr_row1 = QHBoxLayout()
        btn_res_bundle = QPushButton("🎨 Xuất gói Resolve 19+ (.fcpxml 1.11 + CSV + .py)")
        btn_res_bundle.setObjectName("SuccessBtn")
        btn_res_bundle.clicked.connect(self._export_resolve_bundle)

        btn_res_util = QPushButton("📌 Cài vào Menu Scripts Resolve 19+ (Free & Studio)")
        btn_res_util.clicked.connect(self._install_resolve_menu_script)

        btn_res_live = QPushButton("⚡ Đẩy Live API (Studio)")
        btn_res_live.setObjectName("PrimaryBtn")
        btn_res_live.setEnabled(bool(self.nles.resolve_script_modules))
        btn_res_live.clicked.connect(self._push_live_resolve)

        gr_row1.addWidget(btn_res_bundle, 1)
        gr_row1.addWidget(btn_res_util, 1)
        gr_row1.addWidget(btn_res_live)
        gr_lay.addLayout(gr_row1)

        lbl_res_tip = QLabel(
            "Tối ưu Resolve 19/20/21+: Bấm 'Cài vào Menu Scripts Resolve 19+' để chạy 1-click trong Workspace → Scripts → Utility → vLap_V1_1_Sync "
            "(hoạt động trên cả Resolve Free & Studio!), tự gán đúng Input Color Space (S-Log3/C-Log3/D-Log/Apple Log/HLG) & Feedback Markers."
        )
        lbl_res_tip.setWordWrap(True)
        lbl_res_tip.setStyleSheet("color:#9CA3AF; font-size:11px;")
        gr_lay.addWidget(lbl_res_tip)
        lay.addWidget(g_res)

        lay.addStretch()
        return w

    # ==================== TAB 2: IMPORT / SYNC BACK FROM NLE ====================
    def _build_import_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        lbl = QLabel(
            "Sau khi bạn cắt dựng, đổi thứ tự hoặc cắm Marker ghi chú bên <b>Adobe Premiere Pro</b> hay <b>DaVinci Resolve</b>, "
            "hãy Export XML / FCPXML / EDL rồi chọn file tại đây để đồng bộ ngược toàn bộ điểm cắt, thứ tự dựng và Marker về VideoPickLab."
        )
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color:#D1D5DB; font-size:12px;")
        lay.addWidget(lbl)

        row = QHBoxLayout()
        self.ed_import_file = QLineEdit()
        self.ed_import_file.setPlaceholderText("Chọn file .xml (Premiere/Resolve), .fcpxml (Resolve), hoặc .edl...")
        btn_browse = QPushButton("Chọn file NLE...")
        btn_browse.clicked.connect(self._browse_import_nle)
        row.addWidget(self.ed_import_file, 1)
        row.addWidget(btn_browse)
        lay.addLayout(row)

        btn_sync = QPushButton("⇄ Đồng bộ ngược về VideoPickLab (Thứ tự · Điểm cắt In/Out · Markers)")
        btn_sync.setObjectName("PrimaryBtn")
        btn_sync.setFixedHeight(38)
        btn_sync.clicked.connect(self._run_import_sync)
        lay.addWidget(btn_sync)

        self.lbl_import_result = QLabel("")
        self.lbl_import_result.setWordWrap(True)
        self.lbl_import_result.setStyleSheet(
            "background:#11141B; border:1px solid #262C3A; border-radius:6px; padding:10px; color:#A7F3D0; font-size:12px;"
        )
        self.lbl_import_result.setVisible(False)
        lay.addWidget(self.lbl_import_result)

        # Direct Premiere (.prproj) / DaVinci Resolve (.drp / .dra) + Proxy Project Opener
        g_proj = QGroupBox("Đọc trực tiếp toàn bộ Source & File Proxy từ Project Premiere Pro / DaVinci Resolve")
        gp = QVBoxLayout(g_proj)
        gp_desc = QLabel(
            "Mở thẳng file dự án Premiere (.prproj), DaVinci Resolve (.drp), hoặc thư mục Resolve Archive (.dra) — "
            "tự động đọc cả File Gốc lẫn File Proxy (_Proxy / Proxy/ / .LRV), tự ghép cặp và cho phép relink nếu đổi ổ đĩa!"
        )
        gp_desc.setWordWrap(True)
        gp_desc.setStyleSheet("color:#9CA3AF; font-size:11px;")
        gp.addWidget(gp_desc)
        gp_row = QHBoxLayout()
        btn_open_pr = QPushButton("🟣 Mở Project Premiere (.prproj) + Proxy...")
        btn_open_pr.setObjectName("PrimaryBtn")
        btn_open_pr.clicked.connect(
            lambda: self._browse_and_emit_project("Adobe Premiere Pro Project (*.prproj);;All NLE Projects (*.prproj *.drp *.fcpxml *.xml *.edl)")
        )
        btn_open_drp = QPushButton("🟢 Mở Project Resolve (.drp / .fcpxml) + Proxy...")
        btn_open_drp.setObjectName("SuccessBtn")
        btn_open_drp.clicked.connect(
            lambda: self._browse_and_emit_project("DaVinci Resolve (*.drp *.fcpxml *.xml);;All NLE Projects (*.prproj *.drp *.fcpxml *.xml *.edl)")
        )
        btn_open_dra = QPushButton("📁 Mở thư mục Resolve Archive (.dra)...")
        btn_open_dra.clicked.connect(self._browse_and_emit_dra)
        gp_row.addWidget(btn_open_pr)
        gp_row.addWidget(btn_open_drp)
        gp_row.addWidget(btn_open_dra)
        gp.addLayout(gp_row)
        lay.addWidget(g_proj)

        lay.addStretch()
        return w

    # ==================== TAB 3: PREMIERE <-> RESOLVE CONVERTER & GRADED RELINK ====================
    def _build_relink_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(12)

        # Workflow A: Premiere XML -> DaVinci Resolve Color Grading
        g_p2r = QGroupBox("Luồng A: Adobe Premiere Pro (.xml)  ➜  DaVinci Resolve (Color Grading chuẩn Profile)")
        p2r_lay = QVBoxLayout(g_p2r)
        p2r_desc = QLabel(
            "Nhập file XML vừa dựng xong từ Premiere Pro → VideoPickLab giữ nguyên toàn bộ cut & thứ tự, tự gắn thêm "
            "Input Color Space (S-Log3/C-Log3/D-Log/HLG) đã quét và xuất thẳng gói FCPXML + Color CSV + Script cho DaVinci Resolve!"
        )
        p2r_desc.setWordWrap(True)
        p2r_desc.setStyleSheet("color:#9CA3AF; font-size:11px;")
        p2r_lay.addWidget(p2r_desc)

        r1 = QHBoxLayout()
        self.ed_p2r_xml = QLineEdit()
        self.ed_p2r_xml.setPlaceholderText("Chọn file XML xuất từ Adobe Premiere Pro...")
        b_p2r_br = QPushButton("Chọn XML...")
        b_p2r_br.clicked.connect(lambda: self._pick_file(self.ed_p2r_xml, "NLE Timeline (*.xml *.fcpxml *.edl)"))
        b_p2r_go = QPushButton("🎨 Chuyển sang gói DaVinci Resolve")
        b_p2r_go.setObjectName("SuccessBtn")
        b_p2r_go.clicked.connect(self._convert_premiere_to_resolve)
        r1.addWidget(self.ed_p2r_xml, 1)
        r1.addWidget(b_p2r_br)
        r1.addWidget(b_p2r_go)
        p2r_lay.addLayout(r1)
        lay.addWidget(g_p2r)

        # Workflow B: DaVinci Resolve Graded Renders -> Premiere Pro XML Relink
        g_r2p = QGroupBox("Luồng B: DaVinci Resolve (File đã chỉnh màu)  ➜  Adobe Premiere Pro (Relink tự động)")
        r2p_lay = QVBoxLayout(g_r2p)
        r2p_desc = QLabel(
            "Sau khi chỉnh màu bên DaVinci Resolve và xuất Individual Clips (.mov ProRes / .mp4) vào 1 thư mục, "
            "chọn thư mục file đã chỉnh màu tại đây. VideoPickLab sẽ tự động ghép nối (relink) từng clip sang bản đã chỉnh màu "
            "và xuất file XML hoàn chỉnh để mở lại ngay trong Adobe Premiere Pro!"
        )
        r2p_desc.setWordWrap(True)
        r2p_desc.setStyleSheet("color:#9CA3AF; font-size:11px;")
        r2p_lay.addWidget(r2p_desc)

        r2 = QHBoxLayout()
        self.ed_r2p_folder = QLineEdit()
        self.ed_r2p_folder.setPlaceholderText("Chọn thư mục chứa các clip đã Render chỉnh màu từ DaVinci Resolve...")
        b_r2p_dir = QPushButton("Chọn thư mục Graded...")
        b_r2p_dir.clicked.connect(self._pick_graded_folder)
        r2.addWidget(self.ed_r2p_folder, 1)
        r2.addWidget(b_r2p_dir)
        r2p_lay.addLayout(r2)

        r3 = QHBoxLayout()
        self.ed_r2p_src_xml = QLineEdit()
        self.ed_r2p_src_xml.setPlaceholderText("(Tùy chọn) File XML/FCPXML từ Resolve — để trống sẽ dùng Timeline hiện tại của VideoPickLab")
        b_r2p_xml = QPushButton("Chọn XML/FCPXML...")
        b_r2p_xml.clicked.connect(lambda: self._pick_file(self.ed_r2p_src_xml, "NLE Timeline (*.xml *.fcpxml *.edl)"))
        r3.addWidget(self.ed_r2p_src_xml, 1)
        r3.addWidget(b_r2p_xml)
        r2p_lay.addLayout(r3)

        b_r2p_go = QPushButton("🟣 Relink sang file đã chỉnh màu & Xuất XML về Premiere Pro")
        b_r2p_go.setObjectName("PrimaryBtn")
        b_r2p_go.setFixedHeight(36)
        b_r2p_go.clicked.connect(self._relink_resolve_to_premiere)
        r2p_lay.addWidget(b_r2p_go)
        lay.addWidget(g_r2p)

        lay.addStretch()
        return w

    # ==================== HANDLERS ====================
    def _browse_and_emit_project(self, flt: str) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Chọn Project Premiere Pro / DaVinci Resolve", str(self.default_dir), flt)
        if fp:
            self.accept()
            self.open_nle_project_requested.emit(Path(fp))

    def _browse_and_emit_dra(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục DaVinci Resolve Archive (.dra)", str(self.default_dir))
        if d:
            self.accept()
            self.open_nle_project_requested.emit(Path(d))

    def _pick_file(self, line_edit: QLineEdit, flt: str) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Chọn file NLE", str(self.default_dir), flt)
        if fp:
            line_edit.setText(fp)

    def _pick_graded_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục file đã Render chỉnh màu từ Resolve", str(self.default_dir))
        if d:
            self.ed_r2p_folder.setText(d)

    def _open_folder(self, folder: Path) -> None:
        if os.name == "nt" and folder.exists():
            subprocess.Popen(["explorer", str(folder)])

    def _export_premiere_bundle(self) -> None:
        if not self.export_clips:
            QMessageBox.warning(self, "Chưa có clip", "Chưa có clip nào để xuất sang Premiere Pro.")
            return
        seq_name = self.ed_seq_name.text().strip() or "VideoPickLab_Premiere"
        fp, _ = QFileDialog.getSaveFileName(
            self, "Lưu file Premiere Pro XML", str(self.default_dir / f"{seq_name}.xml"), "Premiere FCP7 XML (*.xml)"
        )
        if not fp:
            return
        xml_path = Path(fp)
        jsx_path = xml_path.with_suffix(".jsx")
        n_clips, _ = export_premiere_xml_pro(
            self.export_clips,
            xml_path,
            seq_name=seq_name,
            include_profile_bins=self.chk_bins.isChecked(),
        )
        export_premiere_jsx_helper(xml_path, jsx_path, items=self.export_clips, seq_name=seq_name)

        msg = (
            f"Đã xuất thành công gói Adobe Premiere Pro ({n_clips} clip, kèm Video + Stereo Audio + Profile Bins + Feedback Markers):\n"
            f"• XML: {xml_path.name}\n"
            f"• Script hỗ trợ: {jsx_path.name}\n\n"
            "Cách mở nhanh: Trong Premiere Pro bấm Ctrl+I (File → Import) chọn file .xml vừa xuất."
        )
        if self.chk_open_prem.isChecked() and self.nles.premiere_exe:
            launch_in_nle(self.nles.premiere_exe, xml_path)
            msg += "\n\nĐã tự động mở Adobe Premiere Pro!"
        QMessageBox.information(self, "Xuất Premiere Pro thành công", msg)

    def _export_resolve_bundle(self) -> None:
        if not self.export_clips:
            QMessageBox.warning(self, "Chưa có clip", "Chưa có clip nào để xuất sang DaVinci Resolve.")
            return
        dest = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu gói đồng bộ DaVinci Resolve", str(self.default_dir))
        if not dest:
            return
        out_dir = Path(dest)
        seq_name = self.ed_seq_name.text().strip() or "VideoPickLab_Resolve"

        fcpxml_p = out_dir / f"{seq_name}.fcpxml"
        fcp7_p = out_dir / f"{seq_name}_FCP7.xml"
        csv_p = out_dir / f"{seq_name}_ResolveColorMetadata.csv"
        py_p = out_dir / f"{seq_name}_AutoSetupInResolve.py"

        export_resolve_fcpxml(self.export_clips, fcpxml_p, project_name=seq_name)
        export_premiere_xml_pro(self.export_clips, fcp7_p, seq_name=seq_name, include_profile_bins=self.chk_bins.isChecked())
        export_resolve_color_csv(self.export_clips, csv_p)
        export_resolve_sync_script(
            self.export_clips,
            py_p,
            timeline_name=seq_name,
            enable_dwg_rcm=self.chk_dwg_rcm.isChecked(),
        )

        self._open_folder(out_dir)
        QMessageBox.information(
            self,
            "Đã xuất trọn bộ DaVinci Resolve",
            f"Đã tạo 4 file đồng bộ Edit + Color Grading cho {len(self.export_clips)} clip tại:\n{out_dir}\n\n"
            f"1. {fcpxml_p.name} (Import Timeline chuẩn Resolve)\n"
            f"2. {fcp7_p.name} (XML đa nền tảng kèm Profile Bins)\n"
            f"3. {csv_p.name} (Import Metadata để tự gán Input Color Space)\n"
            f"4. {py_p.name} (Chạy trong Resolve Console để tự dựng Bin + Color Space + Markers)",
        )

    def _install_resolve_menu_script(self) -> None:
        if not self.export_clips:
            QMessageBox.warning(self, "Chưa có clip", "Chưa có clip nào để đồng bộ sang DaVinci Resolve 19+.")
            return
        seq_name = self.ed_seq_name.text().strip() or "vLap_V1_1_Resolve19_Timeline"
        ok, msg = install_resolve_utility_script(
            self.export_clips,
            self.nles,
            timeline_name=seq_name,
            enable_dwg_rcm=self.chk_dwg_rcm.isChecked(),
        )
        if ok:
            QMessageBox.information(self, "Đã cài vào Menu DaVinci Resolve 19+", msg)
        else:
            QMessageBox.warning(self, "Không thể cài script", msg)

    def _push_live_resolve(self) -> None:
        if not self.export_clips:
            QMessageBox.warning(self, "Chưa có clip", "Chưa có clip nào để đẩy sang DaVinci Resolve.")
            return
        seq_name = self.ed_seq_name.text().strip() or "vLap_V1_1_Resolve19_Timeline"
        ok, msg = push_live_to_resolve(
            self.export_clips,
            self.nles,
            timeline_name=seq_name,
            enable_dwg_rcm=self.chk_dwg_rcm.isChecked(),
        )
        if ok:
            QMessageBox.information(self, "Đồng bộ trực tiếp thành công", msg)
        else:
            QMessageBox.warning(self, "Chưa đẩy trực tiếp được", msg)

    def _browse_import_nle(self) -> None:
        self._pick_file(self.ed_import_file, "Premiere / Resolve Timeline (*.xml *.fcpxml *.edl)")

    def _run_import_sync(self) -> None:
        fp = Path(self.ed_import_file.text().strip())
        if not fp.exists():
            QMessageBox.warning(self, "Chưa chọn file", "Hãy chọn file .xml, .fcpxml hoặc .edl hợp lệ.")
            return
        if not self.all_folder_clips:
            QMessageBox.warning(self, "Chưa quét thư mục", "Hãy quét thư mục source video trong VideoPickLab trước khi đồng bộ ngược.")
            return
        try:
            summary: NLEImportSummary = import_nle_timeline(fp, self.all_folder_clips)
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi đọc file NLE", f"Không thể phân tích file:\n{exc}")
            return

        self.export_clips = list(summary.ordered_clips)
        self.timeline_synced.emit(summary)

        unmatched_txt = (
            f"\n• Không tìm thấy trong thư mục hiện tại ({len(summary.unmatched_names)}): " + ", ".join(summary.unmatched_names[:5])
            if summary.unmatched_names
            else ""
        )
        self.lbl_import_result.setText(
            f"✅ Đã đồng bộ thành công từ {summary.source_format} ({summary.sequence_name}):\n"
            f"• Khớp & sắp xếp lại Timeline: {summary.matched_count} clip\n"
            f"• Cập nhật điểm cắt In/Out: {summary.synced_trims} clip\n"
            f"• Nhập thêm Marker thành Feedback: {summary.imported_markers} mốc"
            f"{unmatched_txt}"
        )
        self.lbl_import_result.setVisible(True)

    def _convert_premiere_to_resolve(self) -> None:
        fp = Path(self.ed_p2r_xml.text().strip())
        if not fp.exists():
            QMessageBox.warning(self, "Chưa chọn file XML", "Hãy chọn file .xml xuất từ Adobe Premiere Pro.")
            return
        try:
            summary = import_nle_timeline(fp, self.all_folder_clips)
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi đọc XML Premiere", str(exc))
            return
        if not summary.ordered_clips:
            QMessageBox.warning(self, "Không khớp clip", "Không khớp được clip nào với thư mục source đang mở.")
            return
        self.export_clips = list(summary.ordered_clips)
        self.timeline_synced.emit(summary)
        self.ed_seq_name.setText(f"{summary.sequence_name}_ForResolve")
        self._export_resolve_bundle()

    def _relink_resolve_to_premiere(self) -> None:
        graded_str = self.ed_r2p_folder.text().strip()
        if not graded_str or not Path(graded_str).exists():
            QMessageBox.warning(self, "Chưa chọn thư mục Graded", "Hãy chọn thư mục chứa các file đã Render chỉnh màu từ DaVinci Resolve.")
            return
        graded_dir = Path(graded_str)

        target_clips = list(self.export_clips)
        src_xml_str = self.ed_r2p_src_xml.text().strip()
        if src_xml_str and Path(src_xml_str).exists():
            try:
                summary = import_nle_timeline(Path(src_xml_str), self.all_folder_clips)
                if summary.ordered_clips:
                    target_clips = list(summary.ordered_clips)
                    self.timeline_synced.emit(summary)
            except Exception as exc:
                QMessageBox.critical(self, "Lỗi đọc XML/FCPXML nguồn", str(exc))
                return

        if not target_clips:
            QMessageBox.warning(self, "Chưa có clip", "Không có clip nào trong timeline để relink.")
            return

        fp, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu Premiere Pro XML (đã Relink sang bản chỉnh màu)",
            str(graded_dir / "VideoPickLab_Graded_ForPremiere.xml"),
            "Premiere FCP7 XML (*.xml)",
        )
        if not fp:
            return
        out_xml = Path(fp)
        total, relinked = export_premiere_xml_pro(
            target_clips,
            out_xml,
            seq_name=out_xml.stem,
            include_profile_bins=True,
            relink_graded_folder=graded_dir,
        )
        export_premiere_jsx_helper(out_xml, out_xml.with_suffix(".jsx"))
        QMessageBox.information(
            self,
            "Hoàn tất Relink Resolve → Premiere Pro",
            f"Đã xuất file XML cho Adobe Premiere Pro:\n{out_xml}\n\n"
            f"• Tổng số clip trên Timeline: {total}\n"
            f"• Đã tự động Relink sang file Graded mới: {relinked}/{total} clip!",
        )
