"""Premiere Pro (.prproj) & DaVinci Resolve (.drp / .dra / .fcpxml / .xml / .edl)
Project Source & Proxy Media Loader Dialog for v-Lap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from core.nle_project_reader import (
    NLEProjectReadResult,
    read_nle_project,
    select_project_files_to_load,
)


class NLEProjectLoaderDialog(QDialog):
    """Inspect source & proxy media inside a Premiere/Resolve project and load them into v-Lap."""

    def __init__(
        self,
        project_path: Path,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.project_path = Path(project_path)
        self.relink_dir: Optional[Path] = None
        self.result_data: Optional[NLEProjectReadResult] = None
        self._selected_files: List[Tuple[Path, Dict[str, str]]] = []
        self._merge_mode: bool = False

        self.setWindowTitle(f"🎬 Đọc Project Premiere / DaVinci Resolve (+ Proxy) — {self.project_path.name}")
        self.resize(1080, 680)
        self._build_ui()
        self._parse_project()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(9)

        # Header Summary Card
        hdr = QFrame()
        hdr.setStyleSheet("background:#11141B; border:1px solid #2A3142; border-radius:8px;")
        hl = QVBoxLayout(hdr)
        hl.setContentsMargins(12, 10, 12, 10)
        hl.setSpacing(4)

        top_r = QHBoxLayout()
        self.lbl_title = QLabel(f"🎬 Đang đọc project: {self.project_path.name}...")
        self.lbl_title.setStyleSheet("color:#F8FAFC; font-size:14px; font-weight:700;")
        self.btn_relink = QPushButton("🔗 Chọn thư mục Relink Media / Proxy...")
        self.btn_relink.setToolTip("Nếu project chép từ máy khác bị đổi ổ đĩa (Offline), chọn thư mục chứa source/proxy để nối lại tự động")
        self.btn_relink.clicked.connect(self._choose_relink_folder)
        top_r.addWidget(self.lbl_title, 1)
        top_r.addWidget(self.btn_relink)
        hl.addLayout(top_r)

        self.lbl_stats = QLabel("")
        self.lbl_stats.setStyleSheet("color:#38BDF8; font-size:12px; font-weight:600;")
        hl.addWidget(self.lbl_stats)

        self.lbl_seqs = QLabel("")
        self.lbl_seqs.setStyleSheet("color:#9CA3AF; font-size:11px;")
        hl.addWidget(self.lbl_seqs)
        root.addWidget(hdr)

        # Inventory Table
        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels([
            "Tên Clip",
            "Bin / Thư mục",
            "Trạng thái (Gốc / Proxy)",
            "File Gốc (Original)",
            "File Proxy liên kết",
        ])
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        root.addWidget(self.tbl, 1)

        # Load Mode Controls
        opt_row = QHBoxLayout()
        opt_row.addWidget(QLabel("Chế độ nạp Source & Proxy:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("✅ Đọc cả File Gốc + File Proxy trong Project (Đầy đủ, tự ghép cặp)", "all_with_proxies")
        self.combo_mode.addItem("⚡ Ưu tiên đọc File Proxy (Nhẹ & siêu mượt, tự fallback File Gốc nếu chưa có Proxy)", "prefer_proxy")
        self.combo_mode.addItem("🎞 Chỉ đọc File Gốc (Original)", "originals_only")
        self.combo_mode.addItem("📦 Chỉ đọc File Proxy trong Project", "proxies_only")
        self.combo_mode.currentIndexChanged.connect(self._update_load_preview)
        opt_row.addWidget(self.combo_mode, 1)

        self.chk_merge = QCheckBox("Gộp thêm vào dự án đang mở")
        self.chk_merge.setToolTip("Bỏ tích để mở mới làm dự án chính; tích để thêm các clip này vào workspace hiện tại")
        opt_row.addWidget(self.chk_merge)
        root.addLayout(opt_row)

        # Bottom Actions
        bot = QHBoxLayout()
        self.lbl_load_cnt = QLabel("")
        self.lbl_load_cnt.setStyleSheet("color:#34D399; font-weight:700; font-size:12px;")
        bot.addWidget(self.lbl_load_cnt, 1)

        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        self.btn_load = QPushButton("🚀 Nạp Source & Proxy vào v-Lap để lọc AI")
        self.btn_load.setObjectName("PrimaryBtn")
        self.btn_load.clicked.connect(self._accept_load)
        bot.addWidget(btn_cancel)
        bot.addWidget(self.btn_load)
        root.addLayout(bot)

    def _choose_relink_folder(self) -> None:
        start = str(self.relink_dir or self.project_path.parent)
        chosen = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa Source / Proxy để Relink", start)
        if chosen:
            self.relink_dir = Path(chosen)
            self._parse_project()

    def _parse_project(self) -> None:
        try:
            self.result_data = read_nle_project(self.project_path, relink_dir=self.relink_dir)
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi đọc Project NLE", f"Không thể đọc file project:\n{self.project_path}\n\nChi tiết: {exc}")
            self.result_data = None
            self.btn_load.setEnabled(False)
            return

        r = self.result_data
        self.lbl_title.setText(f"🎬 {r.nle_app}  —  Project: {r.project_name}")
        self.lbl_stats.setText(
            f"Tổng mục media: {r.total_entries}  ·  "
            f"✅ File Gốc online: {r.online_originals}  ·  "
            f"⚡ File Proxy online: {r.online_proxies}  ·  "
            f"🔄 Chỉ có Proxy (Gốc offline): {r.proxy_fallback_only}  ·  "
            f"⚠ Offline: {r.offline_count}"
        )
        seq_txt = ", ".join(r.sequences[:6]) + (f" (+{len(r.sequences)-6})" if len(r.sequences) > 6 else "")
        bin_txt = ", ".join(r.bins[:6]) + (f" (+{len(r.bins)-6})" if len(r.bins) > 6 else "")
        self.lbl_seqs.setText(
            f"Sequence/Timeline: {seq_txt or '—'}   |   Bins: {bin_txt or '—'}"
            + (f"   |   Relink: {self.relink_dir}" if self.relink_dir else "")
        )

        self.tbl.setRowCount(len(r.entries))
        for row, e in enumerate(r.entries):
            self.tbl.setItem(row, 0, QTableWidgetItem(e.clip_name))
            self.tbl.setItem(row, 1, QTableWidgetItem(e.bin_name or "—"))

            it_st = QTableWidgetItem(e.status_label)
            if e.exists_original and e.exists_proxy:
                it_st.setForeground(QColor("#34D399"))
            elif e.exists_proxy:
                it_st.setForeground(QColor("#38BDF8"))
            elif e.exists_original:
                it_st.setForeground(QColor("#A7F3D0"))
            else:
                it_st.setForeground(QColor("#F87171"))
            self.tbl.setItem(row, 2, it_st)

            orig_txt = str(e.original_path) if e.original_path else "—"
            if e.original_path and not e.exists_original:
                orig_txt = f"[OFFLINE] {orig_txt}"
            self.tbl.setItem(row, 3, QTableWidgetItem(orig_txt))

            prox_txt = str(e.proxy_path) if e.proxy_path else "—"
            if e.proxy_path and not e.exists_proxy:
                prox_txt = f"[OFFLINE] {prox_txt}"
            self.tbl.setItem(row, 4, QTableWidgetItem(prox_txt))

        self._update_load_preview()

    def _update_load_preview(self) -> None:
        if not self.result_data:
            return
        mode = str(self.combo_mode.currentData() or "all_with_proxies")
        chosen = select_project_files_to_load(self.result_data, mode=mode)
        self._selected_files = chosen
        prx_n = sum(1 for _, tags in chosen if tags.get("is_proxy") == "1")
        orig_n = len(chosen) - prx_n
        self.lbl_load_cnt.setText(f"Sẵn sàng nạp: {len(chosen)} file ({orig_n} File Gốc · {prx_n} File Proxy)")
        self.btn_load.setEnabled(len(chosen) > 0)

    def _accept_load(self) -> None:
        self._update_load_preview()
        if not self._selected_files:
            QMessageBox.warning(
                self,
                "Không có file online",
                "Chưa tìm thấy file video/proxy nào tồn tại trên ổ đĩa.\nHãy bấm '🔗 Chọn thư mục Relink Media / Proxy...' nếu dự án được chép từ máy/ổ đĩa khác!",
            )
            return
        self._merge_mode = self.chk_merge.isChecked()
        self.accept()

    def get_load_plan(self) -> Tuple[Optional[NLEProjectReadResult], List[Tuple[Path, Dict[str, str]]], bool]:
        return self.result_data, list(self._selected_files), self._merge_mode
