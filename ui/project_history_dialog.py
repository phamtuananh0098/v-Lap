"""Project History & Action History Log Dialog for v-Lap.

Allows users to:
- Browse, search, pin, rename, and reopen ANY previous project right where they left off (zero reset!)
- Inspect the full timestamped Action History Log of all edits/ratings/trims/exports
- Undo recent curation operations or export the Action History Log to Excel CSV
- Send 1 or ALL saved projects directly to Cloud Storage (Google Drive / Dropbox / OneDrive)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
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

from core.models import VideoCullSettings
from core.project_manager import ActionLogEntry, ProjectManager, ProjectSummary


class ProjectHistoryDialog(QDialog):
    """Unified dialog with Tab 1: Saved Projects History & Tab 2: Detailed Action History Log."""

    open_project_requested = Signal(str)        # project_id
    cloud_backup_requested = Signal(list)       # List[project_id]
    undo_requested = Signal()

    def __init__(
        self,
        pm: ProjectManager,
        settings: VideoCullSettings,
        current_project_id: Optional[str] = None,
        current_action_history: Optional[Sequence[ActionLogEntry]] = None,
        initial_tab: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.pm = pm
        self.settings = settings
        self.current_project_id = current_project_id or ""
        self.action_history: List[ActionLogEntry] = list(current_action_history or [])
        self._projects: List[ProjectSummary] = []

        self.setWindowTitle("📚 Lịch sử Dự án & Bảng Lịch sử Thao tác — v-Lap")
        self.resize(1120, 680)
        self._build_ui()
        self.tabs.setCurrentIndex(initial_tab)
        self.refresh_projects()
        self.refresh_actions()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # ==================== TAB 1: SAVED PROJECTS HISTORY ====================
        tab_proj = QWidget()
        tp_lay = QVBoxLayout(tab_proj)
        tp_lay.setContentsMargins(8, 8, 8, 8)
        tp_lay.setSpacing(8)

        p_top = QHBoxLayout()
        self.ed_proj_search = QLineEdit()
        self.ed_proj_search.setPlaceholderText("🔍 Tìm tên dự án, thư mục nguồn hoặc camera profile...")
        self.ed_proj_search.textChanged.connect(self.refresh_projects)

        self.chk_auto_reopen = QCheckBox("Tự động mở lại dự án đang làm khi khởi động app (không reset khi thoát/tắt máy)")
        self.chk_auto_reopen.setChecked(self.settings.auto_reopen_last_project)
        self.chk_auto_reopen.stateChanged.connect(self._on_auto_reopen_toggled)

        p_top.addWidget(self.ed_proj_search, 1)
        p_top.addWidget(self.chk_auto_reopen)
        tp_lay.addLayout(p_top)

        self.tbl_proj = QTableWidget(0, 7)
        self.tbl_proj.setHorizontalHeaderLabels([
            "Dự án",
            "Số Clip (✓ Chọn · ★ Sao · ✂ Dựng)",
            "Dung lượng",
            "Camera Profiles",
            "Lần cuối làm việc",
            "Đám mây (Cloud)",
            "Thư mục nguồn",
        ])
        self.tbl_proj.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_proj.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_proj.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_proj.verticalHeader().setVisible(False)
        self.tbl_proj.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_proj.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_proj.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_proj.horizontalHeader().setSectionResizeMode(3, QHeaderView.Interactive)
        self.tbl_proj.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.tbl_proj.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.tbl_proj.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.tbl_proj.doubleClicked.connect(self._open_selected_project)
        tp_lay.addWidget(self.tbl_proj, 1)

        p_btns = QHBoxLayout()
        p_btns.setSpacing(6)

        self.btn_open_proj = QPushButton("▶ Mở lại & Tiếp tục làm việc")
        self.btn_open_proj.setObjectName("SuccessBtn")
        self.btn_open_proj.clicked.connect(self._open_selected_project)

        btn_pin = QPushButton("📌 Ghim / Bỏ ghim")
        btn_pin.clicked.connect(self._toggle_pin_selected)

        btn_rename = QPushButton("✏ Đổi tên")
        btn_rename.clicked.connect(self._rename_selected)

        btn_folder = QPushButton("📂 Mở thư mục")
        btn_folder.clicked.connect(self._open_folder_selected)

        btn_del = QPushButton("🗑 Xóa khỏi lịch sử")
        btn_del.setToolTip("Chỉ gỡ khỏi danh sách lịch sử v-Lap — KHÔNG xóa file video gốc của bạn")
        btn_del.clicked.connect(self._remove_selected)

        btn_cloud_one = QPushButton("☁ Đẩy dự án này lên Cloud...")
        btn_cloud_one.setObjectName("PrimaryBtn")
        btn_cloud_one.clicked.connect(self._cloud_selected)

        btn_cloud_all = QPushButton("☁ Đẩy TẤT CẢ dự án lên Cloud...")
        btn_cloud_all.setStyleSheet("background:#0284C7; border:1px solid #38BDF8; color:#FFFFFF; font-weight:700;")
        btn_cloud_all.clicked.connect(self._cloud_all)

        for b in (self.btn_open_proj, btn_pin, btn_rename, btn_folder, btn_del):
            p_btns.addWidget(b)
        p_btns.addStretch()
        p_btns.addWidget(btn_cloud_one)
        p_btns.addWidget(btn_cloud_all)
        tp_lay.addLayout(p_btns)

        self.tabs.addTab(tab_proj, "📂 Lịch sử Dự án đã làm việc")

        # ==================== TAB 2: ACTION HISTORY LOG ====================
        tab_act = QWidget()
        ta_lay = QVBoxLayout(tab_act)
        ta_lay.setContentsMargins(8, 8, 8, 8)
        ta_lay.setSpacing(8)

        a_top = QHBoxLayout()
        self.ed_act_search = QLineEdit()
        self.ed_act_search.setPlaceholderText("🔍 Tìm thao tác, tên clip, nội dung ghi chú...")
        self.ed_act_search.textChanged.connect(self.refresh_actions)

        self.combo_act_cat = QComboBox()
        self.combo_act_cat.addItem("Tất cả danh mục", "all")
        for cat in ("Mở dự án", "Kéo thả", "Chọn/Loại", "Chấm sao", "Cắt Trim", "Ghi chú", "Timeline", "Âm thanh", "Xuất file", "Cloud"):
            self.combo_act_cat.addItem(cat, cat)
        self.combo_act_cat.currentIndexChanged.connect(self.refresh_actions)

        self.lbl_act_count = QLabel("0 thao tác")
        self.lbl_act_count.setStyleSheet("color:#38BDF8; font-weight:700;")

        a_top.addWidget(self.ed_act_search, 1)
        a_top.addWidget(self.combo_act_cat)
        a_top.addWidget(self.lbl_act_count)
        ta_lay.addLayout(a_top)

        self.tbl_act = QTableWidget(0, 5)
        self.tbl_act.setHorizontalHeaderLabels(["Thời gian", "Danh mục", "Thao tác", "Clip / Đối tượng", "Chi tiết"])
        self.tbl_act.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_act.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_act.verticalHeader().setVisible(False)
        self.tbl_act.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_act.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_act.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_act.horizontalHeader().setSectionResizeMode(3, QHeaderView.Interactive)
        self.tbl_act.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        ta_lay.addWidget(self.tbl_act, 1)

        a_btns = QHBoxLayout()
        btn_undo = QPushButton("↩ Hoàn tác thao tác gần nhất (Undo)")
        btn_undo.setObjectName("PrimaryBtn")
        btn_undo.clicked.connect(self._on_undo)

        btn_export_csv = QPushButton("📊 Xuất Bảng Lịch sử Thao tác (.csv)")
        btn_export_csv.clicked.connect(self._export_actions_csv)

        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)

        a_btns.addWidget(btn_undo)
        a_btns.addWidget(btn_export_csv)
        a_btns.addStretch()
        a_btns.addWidget(btn_close)
        ta_lay.addLayout(a_btns)

        self.tabs.addTab(tab_act, "🕒 Bảng Lịch sử Thao tác")

    # ==================== PROJECTS LOGIC ====================
    def _on_auto_reopen_toggled(self) -> None:
        self.settings.auto_reopen_last_project = self.chk_auto_reopen.isChecked()
        self.settings.save()

    def refresh_projects(self) -> None:
        q = self.ed_proj_search.text().strip().lower()
        all_p = self.pm.list_projects()
        self._projects = [
            p for p in all_p
            if not q
            or q in p.name.lower()
            or q in p.folder_path.lower()
            or q in p.profiles_summary.lower()
        ]
        self.tbl_proj.setRowCount(len(self._projects))
        for r, p in enumerate(self._projects):
            prefix = ("📌 " if p.pinned else "") + ("● " if p.project_id == self.current_project_id else "")
            it_name = QTableWidgetItem(f"{prefix}{p.name}")
            if p.project_id == self.current_project_id:
                it_name.setForeground(QColor("#34D399"))
            it_name.setData(Qt.UserRole, p.project_id)

            stats = f"{p.total_clips} clip  (✓{p.picked_count} · ★{p.starred_count} · ✂{p.sequence_count})"
            sz = f"{p.total_size_mb / 1024.0:.2f} GB" if p.total_size_mb >= 1024.0 else f"{p.total_size_mb:.0f} MB"
            cloud_txt = f"☁ {p.cloud_provider} ({p.cloud_synced_at[:16]})" if p.cloud_synced_at else "Chưa đồng bộ"
            it_cloud = QTableWidgetItem(cloud_txt)
            it_cloud.setForeground(QColor("#38BDF8") if p.cloud_synced_at else QColor("#6B7280"))

            self.tbl_proj.setItem(r, 0, it_name)
            self.tbl_proj.setItem(r, 1, QTableWidgetItem(stats))
            self.tbl_proj.setItem(r, 2, QTableWidgetItem(sz))
            self.tbl_proj.setItem(r, 3, QTableWidgetItem(p.profiles_summary or "—"))
            self.tbl_proj.setItem(r, 4, QTableWidgetItem(p.last_opened_at or p.last_modified_at))
            self.tbl_proj.setItem(r, 5, it_cloud)
            self.tbl_proj.setItem(r, 6, QTableWidgetItem(p.folder_path))

        self.tabs.setTabText(0, f"📂 Lịch sử Dự án đã làm việc ({len(all_p)})")

    def _selected_project(self) -> Optional[ProjectSummary]:
        row = self.tbl_proj.currentRow()
        if 0 <= row < len(self._projects):
            return self._projects[row]
        return None

    def _open_selected_project(self) -> None:
        p = self._selected_project()
        if not p:
            return
        self.open_project_requested.emit(p.project_id)
        self.accept()

    def _toggle_pin_selected(self) -> None:
        p = self._selected_project()
        if p:
            self.pm.toggle_pin(p.project_id)
            self.refresh_projects()

    def _rename_selected(self) -> None:
        p = self._selected_project()
        if not p:
            return
        new_name, ok = QInputDialog.getText(self, "Đổi tên dự án", "Nhập tên mới cho dự án:", text=p.name)
        if ok and new_name.strip():
            self.pm.rename_project(p.project_id, new_name.strip())
            self.refresh_projects()

    def _open_folder_selected(self) -> None:
        p = self._selected_project()
        if p and Path(p.folder_path).exists() and os.name == "nt":
            subprocess.Popen(["explorer", p.folder_path])

    def _remove_selected(self) -> None:
        p = self._selected_project()
        if not p:
            return
        ans = QMessageBox.question(
            self,
            "Gỡ khỏi lịch sử dự án",
            f"Gỡ dự án '{p.name}' khỏi danh sách lịch sử v-Lap?\n(Các file video gốc trên ổ đĩa KHÔNG bị xóa.)",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans == QMessageBox.Yes:
            self.pm.remove_project_from_history(p.project_id)
            self.refresh_projects()

    def _cloud_selected(self) -> None:
        p = self._selected_project()
        if not p:
            QMessageBox.information(self, "Chưa chọn dự án", "Hãy chọn 1 dự án trong bảng trước.")
            return
        self.cloud_backup_requested.emit([p.project_id])
        self.refresh_projects()

    def _cloud_all(self) -> None:
        all_ids = [p.project_id for p in self.pm.list_projects()]
        if not all_ids:
            QMessageBox.information(self, "Chưa có dự án", "Chưa có dự án nào được lưu trong lịch sử.")
            return
        self.cloud_backup_requested.emit(all_ids)
        self.refresh_projects()

    # ==================== ACTION HISTORY LOGIC ====================
    def refresh_actions(self) -> None:
        q = self.ed_act_search.text().strip().lower()
        cat = str(self.combo_act_cat.currentData() or "all")

        # Show newest actions at top!
        filtered: List[ActionLogEntry] = []
        for entry in reversed(self.action_history):
            if cat != "all" and entry.category != cat:
                continue
            if q and q not in entry.action.lower() and q not in entry.target.lower() and q not in entry.details.lower():
                continue
            filtered.append(entry)

        self.tbl_act.setRowCount(len(filtered))
        cat_colors = {
            "Chọn/Loại": "#10B981",
            "Chấm sao": "#FBBF24",
            "Cắt Trim": "#60A5FA",
            "Ghi chú": "#C084FC",
            "Timeline": "#38BDF8",
            "Âm thanh": "#F59E0B",
            "Cloud": "#2DD4BF",
            "Xuất file": "#A78BFA",
        }
        for r, e in enumerate(filtered):
            self.tbl_act.setItem(r, 0, QTableWidgetItem(e.timestamp))
            it_cat = QTableWidgetItem(e.category)
            if e.category in cat_colors:
                it_cat.setForeground(QColor(cat_colors[e.category]))
            self.tbl_act.setItem(r, 1, it_cat)
            self.tbl_act.setItem(r, 2, QTableWidgetItem(e.action))
            self.tbl_act.setItem(r, 3, QTableWidgetItem(e.target))
            self.tbl_act.setItem(r, 4, QTableWidgetItem(e.details))

        self.lbl_act_count.setText(f"{len(filtered)} / {len(self.action_history)} thao tác")
        self.tabs.setTabText(1, f"🕒 Bảng Lịch sử Thao tác ({len(self.action_history)})")

    def _on_undo(self) -> None:
        self.undo_requested.emit()
        self.refresh_actions()

    def _export_actions_csv(self) -> None:
        if not self.action_history:
            QMessageBox.information(self, "Trống", "Chưa có thao tác nào được ghi nhận.")
            return
        fp, _ = QFileDialog.getSaveFileName(
            self, "Xuất bảng Lịch sử Thao tác (.csv)", str(Path.home() / "vLap_Action_History.csv"), "CSV (*.csv)"
        )
        if fp:
            self.pm.export_action_history_csv(self.action_history, Path(fp))
            QMessageBox.information(self, "Đã xuất CSV", f"Đã lưu bảng lịch sử thao tác tại:\n{fp}")
