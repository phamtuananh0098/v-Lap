"""Real-Time Job Schedule, Multi-Camera Sync & Chronological Session Breakdown Dialog for v-Lap.

Built for large multi-camera jobs (hundreds to 1,000+ clips across multiple cameras & shooting times):
- Visual 6-Slot Time-of-Day Breakdown (Rạng sáng / Sáng / Trưa / Chiều / Tối / Đêm) with click-to-filter
- Auto-detected chronological Scene/Session Blocks showing participating cameras & Multi-Cam overlap count
- Per-Camera Clock Sync Offset tool (fix camera clock drift / UTC timezone error in 1 click)
- 1-click send any session/slot to Storyboard Timeline in exact chronological order, or auto-organize folders!
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from core.models import VideoAnalysisResult
from core.timeline_organizer import (
    JobScheduleReport,
    SceneSessionBlock,
    apply_camera_clock_offset,
    build_job_schedule_report,
    time_slot_badge,
)


def _fmt_runtime(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


class JobScheduleDialog(QDialog):
    """Interactive Real-Time Shooting Schedule & Multi-Camera Job Analyzer."""

    # (time_slot_or_empty, shoot_date_or_empty, camera_unit_or_empty, sort_chronological)
    apply_filter_requested = Signal(str, str, str, bool)
    add_to_timeline_requested = Signal(list)   # List[VideoAnalysisResult]
    organize_requested = Signal(str)           # mode: "date_time_camera" | "time_of_day" | "camera_unit"
    timestamps_adjusted = Signal(str)          # summary message when camera clock offset is applied

    def __init__(
        self,
        clips: Sequence[VideoAnalysisResult],
        root_folder: Optional[Path] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.clips: List[VideoAnalysisResult] = list(clips)
        self.root_folder = root_folder
        self._report: Optional[JobScheduleReport] = None
        self._slot_buttons: dict[str, QPushButton] = {}

        self.setWindowTitle("🕒 Phân tích Job Theo Thời Gian Thực (Rạng sáng → Đêm) & Đa Máy — v-Lap")
        self.resize(1160, 740)
        self._build_ui()
        self.refresh_report()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        # --- Top Summary Strip ---
        top_card = QFrame()
        top_card.setStyleSheet("background:#11141B; border:1px solid #262C3A; border-radius:8px;")
        tl = QHBoxLayout(top_card)
        tl.setContentsMargins(14, 10, 14, 10)
        tl.setSpacing(12)

        self.lbl_job_summary = QLabel("Đang phân tích lịch trình quay thực tế...")
        self.lbl_job_summary.setStyleSheet("color:#F8FAFC; font-size:13px; font-weight:700;")
        tl.addWidget(self.lbl_job_summary, 1)

        tl.addWidget(QLabel("Ngắt phiên nếu nghỉ quá:"))
        self.combo_gap = QComboBox()
        for mins in (15, 30, 45, 60, 90):
            self.combo_gap.addItem(f"{mins} phút", mins)
        self.combo_gap.setCurrentIndex(1)  # 30 minutes default
        self.combo_gap.currentIndexChanged.connect(self.refresh_report)
        tl.addWidget(self.combo_gap)
        root.addWidget(top_card)

        # --- 6 Interactive Time-of-Day Cards (Rạng sáng -> Đêm) ---
        lbl_slots = QLabel("⏳ PHÂN BỔ SOURCE THEO 6 KHUNG GIỜ TRONG NGÀY (Nhấn vào bất kỳ buổi nào để lọc ngay trên lưới)")
        lbl_slots.setObjectName("SectionTitle")
        root.addWidget(lbl_slots)

        self.slots_row = QHBoxLayout()
        self.slots_row.setSpacing(8)
        root.addLayout(self.slots_row)

        # --- Chronological Scene / Session Table ---
        lbl_sess = QLabel("🎬 CÁC PHIÊN QUAY THEO TIẾN TRÌNH THỜI GIAN THỰC (TỰ GOM ĐA MÁY)")
        lbl_sess.setObjectName("SectionTitle")
        root.addWidget(lbl_sess)

        self.tbl_sessions = QTableWidget(0, 7)
        self.tbl_sessions.setHorizontalHeaderLabels([
            "Phiên",
            "Ngày quay",
            "Buổi (Thời gian thực)",
            "Khung giờ",
            "Số Clip (✓ Chọn · ⚠ Lỗi)",
            "Thời lượng",
            "Các máy quay & Sync đa máy",
        ])
        self.tbl_sessions.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_sessions.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_sessions.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_sessions.verticalHeader().setVisible(False)
        self.tbl_sessions.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_sessions.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_sessions.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_sessions.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tbl_sessions.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.tbl_sessions.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.tbl_sessions.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.tbl_sessions.doubleClicked.connect(self._filter_selected_session)
        root.addWidget(self.tbl_sessions, 1)

        # Session action buttons
        s_act = QHBoxLayout()
        btn_filt_sess = QPushButton("🔍 Lọc & Sắp xếp theo Buổi/Ngày đang chọn")
        btn_filt_sess.setObjectName("PrimaryBtn")
        btn_filt_sess.clicked.connect(self._filter_selected_session)

        btn_tl_sess = QPushButton("✂ Đưa phiên này vào Timeline (Đúng thứ tự giờ)")
        btn_tl_sess.clicked.connect(lambda: self._send_selected_session_to_timeline(only_picked=False))

        btn_tl_pick = QPushButton("✓ Chỉ đưa clip Đã Chọn của phiên vào Timeline")
        btn_tl_pick.clicked.connect(lambda: self._send_selected_session_to_timeline(only_picked=True))

        btn_org_tree = QPushButton("🗂 Chia thư mục: Ngày / Buổi / Máy quay...")
        btn_org_tree.setStyleSheet("background:#0F766E; border:1px solid #14B8A6; color:#FFFFFF; font-weight:600;")
        btn_org_tree.clicked.connect(lambda: self._trigger_organize("date_time_camera"))

        btn_org_slot = QPushButton("🗂 Chia theo 6 Buổi (Rạng sáng→Đêm)...")
        btn_org_slot.clicked.connect(lambda: self._trigger_organize("time_of_day"))

        s_act.addWidget(btn_filt_sess)
        s_act.addWidget(btn_tl_sess)
        s_act.addWidget(btn_tl_pick)
        s_act.addStretch()
        s_act.addWidget(btn_org_slot)
        s_act.addWidget(btn_org_tree)
        root.addLayout(s_act)

        # --- Multi-Camera Clock Sync Tool ---
        sync_box = QFrame()
        sync_box.setStyleSheet("background:#11141B; border:1px solid #262C3A; border-radius:8px;")
        sy_lay = QHBoxLayout(sync_box)
        sy_lay.setContentsMargins(12, 8, 12, 8)
        sy_lay.setSpacing(8)

        lbl_sy = QLabel("⏱ Đồng bộ lệch giờ máy quay:")
        lbl_sy.setStyleSheet("color:#FCD34D; font-weight:700; font-size:12px;")
        sy_lay.addWidget(lbl_sy)

        self.combo_cam_sync = QComboBox()
        self.combo_cam_sync.setMinimumWidth(210)
        sy_lay.addWidget(self.combo_cam_sync)

        sy_lay.addWidget(QLabel("Dịch giờ:"))
        self.spin_offset_min = QSpinBox()
        self.spin_offset_min.setRange(-1440, 1440)
        self.spin_offset_min.setSingleStep(15)
        self.spin_offset_min.setSuffix(" phút")
        self.spin_offset_min.setToolTip("Nhập số phút cần bù (VD: +60 nếu máy chậm 1 tiếng, -420 nếu lệch múi giờ UTC+7)")
        sy_lay.addWidget(self.spin_offset_min)

        for lbl_q, mins_q in (("-1h", -60), ("+1h", 60), ("+7h", 420), ("-7h", -420)):
            bq = QPushButton(lbl_q)
            bq.setFixedWidth(44)
            bq.clicked.connect(lambda _=False, m=mins_q: self.spin_offset_min.setValue(m))
            sy_lay.addWidget(bq)

        btn_apply_off = QPushButton("✓ Áp dụng lệch giờ")
        btn_apply_off.setObjectName("PrimaryBtn")
        btn_apply_off.clicked.connect(self._apply_clock_offset)
        sy_lay.addWidget(btn_apply_off)

        sy_lay.addStretch()

        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)
        sy_lay.addWidget(btn_close)
        root.addWidget(sync_box)

    def _clear_slots_row(self) -> None:
        while self.slots_row.count():
            child = self.slots_row.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self._slot_buttons.clear()

    def refresh_report(self) -> None:
        gap_min = float(self.combo_gap.currentData() or 30)
        rep = build_job_schedule_report(self.clips, root_folder=self.root_folder, session_gap_minutes=gap_min)
        self._report = rep

        days_n = len(rep.shoot_dates)
        cams_n = len(rep.camera_units)
        mc_n = sum(1 for v in rep.multicam_overlaps.values() if v > 0)
        self.lbl_job_summary.setText(
            f"📊 Tổng: {rep.total_clips} clip ({_fmt_runtime(rep.total_duration_sec)})  ·  "
            f"{days_n} ngày quay  ·  {cams_n} máy/nguồn  ·  {len(rep.sessions)} phiên  ·  "
            f"🎥 {mc_n} clip quay trùng giờ đa máy"
        )

        # Populate 6 Time-of-Day cards
        self._clear_slots_row()
        for ts in rep.time_slots:
            btn = QPushButton()
            btn.setMinimumHeight(88)
            has_clips = ts.clip_count > 0
            cam_hint = f"{len(ts.cameras)} máy" if ts.cameras else "Trống"
            btn.setText(
                f"{ts.icon} {ts.slot_key}\n"
                f"{ts.clip_count} clip · {_fmt_runtime(ts.total_duration_sec)}\n"
                f"✓ {ts.picked_count} chọn · {cam_hint}"
            )
            btn.setEnabled(has_clips)
            if has_clips:
                btn.setStyleSheet(
                    f"QPushButton {{ background:{ts.bg_hex}; color:{ts.fg_hex}; border:1px solid {ts.fg_hex}; "
                    f"border-radius:8px; font-weight:700; font-size:11px; padding:6px; }}"
                    f"QPushButton:hover {{ border:2px solid #FFFFFF; }}"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { background:#11141B; color:#4B5563; border:1px solid #1F2430; "
                    "border-radius:8px; font-size:11px; padding:6px; }"
                )
            btn.clicked.connect(lambda _=False, k=ts.slot_key: self._filter_by_slot(k))
            self._slot_buttons[ts.slot_key] = btn
            self.slots_row.addWidget(btn, 1)

        # Populate chronological sessions table
        self.tbl_sessions.setRowCount(len(rep.sessions))
        for r, s in enumerate(rep.sessions):
            icon, _bg, fg = time_slot_badge(s.time_of_day)
            self.tbl_sessions.setItem(r, 0, QTableWidgetItem(f"Phiên {s.session_index}"))
            self.tbl_sessions.setItem(r, 1, QTableWidgetItem(s.shoot_date or "—"))

            it_slot = QTableWidgetItem(f"{icon} {s.time_of_day}")
            it_slot.setForeground(QColor(fg))
            self.tbl_sessions.setItem(r, 2, it_slot)

            self.tbl_sessions.setItem(r, 3, QTableWidgetItem(f"{s.start_time_str} → {s.end_time_str}"))
            self.tbl_sessions.setItem(
                r, 4, QTableWidgetItem(f"{len(s.clips)} clip  (✓ {s.picked_count} · ⚠ {s.bad_count})")
            )
            self.tbl_sessions.setItem(r, 5, QTableWidgetItem(_fmt_runtime(s.total_duration_sec)))

            cam_txt = ", ".join(s.cameras[:4]) + (f" (+{len(s.cameras)-4})" if len(s.cameras) > 4 else "")
            if s.multicam_count > 0:
                cam_txt += f"   |   🎥 Sync đa máy: {s.multicam_count} clip"
            self.tbl_sessions.setItem(r, 6, QTableWidgetItem(cam_txt))

        # Populate camera unit selector for clock sync
        prev_cam = self.combo_cam_sync.currentData()
        self.combo_cam_sync.clear()
        for cam, cnt in rep.camera_units.items():
            self.combo_cam_sync.addItem(f"{cam} ({cnt} clip)", cam)
        if prev_cam:
            ci = self.combo_cam_sync.findData(prev_cam)
            if ci >= 0:
                self.combo_cam_sync.setCurrentIndex(ci)

    def _selected_session(self) -> Optional[SceneSessionBlock]:
        if not self._report:
            return None
        row = self.tbl_sessions.currentRow()
        if 0 <= row < len(self._report.sessions):
            return self._report.sessions[row]
        return None

    def _filter_by_slot(self, slot_key: str) -> None:
        self.apply_filter_requested.emit(slot_key, "", "", True)
        self.accept()

    def _filter_selected_session(self) -> None:
        s = self._selected_session()
        if not s:
            QMessageBox.information(self, "Chưa chọn phiên", "Hãy chọn 1 phiên trong bảng hoặc nhấn vào 1 trong 6 khung giờ ở trên.")
            return
        self.apply_filter_requested.emit(s.time_of_day, s.shoot_date, "", True)
        self.accept()

    def _send_selected_session_to_timeline(self, only_picked: bool = False) -> None:
        s = self._selected_session()
        if not s:
            QMessageBox.information(self, "Chưa chọn phiên", "Hãy chọn 1 phiên quay trong bảng trước.")
            return
        from core.models import ClipDecision

        targets = [c for c in s.clips if c.decision == ClipDecision.PICKED] if only_picked else list(s.clips)
        if not targets:
            QMessageBox.information(self, "Chưa có clip Đã Chọn", "Phiên này chưa có clip nào được gắn nhãn Chọn (✓).")
            return
        self.add_to_timeline_requested.emit(targets)
        QMessageBox.information(
            self,
            "Đã đưa vào Timeline",
            f"Đã thêm {len(targets)} clip từ Phiên {s.session_index} ({s.time_of_day} {s.start_time_str}–{s.end_time_str}) vào Timeline đúng thứ tự thời gian thực!",
        )

    def _trigger_organize(self, mode: str) -> None:
        self.organize_requested.emit(mode)

    def _apply_clock_offset(self) -> None:
        cam = str(self.combo_cam_sync.currentData() or "")
        mins = int(self.spin_offset_min.value())
        if not cam or mins == 0:
            QMessageBox.information(self, "Chưa chọn độ lệch", "Hãy chọn máy quay và nhập số phút lệch khác 0 (VD: +60 hoặc -60).")
            return
        n = apply_camera_clock_offset(self.clips, cam, mins)
        self.spin_offset_min.setValue(0)
        self.refresh_report()
        msg = f"Đã đồng bộ lệch giờ {mins:+d} phút cho {n} clip của máy '{cam}' và phân loại lại khung giờ."
        self.timestamps_adjusted.emit(msg)
        QMessageBox.information(self, "Đã đồng bộ giờ máy quay", msg)
