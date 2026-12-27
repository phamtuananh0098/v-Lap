"""Drag-and-Drop Storyboard / Rough-Cut Sequence Editor Panel.

Allows users to:
- Arrange selected clips in custom order via drag-and-drop or Up/Down controls
- Inspect & adjust each clip's [In .. Out] trim points in the live Inspector right beside it
- Render the arranged & trimmed sequence directly into 1 seamless MP4 (NVENC GPU / CPU)
- Export Premiere Pro / DaVinci Resolve XML, EDL, or Feedback Sheet in exact custom order!
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from core.models import VideoAnalysisResult


def _fmt_dur(sec: float) -> str:
    s = max(0.0, float(sec))
    m = int(s // 60)
    rem = s - m * 60
    return f"{m:02d}:{rem:04.1f}"


class _SequenceListWidget(QListWidget):
    """QListWidget supporting internal reorder while letting external OS file drops bubble up to MainWindow."""

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.ignore()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.ignore()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.ignore()
            return
        super().dropEvent(event)


class StoryboardSequencePanel(QFrame):
    clip_selected = Signal(object)             # VideoAnalysisResult
    clip_activated = Signal(object)            # VideoAnalysisResult -> fullscreen player
    sequence_changed = Signal(list)            # List[VideoAnalysisResult] in current order
    load_picked_requested = Signal()
    load_high_stars_requested = Signal()
    render_sequence_requested = Signal(list, int, int, float)  # (clips, width, height, fps)
    export_xml_requested = Signal(list)
    export_edl_requested = Signal(list)
    export_feedback_requested = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet("QFrame { background:#0F1115; border:1px solid #242934; border-radius:8px; }")
        self._clips: List[VideoAnalysisResult] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        # Header + Quick Load Buttons
        top = QHBoxLayout()
        lbl = QLabel("🎬 BÀN SẮP XẾP & CẮT GHÉP TRỰC TIẾP (Kéo thả để đổi thứ tự)")
        lbl.setStyleSheet("font-size:13px; font-weight:700; color:#F9FAFB; border:none;")
        self.lbl_summary = QLabel("0 clip · Tổng: 00:00.0")
        self.lbl_summary.setStyleSheet("color:#34D399; font-weight:700; font-size:12px; border:none;")
        top.addWidget(lbl)
        top.addStretch()
        top.addWidget(self.lbl_summary)
        lay.addLayout(top)

        bar1 = QHBoxLayout()
        bar1.setSpacing(6)
        btn_load_picked = QPushButton("+ Nạp clip Đã Chọn (✓)")
        btn_load_picked.setObjectName("SuccessBtn")
        btn_load_picked.clicked.connect(self.load_picked_requested.emit)

        btn_load_stars = QPushButton("+ Nạp clip 4★–5★")
        btn_load_stars.clicked.connect(self.load_high_stars_requested.emit)

        btn_up = QPushButton("↑ Lên")
        btn_up.clicked.connect(lambda: self._move_selected(-1))
        btn_down = QPushButton("↓ Xuống")
        btn_down.clicked.connect(lambda: self._move_selected(1))
        btn_remove = QPushButton("✕ Gỡ clip")
        btn_remove.clicked.connect(self._remove_selected)
        btn_clear = QPushButton("Dọn trống")
        btn_clear.clicked.connect(self.clear_sequence)

        bar1.addWidget(btn_load_picked)
        bar1.addWidget(btn_load_stars)
        bar1.addStretch()
        bar1.addWidget(btn_up)
        bar1.addWidget(btn_down)
        bar1.addWidget(btn_remove)
        bar1.addWidget(btn_clear)
        lay.addLayout(bar1)

        # Drag-and-Drop Ordered Clip List
        self.list_widget = _SequenceListWidget()
        self.list_widget.setDragDropMode(QAbstractItemView.InternalMove)
        self.list_widget.setDefaultDropAction(Qt.MoveAction)
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_widget.setIconSize(QSize(112, 63))
        self.list_widget.setSpacing(4)
        self.list_widget.setStyleSheet(
            "QListWidget { background:#12151C; border:1px solid #262C3A; border-radius:6px; padding:4px; }"
            "QListWidget::item { background:#1A1F2B; border:1px solid #2B3242; border-radius:6px; padding:6px; color:#E5E7EB; }"
            "QListWidget::item:selected { background:#1E3A8A; border-color:#38BDF8; color:#FFFFFF; }"
        )
        self.list_widget.model().rowsMoved.connect(self._on_rows_reordered)
        self.list_widget.currentRowChanged.connect(self._on_row_selected)
        self.list_widget.itemDoubleClicked.connect(self._on_double_click)
        lay.addWidget(self.list_widget, 1)

        # Bottom Render & Export Bar
        bar2 = QHBoxLayout()
        bar2.setSpacing(6)

        lbl_out = QLabel("Định dạng xuất:")
        lbl_out.setStyleSheet("color:#9CA3AF; border:none;")
        self.combo_res = QComboBox()
        self.combo_res.addItem("1920×1080 (Full HD Ngang)", (1920, 1080))
        self.combo_res.addItem("3840×2160 (4K UHD Ngang)", (3840, 2160))
        self.combo_res.addItem("1080×1920 (Full HD Dọc Reels)", (1080, 1920))

        self.combo_fps = QComboBox()
        self.combo_fps.addItem("24 fps", 24.0)
        self.combo_fps.addItem("25 fps", 25.0)
        self.combo_fps.addItem("30 fps", 30.0)
        self.combo_fps.addItem("60 fps", 60.0)
        self.combo_fps.setCurrentIndex(2)

        self.btn_render = QPushButton("🎞 Render ghép thành 1 Video (.mp4)")
        self.btn_render.setObjectName("PrimaryBtn")
        self.btn_render.clicked.connect(self._emit_render)

        self.btn_xml = QPushButton("🎬 Xuất XML (đúng thứ tự & cắt)")
        self.btn_xml.setObjectName("SuccessBtn")
        self.btn_xml.clicked.connect(lambda: self.export_xml_requested.emit(self.clips()))

        self.btn_edl = QPushButton("Xuất EDL")
        self.btn_edl.clicked.connect(lambda: self.export_edl_requested.emit(self.clips()))

        self.btn_fb = QPushButton("📝 Xuất Feedback")
        self.btn_fb.clicked.connect(lambda: self.export_feedback_requested.emit(self.clips()))

        bar2.addWidget(lbl_out)
        bar2.addWidget(self.combo_res)
        bar2.addWidget(self.combo_fps)
        bar2.addStretch()
        bar2.addWidget(self.btn_fb)
        bar2.addWidget(self.btn_edl)
        bar2.addWidget(self.btn_xml)
        bar2.addWidget(self.btn_render)
        lay.addLayout(bar2)

    def clips(self) -> List[VideoAnalysisResult]:
        return list(self._clips)

    def count(self) -> int:
        return len(self._clips)

    def add_clips(self, new_clips: Sequence[VideoAnalysisResult], deduplicate: bool = True) -> int:
        existing = {c.file_path for c in self._clips} if deduplicate else set()
        added = 0
        for c in new_clips:
            if deduplicate and c.file_path in existing:
                continue
            self._clips.append(c)
            existing.add(c.file_path)
            added += 1
        self._sync_custom_orders()
        self.refresh_list()
        self.sequence_changed.emit(self.clips())
        return added

    def clear_sequence(self) -> None:
        self._clips.clear()
        self.refresh_list()
        self.sequence_changed.emit([])

    def remove_missing(self, valid_paths: set) -> None:
        self._clips = [c for c in self._clips if c.file_path in valid_paths]
        self._sync_custom_orders()
        self.refresh_list()

    def _sync_custom_orders(self) -> None:
        for idx, c in enumerate(self._clips, start=1):
            c.custom_order = idx

    def _format_item_text(self, idx: int, c: VideoAnalysisResult) -> str:
        stars = ("★" * c.rating) if c.rating > 0 else "—"
        trim_s = (
            f"✂ {_fmt_dur(c.trim_in_sec)} → {_fmt_dur(c.effective_out_sec)} ({c.trimmed_duration_sec:.1f}s)"
            if c.has_trim
            else f"Nguyên clip ({c.metadata.duration_sec:.1f}s)"
        )
        note_bits = []
        if c.user_note.strip():
            note_bits.append(c.user_note.strip()[:55])
        if c.feedbacks:
            note_bits.append(f"{len(c.feedbacks)} feedback")
        note_line = " · ".join(note_bits) if note_bits else "Chưa có ghi chú"
        return (
            f"#{idx:02d}  {c.filename}   [{c.metadata.camera_profile.short_badge}]   {stars}\n"
            f"      {c.metadata.resolution_tier} {c.metadata.fps:.0f}fps · {trim_s}\n"
            f"      📝 {note_line}"
        )

    def refresh_list(self) -> None:
        cur_row = self.list_widget.currentRow()
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        total_dur = 0.0
        for idx, c in enumerate(self._clips, start=1):
            total_dur += c.trimmed_duration_sec
            li = QListWidgetItem(self._format_item_text(idx, c))
            li.setData(Qt.UserRole, c)
            if c.thumbnail_paths and Path(c.thumbnail_paths[0]).exists():
                pm = QPixmap(c.thumbnail_paths[0])
                if not pm.isNull():
                    li.setIcon(QIcon(pm.scaled(112, 63, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)))
            self.list_widget.addItem(li)
        if 0 <= cur_row < self.list_widget.count():
            self.list_widget.setCurrentRow(cur_row)
        self.list_widget.blockSignals(False)
        self.lbl_summary.setText(f"{len(self._clips)} clip · Tổng thời lượng cắt ghép: {_fmt_dur(total_dur)}")

    def _on_rows_reordered(self, *_args) -> None:
        reordered: List[VideoAnalysisResult] = []
        for i in range(self.list_widget.count()):
            it = self.list_widget.item(i).data(Qt.UserRole)
            if it is not None:
                reordered.append(it)
        self._clips = reordered
        self._sync_custom_orders()
        self.refresh_list()
        self.sequence_changed.emit(self.clips())

    def _move_selected(self, delta: int) -> None:
        row = self.list_widget.currentRow()
        if row < 0 or row >= len(self._clips):
            return
        new_row = row + delta
        if not (0 <= new_row < len(self._clips)):
            return
        self._clips[row], self._clips[new_row] = self._clips[new_row], self._clips[row]
        self._sync_custom_orders()
        self.refresh_list()
        self.list_widget.setCurrentRow(new_row)
        self.sequence_changed.emit(self.clips())

    def _remove_selected(self) -> None:
        row = self.list_widget.currentRow()
        if 0 <= row < len(self._clips):
            self._clips.pop(row)
            self._sync_custom_orders()
            self.refresh_list()
            self.sequence_changed.emit(self.clips())

    def _on_row_selected(self, row: int) -> None:
        if 0 <= row < len(self._clips):
            self.clip_selected.emit(self._clips[row])

    def _on_double_click(self, list_item: QListWidgetItem) -> None:
        c = list_item.data(Qt.UserRole)
        if c is not None:
            self.clip_activated.emit(c)

    def _emit_render(self) -> None:
        res_w, res_h = self.combo_res.currentData() or (1920, 1080)
        fps = float(self.combo_fps.currentData() or 30.0)
        self.render_sequence_requested.emit(self.clips(), int(res_w), int(res_h), fps)
