"""Right-side Video Inspector with:
- Inline Qt6 Media Player (with Trim In/Out playback preview)
- Interactive 1–5 Star Rating
- Direct In/Out Clip Trimming & Single-Clip Cut Export + Add to Storyboard Sequence
- Source Notes & Timestamped Feedback Log (click any feedback to seek player!)
- Camera Profile Card, Technical/AI/Audio Metrics Bars, and Ollama VLM Check
"""

from __future__ import annotations

import datetime as dt
import os
import subprocess
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import ClipDecision, FeedbackItem, VideoAnalysisResult
from core.timeline_organizer import ensure_clip_time_and_camera, time_slot_badge
from ui.theme import profile_badge_colors


def _fmt_time(ms: int) -> str:
    sec = max(0, ms // 1000)
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


def _fmt_sec(sec: float) -> str:
    s = max(0.0, float(sec))
    m = int(s // 60)
    rem = s - m * 60
    return f"{m:02d}:{rem:04.1f}"


class MetricRow(QWidget):
    def __init__(self, label: str, parent=None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(6)
        self.lbl = QLabel(label)
        self.lbl.setFixedWidth(102)
        self.lbl.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.val = QLabel("—")
        self.val.setFixedWidth(48)
        self.val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.val.setStyleSheet("color: #E5E7EB; font-size: 11px; font-weight: 600;")
        lay.addWidget(self.lbl)
        lay.addWidget(self.bar, 1)
        lay.addWidget(self.val)

    def set_metric(self, pct: float, text: str, color: str = "#3B82F6") -> None:
        self.bar.setValue(int(max(0, min(100, round(pct)))))
        self.bar.setStyleSheet(
            f"QProgressBar {{ background:#1F2430; border:none; border-radius:4px; }}"
            f"QProgressBar::chunk {{ background:{color}; border-radius:4px; }}"
        )
        self.val.setText(text)


class _PosterPreviewWidget(QLabel):
    """Instant crash-proof poster thumbnail shown before user clicks Play (zero 4K decoder load on grid click!)."""

    play_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet("background-color: #08090C; border-radius: 6px; color: #9CA3AF; font-size: 11px;")
        self._pm: Optional[QPixmap] = None
        self._hint_text: str = "▶ Nhấn để phát Video"

    def set_poster(self, thumb_path: Optional[str], hint: str = "▶ Nhấn để phát Video") -> None:
        self._hint_text = hint
        if thumb_path and Path(thumb_path).exists():
            pm = QPixmap(thumb_path)
            self._pm = pm if not pm.isNull() else None
        else:
            self._pm = None
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.play_clicked.emit()
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        r = self.rect()
        p.fillRect(r, QColor("#08090C"))
        if self._pm is not None:
            sc = self._pm.scaled(r.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = (r.width() - sc.width()) // 2
            y = (r.height() - sc.height()) // 2
            p.drawPixmap(x, y, sc)
        # Translucent Play pill overlay
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        txt = self._hint_text
        tw = p.fontMetrics().horizontalAdvance(txt) + 22
        pill = r.adjusted(0, 0, 0, 0)
        px = (r.width() - tw) // 2
        py = r.height() - 34
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(15, 23, 42, 200))
        p.drawRoundedRect(px, py, tw, 24, 12, 12)
        p.setPen(QColor("#F9FAFB"))
        p.drawText(px, py, tw, 24, Qt.AlignCenter, txt)


class VideoInspectorPanel(QFrame):
    decision_requested = Signal(object, object)     # (VideoAnalysisResult, ClipDecision)
    rating_requested = Signal(object, int)          # (VideoAnalysisResult, 0..5)
    clip_edited = Signal(object)                    # VideoAnalysisResult (trim/note/feedback changed)
    trim_export_requested = Signal(object)          # VideoAnalysisResult -> direct FFmpeg cut dialog
    add_to_sequence_requested = Signal(object)      # VideoAnalysisResult -> add to storyboard sequence
    open_fullscreen_requested = Signal(object)      # VideoAnalysisResult
    color_match_requested = Signal(object)          # VideoAnalysisResult -> open Color Match / Fake Mau Studio
    convert_stereo_requested = Signal(object)       # VideoAnalysisResult -> open Mono -> Stereo Converter
    vlm_verify_requested = Signal(object)           # VideoAnalysisResult

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("InspectorFrame")
        self.setMinimumWidth(360)
        self.setMaximumWidth(440)
        self._current_item: Optional[VideoAnalysisResult] = None
        self._loaded_media_path: Optional[Path] = None
        self._seeking = False
        self._loading = False
        self._play_trim_only = False

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(7)

        # --- Stacked Instant Poster (Page 0) + On-Demand Qt6 Media Player (Page 1) ---
        self.preview_stack = QStackedWidget()
        self.preview_stack.setMinimumHeight(185)
        self.preview_stack.setMaximumHeight(210)

        self.poster_preview = _PosterPreviewWidget()
        self.poster_preview.play_clicked.connect(self.toggle_play)

        self.video_widget = QVideoWidget()
        self.video_widget.setStyleSheet("background-color: #08090C; border-radius: 6px;")

        self.preview_stack.addWidget(self.poster_preview)
        self.preview_stack.addWidget(self.video_widget)
        self.preview_stack.setCurrentIndex(0)
        root.addWidget(self.preview_stack)

        self.player = QMediaPlayer(self)
        self.audio_out = QAudioOutput(self)
        self.audio_out.setVolume(0.85)
        self.player.setAudioOutput(self.audio_out)
        self.player.setVideoOutput(self.video_widget)
        self.player.positionChanged.connect(self._on_pos_changed)
        self.player.durationChanged.connect(self._on_dur_changed)
        self.player.playbackStateChanged.connect(self._on_state_changed)
        self.player.errorOccurred.connect(self._on_player_error)

        # Player controls
        ctrl = QHBoxLayout()
        ctrl.setSpacing(4)
        self.btn_play = QPushButton("▶")
        self.btn_play.setFixedWidth(36)
        self.btn_play.clicked.connect(self.toggle_play)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(lambda: setattr(self, "_seeking", True))
        self.slider.sliderReleased.connect(self._on_seek_release)

        self.lbl_time = QLabel("00:00")
        self.lbl_time.setStyleSheet("color: #9CA3AF; font-size: 11px;")

        self.btn_mute = QPushButton("🔊")
        self.btn_mute.setFixedWidth(30)
        self.btn_mute.clicked.connect(self._toggle_mute)

        self.btn_full = QPushButton("⛶")
        self.btn_full.setToolTip("Mở trình phát lớn (Enter)")
        self.btn_full.setFixedWidth(30)
        self.btn_full.clicked.connect(lambda: self._current_item and self.open_fullscreen_requested.emit(self._current_item))

        ctrl.addWidget(self.btn_play)
        ctrl.addWidget(self.slider, 1)
        ctrl.addWidget(self.lbl_time)
        ctrl.addWidget(self.btn_mute)
        ctrl.addWidget(self.btn_full)
        root.addLayout(ctrl)

        # Quick Decision & Star Rating Row
        dec_row = QHBoxLayout()
        dec_row.setSpacing(5)
        self.btn_pick = QPushButton("✓ Chọn")
        self.btn_pick.setObjectName("SuccessBtn")
        self.btn_pick.clicked.connect(self._on_pick)

        self.btn_reject = QPushButton("✕ Loại")
        self.btn_reject.setObjectName("DangerBtn")
        self.btn_reject.clicked.connect(self._on_reject)

        self.btn_add_seq = QPushButton("+ Timeline")
        self.btn_add_seq.setObjectName("PrimaryBtn")
        self.btn_add_seq.setToolTip("Đưa clip vào bàn sắp xếp & cắt ghép (Phím T)")
        self.btn_add_seq.clicked.connect(lambda: self._current_item and self.add_to_sequence_requested.emit(self._current_item))

        self.btn_reveal = QPushButton("📂")
        self.btn_reveal.setToolTip("Mở vị trí file trong Explorer")
        self.btn_reveal.setFixedWidth(32)
        self.btn_reveal.clicked.connect(self._open_in_explorer)

        dec_row.addWidget(self.btn_pick, 1)
        dec_row.addWidget(self.btn_reject, 1)
        dec_row.addWidget(self.btn_add_seq, 1)
        dec_row.addWidget(self.btn_reveal)
        root.addLayout(dec_row)

        # Star Rating Bar (1-5 stars + Clear)
        star_row = QHBoxLayout()
        star_row.setSpacing(4)
        lbl_st = QLabel("Đánh dấu sao:")
        lbl_st.setStyleSheet("color:#9CA3AF; font-size:11px; font-weight:600;")
        star_row.addWidget(lbl_st)
        self.star_btns: list[QPushButton] = []
        for s_idx in range(1, 6):
            b = QPushButton("☆")
            b.setFixedSize(28, 26)
            b.setToolTip(f"Đánh giá {s_idx} sao (Phím {s_idx})")
            b.clicked.connect(lambda _=False, v=s_idx: self._on_star_clicked(v))
            self.star_btns.append(b)
            star_row.addWidget(b)
        self.btn_star_clear = QPushButton("Xóa")
        self.btn_star_clear.setFixedHeight(26)
        self.btn_star_clear.setStyleSheet("font-size:11px; padding:2px 7px;")
        self.btn_star_clear.clicked.connect(lambda: self._on_star_clicked(0))
        star_row.addWidget(self.btn_star_clear)
        star_row.addStretch()
        root.addLayout(star_row)

        # --- Scrollable Detailed Sections ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        self.body_lay = QVBoxLayout(body)
        self.body_lay.setContentsMargins(2, 4, 4, 10)
        self.body_lay.setSpacing(8)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        # Filename
        self.lbl_filename = QLabel("Chưa chọn video")
        self.lbl_filename.setWordWrap(True)
        self.lbl_filename.setStyleSheet("font-size: 13px; font-weight: 700; color: #F9FAFB;")
        self.body_lay.addWidget(self.lbl_filename)

        # ==================== DIRECT TRIM / CUT BOX ====================
        trim_box = QFrame()
        trim_box.setStyleSheet("background:#11141B; border:1px solid #262C3A; border-radius:7px;")
        tb_lay = QVBoxLayout(trim_box)
        tb_lay.setContentsMargins(9, 7, 9, 7)
        tb_lay.setSpacing(6)

        t_head = QHBoxLayout()
        lbl_th = QLabel("✂ CẮT SỬA TRỰC TIẾP (TRIM IN / OUT)")
        lbl_th.setStyleSheet("color:#93C5FD; font-size:10px; font-weight:700; letter-spacing:0.6px;")
        self.lbl_trim_dur = QLabel("Nguyên clip")
        self.lbl_trim_dur.setStyleSheet("color:#34D399; font-size:11px; font-weight:600;")
        t_head.addWidget(lbl_th)
        t_head.addStretch()
        t_head.addWidget(self.lbl_trim_dur)
        tb_lay.addLayout(t_head)

        t_row1 = QHBoxLayout()
        t_row1.setSpacing(5)
        self.btn_set_in = QPushButton("[ Đặt IN")
        self.btn_set_in.setToolTip("Đặt điểm cắt đầu tại vị trí đang phát")
        self.btn_set_in.clicked.connect(self._set_in_from_player)
        self.spin_in = QDoubleSpinBox()
        self.spin_in.setRange(0.0, 36000.0)
        self.spin_in.setDecimals(1)
        self.spin_in.setSingleStep(0.5)
        self.spin_in.setSuffix("s")
        self.spin_in.valueChanged.connect(self._on_trim_spin_changed)

        self.btn_set_out = QPushButton("Đặt OUT ]")
        self.btn_set_out.setToolTip("Đặt điểm cắt cuối tại vị trí đang phát")
        self.btn_set_out.clicked.connect(self._set_out_from_player)
        self.spin_out = QDoubleSpinBox()
        self.spin_out.setRange(0.0, 36000.0)
        self.spin_out.setDecimals(1)
        self.spin_out.setSingleStep(0.5)
        self.spin_out.setSuffix("s")
        self.spin_out.valueChanged.connect(self._on_trim_spin_changed)

        t_row1.addWidget(self.btn_set_in)
        t_row1.addWidget(self.spin_in)
        t_row1.addWidget(self.btn_set_out)
        t_row1.addWidget(self.spin_out)
        tb_lay.addLayout(t_row1)

        t_row2 = QHBoxLayout()
        t_row2.setSpacing(5)
        self.btn_play_trim = QPushButton("▶ Xem đoạn cắt")
        self.btn_play_trim.clicked.connect(self._play_trimmed_segment)
        self.btn_reset_trim = QPushButton("↺ Reset")
        self.btn_reset_trim.clicked.connect(self._reset_trim)
        self.btn_cut_export = QPushButton("✂ Cắt xuất file...")
        self.btn_cut_export.setObjectName("PrimaryBtn")
        self.btn_cut_export.clicked.connect(lambda: self._current_item and self.trim_export_requested.emit(self._current_item))
        t_row2.addWidget(self.btn_play_trim)
        t_row2.addWidget(self.btn_reset_trim)
        t_row2.addWidget(self.btn_cut_export, 1)
        tb_lay.addLayout(t_row2)
        self.body_lay.addWidget(trim_box)

        # ==================== NOTES & TIMESTAMPED FEEDBACK BOX ====================
        fb_box = QFrame()
        fb_box.setStyleSheet("background:#11141B; border:1px solid #262C3A; border-radius:7px;")
        fb_lay = QVBoxLayout(fb_box)
        fb_lay.setContentsMargins(9, 7, 9, 7)
        fb_lay.setSpacing(5)

        lbl_fbh = QLabel("📝 GHI CHÚ & FEEDBACK TỪNG SOURCE")
        lbl_fbh.setStyleSheet("color:#FDE68A; font-size:10px; font-weight:700; letter-spacing:0.6px;")
        fb_lay.addWidget(lbl_fbh)

        self.txt_note = QPlainTextEdit()
        self.txt_note.setPlaceholderText("Ghi chú nhanh cho source này (VD: Cảnh mở đầu đẹp, dùng đoạn giữa, cần kéo LUT S-Log3)...")
        self.txt_note.setFixedHeight(54)
        self.txt_note.setStyleSheet("background:#0B0D12; border:1px solid #2D3342; border-radius:5px; padding:4px; font-size:12px;")
        self.txt_note.textChanged.connect(self._on_note_changed)
        fb_lay.addWidget(self.txt_note)

        # Add structured timestamped feedback row
        fb_ctrl = QHBoxLayout()
        fb_ctrl.setSpacing(4)
        self.combo_fb_cat = QComboBox()
        self.combo_fb_cat.addItems(["Chung", "Màu sắc", "Nét / Rung", "Âm thanh", "Dựng / Cắt", "Khách hàng"])
        self.combo_fb_cat.setFixedWidth(105)
        self.chk_fb_ts = QCheckBox("Gắn mốc giờ")
        self.chk_fb_ts.setChecked(True)
        fb_ctrl.addWidget(self.combo_fb_cat)
        fb_ctrl.addWidget(self.chk_fb_ts)
        fb_ctrl.addStretch()
        fb_lay.addLayout(fb_ctrl)

        fb_in_row = QHBoxLayout()
        fb_in_row.setSpacing(4)
        self.ed_fb = QLineEdit()
        self.ed_fb.setPlaceholderText("Nhập feedback chi tiết (Enter để lưu)...")
        self.ed_fb.returnPressed.connect(self._add_feedback)
        self.btn_add_fb = QPushButton("+ Lưu")
        self.btn_add_fb.setObjectName("PrimaryBtn")
        self.btn_add_fb.setFixedWidth(60)
        self.btn_add_fb.clicked.connect(self._add_feedback)
        fb_in_row.addWidget(self.ed_fb, 1)
        fb_in_row.addWidget(self.btn_add_fb)
        fb_lay.addLayout(fb_in_row)

        self.list_fb = QListWidget()
        self.list_fb.setMaximumHeight(115)
        self.list_fb.setStyleSheet(
            "QListWidget { background:#0B0D12; border:1px solid #232834; border-radius:5px; font-size:11px; }"
            "QListWidget::item { padding:4px; border-bottom:1px solid #1C202B; }"
            "QListWidget::item:selected { background:#1E3A8A; color:#FFFFFF; }"
        )
        self.list_fb.itemClicked.connect(self._on_fb_clicked)
        fb_lay.addWidget(self.list_fb)

        fb_del_row = QHBoxLayout()
        lbl_hint = QLabel("Nhấn vào dòng feedback để nhảy tới đúng giây đó")
        lbl_hint.setStyleSheet("color:#6B7280; font-size:10px;")
        self.btn_del_fb = QPushButton("Xóa dòng chọn")
        self.btn_del_fb.setFixedHeight(22)
        self.btn_del_fb.setStyleSheet("font-size:10px; padding:1px 7px;")
        self.btn_del_fb.clicked.connect(self._delete_selected_feedback)
        fb_del_row.addWidget(lbl_hint)
        fb_del_row.addStretch()
        fb_del_row.addWidget(self.btn_del_fb)
        fb_lay.addLayout(fb_del_row)
        self.body_lay.addWidget(fb_box)

        # ==================== CAMERA COLOR PROFILE CARD ====================
        self.profile_box = QFrame()
        self.profile_box.setStyleSheet("background:#11141B; border:1px solid #262C3A; border-radius:7px;")
        pb_lay = QVBoxLayout(self.profile_box)
        pb_lay.setContentsMargins(9, 7, 9, 7)
        pb_lay.setSpacing(4)
        lbl_phead = QLabel("CAMERA COLOR PROFILE & CODEC")
        lbl_phead.setStyleSheet("color:#9CA3AF; font-size:10px; font-weight:700; letter-spacing:0.6px;")
        pb_lay.addWidget(lbl_phead)

        p_top = QHBoxLayout()
        self.lbl_profile_pill = QLabel("Rec.709")
        self.lbl_profile_pill.setStyleSheet("background:#2563EB; color:#FFF; border-radius:5px; padding:3px 8px; font-weight:700; font-size:12px;")
        self.lbl_profile_family = QLabel("")
        self.lbl_profile_family.setStyleSheet("color:#9CA3AF; font-size:11px;")
        p_top.addWidget(self.lbl_profile_pill)
        p_top.addWidget(self.lbl_profile_family)
        p_top.addStretch()
        pb_lay.addLayout(p_top)

        self.lbl_profile_details = QLabel("—")
        self.lbl_profile_details.setWordWrap(True)
        self.lbl_profile_details.setStyleSheet("color:#D1D5DB; font-size:11px; line-height:1.35;")
        pb_lay.addWidget(self.lbl_profile_details)
        self.body_lay.addWidget(self.profile_box)

        # ==================== TECHNICAL & AI METRICS ====================
        sec_m = QLabel("CHỈ SỐ KỸ THUẬT & LOCAL AI")
        sec_m.setObjectName("SectionTitle")
        self.body_lay.addWidget(sec_m)

        self.m_overall = MetricRow("Điểm tổng (AI)")
        self.m_aes = MetricRow("Thẩm mỹ CLIP")
        self.m_sharp = MetricRow("Độ sắc nét")
        self.m_steady = MetricRow("Độ ổn định")
        self.m_exp = MetricRow("Ánh sáng")
        self.m_speech = MetricRow("Giọng nói VAD")
        self.m_noise = MetricRow("Độ sạch Audio")
        for w in (self.m_overall, self.m_aes, self.m_sharp, self.m_steady, self.m_exp, self.m_speech, self.m_noise):
            self.body_lay.addWidget(w)

        self.lbl_av_details = QLabel("")
        self.lbl_av_details.setWordWrap(True)
        self.lbl_av_details.setTextFormat(Qt.RichText)
        self.lbl_av_details.setStyleSheet("color:#9CA3AF; font-size:11px;")
        self.body_lay.addWidget(self.lbl_av_details)

        self.btn_convert_stereo = QPushButton("🎧 Convert Mono → Stereo...")
        self.btn_convert_stereo.setToolTip("Chuyển âm thanh Mono / Lệch 1 bên sang Stereo 2 kênh (giữ nguyên Video gốc -c:v copy)")
        self.btn_convert_stereo.clicked.connect(lambda: self._current_item and self.convert_stereo_requested.emit(self._current_item))
        self.body_lay.addWidget(self.btn_convert_stereo)

        sec_t = QLabel("PHÂN LOẠI & NHÃN AI")
        sec_t.setObjectName("SectionTitle")
        self.body_lay.addWidget(sec_t)

        self.lbl_badges = QLabel("—")
        self.lbl_badges.setWordWrap(True)
        self.lbl_badges.setTextFormat(Qt.RichText)
        self.body_lay.addWidget(self.lbl_badges)

        self.btn_color_match = QPushButton("🎨 Phân tích & Matching / Fake Màu theo ảnh mẫu...")
        self.btn_color_match.setStyleSheet("background:#6D28D9; border:1px solid #8B5CF6; color:#FFFFFF;")
        self.btn_color_match.clicked.connect(lambda: self._current_item and self.color_match_requested.emit(self._current_item))
        self.body_lay.addWidget(self.btn_color_match)

        self.btn_vlm = QPushButton("🤖 Chấm lại bằng Local Ollama VLM")
        self.btn_vlm.clicked.connect(lambda: self._current_item and self.vlm_verify_requested.emit(self._current_item))
        self.body_lay.addWidget(self.btn_vlm)

        self.lbl_vlm_note = QLabel("")
        self.lbl_vlm_note.setWordWrap(True)
        self.lbl_vlm_note.setStyleSheet("color:#FDE68A; font-size:11px;")
        self.body_lay.addWidget(self.lbl_vlm_note)

        self.body_lay.addStretch()

    def stop_playback(self) -> None:
        self._play_trim_only = False
        self._loaded_media_path = None
        try:
            self.player.stop()
            # Release Windows file handle held by Qt6 FFmpeg backend so trash/move/in-place stereo replace never hits WinError 32
            self.player.setSource(QUrl())
        except Exception:
            pass
        self.preview_stack.setCurrentIndex(0)

    def _on_player_error(self, _err, err_str: str) -> None:
        self._play_trim_only = False
        self.preview_stack.setCurrentIndex(0)
        thumb = self._current_item.thumbnail_paths[0] if (self._current_item and self._current_item.thumbnail_paths) else None
        self.poster_preview.set_poster(thumb, hint="⚠ Codec chưa hỗ trợ phát trực tiếp (vẫn lọc/cắt/xuất NLE bình thường)")

    def _ensure_player_armed(self) -> bool:
        """Lazily load current clip into QMediaPlayer ONLY when user explicitly plays/seeks (prevents 4K 10-bit crash on rapid grid browsing!)."""
        if not self._current_item or not self._current_item.file_path.exists():
            return False
        ext = self._current_item.file_path.suffix.lower()
        if ext in (".braw", ".r3d", ".crm"):
            thumb = self._current_item.thumbnail_paths[0] if self._current_item.thumbnail_paths else None
            self.poster_preview.set_poster(thumb, hint=f"⚠ Cinema RAW ({ext.upper()}) — xem bằng thumbnail & xuất sang Resolve")
            return False
        if self._loaded_media_path != self._current_item.file_path or self.player.source().isEmpty():
            self.player.stop()
            self.player.setSource(QUrl.fromLocalFile(str(self._current_item.file_path)))
            self._loaded_media_path = self._current_item.file_path
        self.preview_stack.setCurrentIndex(1)
        return True

    def _refresh_stars_ui(self, rating: int) -> None:
        for idx, btn in enumerate(self.star_btns, start=1):
            filled = idx <= rating
            btn.setText("★" if filled else "☆")
            btn.setStyleSheet(
                "color:#FBBF24; background:#2A2112; border:1px solid #B45309; font-size:15px; padding:0;"
                if filled
                else "color:#6B7280; background:#1A1E27; border:1px solid #2D3342; font-size:15px; padding:0;"
            )

    def _refresh_trim_label(self) -> None:
        if not self._current_item:
            self.lbl_trim_dur.setText("—")
            return
        it = self._current_item
        if it.has_trim:
            self.lbl_trim_dur.setText(f"{_fmt_sec(it.trim_in_sec)} → {_fmt_sec(it.effective_out_sec)} ({it.trimmed_duration_sec:.1f}s)")
        else:
            self.lbl_trim_dur.setText(f"Nguyên clip ({it.metadata.duration_sec:.1f}s)")

    def _refresh_feedback_list(self) -> None:
        self.list_fb.clear()
        if not self._current_item:
            return
        for idx, fb in enumerate(self._current_item.feedbacks):
            ts_str = _fmt_sec(fb.timestamp_sec) if fb.timestamp_sec is not None else "Chung"
            li = QListWidgetItem(f"[{ts_str}] ({fb.category}) {fb.text}")
            li.setData(Qt.UserRole, idx)
            self.list_fb.addItem(li)

    def load_clip(self, item: Optional[VideoAnalysisResult], autoplay: bool = False) -> None:
        self._loading = True
        self._play_trim_only = False
        same_clip = (
            item is not None
            and self._current_item is not None
            and item.file_path == self._current_item.file_path
        )
        self._current_item = item
        if not same_clip:
            self.stop_playback()
        try:
            if item is None:
                self.lbl_filename.setText("Chưa chọn video")
                self.poster_preview.set_poster(None, hint="Chưa chọn video")
                self._refresh_stars_ui(0)
                self.txt_note.setPlainText("")
                self.list_fb.clear()
                return

            self.lbl_filename.setText(item.filename)
            if not same_clip:
                thumb = item.thumbnail_paths[0] if item.thumbnail_paths else None
                self.poster_preview.set_poster(thumb, hint="▶ Nhấn để phát Video")
                self.slider.setRange(0, max(0, int(item.metadata.duration_sec * 1000)))
                self.slider.setValue(0)
                self.lbl_time.setText("00:00")
            if autoplay and self._ensure_player_armed():
                self.player.play()

            self._refresh_stars_ui(item.rating)

            # Trim spinboxes
            dur = max(0.1, item.metadata.duration_sec)
            self.spin_in.setRange(0.0, dur)
            self.spin_out.setRange(0.0, dur)
            self.spin_in.setValue(min(item.trim_in_sec, dur))
            self.spin_out.setValue(min(item.effective_out_sec, dur))
            self._refresh_trim_label()

            # Notes & Feedback
            self.txt_note.setPlainText(item.user_note)
            self._refresh_feedback_list()

            # Camera Profile & Real-Time Capture Metadata
            ensure_clip_time_and_camera(item)
            m = item.metadata
            p = m.camera_profile
            p_bg, p_fg = profile_badge_colors(p.profile_name, p.profile_family)
            self.lbl_profile_pill.setText(p.short_badge)
            self.lbl_profile_pill.setStyleSheet(
                f"background:{p_bg}; color:{p_fg}; border-radius:5px; padding:3px 9px; font-weight:700; font-size:12px;"
            )
            self.lbl_profile_family.setText(f"{p.profile_family.value} · {int(p.confidence * 100)}%")

            cam_str = m.camera_unit or f"{p.camera_make} {p.camera_model}".strip() or "Chưa rõ thân máy"
            t_icon, _tbg, t_fg = time_slot_badge(m.time_of_day)
            time_line = (
                f"<b>Thời gian quay:</b> <span style='color:{t_fg}; font-weight:700;'>"
                f"{t_icon} {m.time_of_day} · {m.capture_datetime_str or 'Chưa rõ'}</span> "
                f"({m.capture_time_source or 'Auto'})"
            )
            cicp = " / ".join(x for x in (p.color_primaries, p.color_transfer, p.color_space) if x) or "N/A"
            det_lines = [
                time_line,
                f"<b>Máy quay / Nguồn:</b> {cam_str}",
                f"<b>Video:</b> {m.width}×{m.height} ({m.resolution_tier}) · {m.fps:.2f} fps · {m.duration_sec:.1f}s · {m.orientation}",
                f"<b>Codec:</b> {m.codec} · {p.bit_depth}-bit {p.chroma_subsampling} · {m.bitrate_mbps:.1f} Mbps · {m.file_size_mb:.1f} MB",
                f"<b>Color Tags:</b> {cicp}",
                f"<b>Nhận diện Profile:</b> {p.detection_method}" + (" (+XML Sidecar)" if m.sidecar_xml else ""),
            ]
            if m.is_proxy:
                orig_hint = Path(m.original_source_path).name if m.original_source_path else "Độc lập (Proxy-only)"
                det_lines.insert(
                    0,
                    f"<b>Loại file:</b> <span style='color:#22D3EE; font-weight:700;'>⚡ FILE PROXY</span> (Gốc: {orig_hint})",
                )
            elif m.proxy_file_path:
                det_lines.insert(
                    0,
                    f"<b>Loại file:</b> <span style='color:#34D399; font-weight:700;'>✅ FILE GỐC</span> (+Proxy: {Path(m.proxy_file_path).name})",
                )
            if m.nle_source_app or m.nle_bin_name:
                nle_str = m.nle_source_app or "NLE Project"
                bin_str = f" · Bin: {m.nle_bin_name}" if m.nle_bin_name else ""
                det_lines.insert(1, f"<b>Project NLE:</b> <span style='color:#C084FC; font-weight:600;'>{nle_str}{bin_str}</span>")
            self.lbl_profile_details.setText("<br>".join(det_lines))

            # Metrics bars
            ov_col = "#10B981" if item.overall_score >= 70 else ("#F59E0B" if item.overall_score >= 45 else "#EF4444")
            self.m_overall.set_metric(item.overall_score, f"{item.overall_score:.0f}/100", ov_col)
            self.m_aes.set_metric(item.aesthetic_score * 10.0, f"{item.aesthetic_score:.1f}/10", "#8B5CF6")
            sharp_pct = (1.0 - item.blur_score) * 100.0
            self.m_sharp.set_metric(sharp_pct, f"{sharp_pct:.0f}%", "#10B981" if sharp_pct >= 55 else "#EF4444")
            steady_pct = (1.0 - item.shake_score) * 100.0
            self.m_steady.set_metric(steady_pct, f"{steady_pct:.0f}%", "#10B981" if steady_pct >= 50 else "#EF4444")
            exp_pct = (1.0 - max(item.underexposed_score, item.overexposed_score)) * 100.0
            self.m_exp.set_metric(exp_pct, f"Y={item.mean_luminance:.0f}", "#38BDF8" if exp_pct >= 50 else "#F59E0B")
            self.m_speech.set_metric(item.speech_ratio * 100.0, f"{int(item.speech_ratio * 100)}%", "#0EA5E9")
            clean_audio = 0.0 if item.is_silent else (1.0 - item.audio_noise_score) * 100.0
            self.m_noise.set_metric(clean_audio, "Tĩnh" if item.is_silent else f"{clean_audio:.0f}%", "#22C55E" if clean_audio >= 45 else "#F97316")

            if not m.has_audio:
                audio_line = "<b>Âm thanh:</b> Không có track âm thanh"
                self.btn_convert_stereo.setEnabled(False)
                self.btn_convert_stereo.setText("🎧 Không có track âm thanh")
                self.btn_convert_stereo.setStyleSheet("")
            else:
                ch_col = "#FBBF24" if item.needs_stereo_fix else "#34D399"
                lr_str = f"L: {item.audio_left_rms_db:.1f}dB · R: {item.audio_right_rms_db:.1f}dB"
                audio_line = (
                    f"<b>Âm thanh:</b> <span style='color:{ch_col}; font-weight:700;'>{item.audio_mode_label}</span> "
                    f"({m.audio_codec} {m.audio_channels}ch · {m.audio_sample_rate}Hz)<br>"
                    f"<b>Kênh L/R:</b> {lr_str} · RMS {item.audio_rms_db:.1f}dB · Peak {item.audio_peak_db:.1f}dB"
                )
                self.btn_convert_stereo.setEnabled(True)
                if item.needs_stereo_fix:
                    self.btn_convert_stereo.setText(f"🎧 Convert {item.audio_mode_label} → Stereo ngay...")
                    self.btn_convert_stereo.setStyleSheet(
                        "background:#B45309; border:1px solid #F59E0B; color:#FFFFFF; font-weight:700;"
                    )
                else:
                    self.btn_convert_stereo.setText("🎧 Cân bằng / Mở rộng Audio sang Stereo...")
                    self.btn_convert_stereo.setStyleSheet("")

            face_line = f"<b>Khuôn mặt:</b> tối đa {item.face_count_max} ({int(item.face_presence_ratio * 100)}% khung) · Cười {int(item.smile_score * 100)}%"
            self.lbl_av_details.setText(f"{audio_line}<br>{face_line}")

            chips = []
            for r in item.bad_reasons:
                chips.append(f"<span style='background:#7F1D1D; color:#FECACA; padding:2px 6px; border-radius:4px;'>⚠ {r.value}</span>")
            for t in item.good_tags:
                chips.append(f"<span style='background:#064E3B; color:#A7F3D0; padding:2px 6px; border-radius:4px;'>★ {t.value}</span>")
            for s in item.scene_tags:
                chips.append(f"<span style='background:#1E3A8A; color:#BFDBFE; padding:2px 6px; border-radius:4px;'>🎬 {s}</span>")
            self.lbl_badges.setText(" ".join(chips) if chips else "<span style='color:#6B7280;'>Chưa có nhãn đặc biệt</span>")

            if item.vlm_checked:
                verdict_txt = "LOẠI" if item.vlm_is_bad else "ĐẠT"
                self.lbl_vlm_note.setText(f"Ollama VLM: [{verdict_txt} · {item.vlm_rating:.1f}/10] {item.vlm_note}")
            else:
                self.lbl_vlm_note.setText("")
        finally:
            self._loading = False

    # --- Playback & Trim ---
    def toggle_play(self) -> None:
        self._play_trim_only = False
        if not self._ensure_player_armed():
            return
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _on_state_changed(self, state) -> None:
        self.btn_play.setText("⏸" if state == QMediaPlayer.PlayingState else "▶")

    def _on_pos_changed(self, pos: int) -> None:
        if not self._seeking:
            self.slider.setValue(pos)
        self.lbl_time.setText(_fmt_time(pos))
        if self._play_trim_only and self._current_item:
            out_ms = int(self._current_item.effective_out_sec * 1000)
            if pos >= out_ms - 60:
                self.player.pause()
                self._play_trim_only = False

    def _on_dur_changed(self, dur: int) -> None:
        self.slider.setRange(0, max(0, dur))

    def _on_seek_release(self) -> None:
        self._seeking = False
        if self._ensure_player_armed():
            self.player.setPosition(self.slider.value())

    def _toggle_mute(self) -> None:
        muted = not self.audio_out.isMuted()
        self.audio_out.setMuted(muted)
        self.btn_mute.setText("🔇" if muted else "🔊")

    def _set_in_from_player(self) -> None:
        if not self._current_item:
            return
        cur_s = round(self.player.position() / 1000.0, 2)
        out_s = self._current_item.effective_out_sec
        if cur_s >= out_s - 0.1:
            cur_s = max(0.0, out_s - 0.2)
        self.spin_in.setValue(cur_s)

    def _set_out_from_player(self) -> None:
        if not self._current_item:
            return
        cur_s = round(self.player.position() / 1000.0, 2)
        if cur_s <= self._current_item.trim_in_sec + 0.1:
            cur_s = min(self._current_item.metadata.duration_sec, self._current_item.trim_in_sec + 0.2)
        self.spin_out.setValue(cur_s)

    def _on_trim_spin_changed(self) -> None:
        if self._loading or not self._current_item:
            return
        t_in = float(self.spin_in.value())
        t_out = float(self.spin_out.value())
        if t_out <= t_in + 0.05:
            t_out = min(self._current_item.metadata.duration_sec, t_in + 0.1)
        self._current_item.trim_in_sec = round(t_in, 2)
        dur = self._current_item.metadata.duration_sec
        self._current_item.trim_out_sec = None if (dur > 0 and t_out >= dur - 0.05) else round(t_out, 2)
        self._refresh_trim_label()
        self.clip_edited.emit(self._current_item)

    def _reset_trim(self) -> None:
        if not self._current_item:
            return
        self._loading = True
        try:
            self._current_item.trim_in_sec = 0.0
            self._current_item.trim_out_sec = None
            self.spin_in.setValue(0.0)
            self.spin_out.setValue(max(0.1, self._current_item.metadata.duration_sec))
            self._refresh_trim_label()
        finally:
            self._loading = False
        self.clip_edited.emit(self._current_item)

    def _play_trimmed_segment(self) -> None:
        if not self._current_item:
            return
        if not self._ensure_player_armed():
            return
        self._play_trim_only = True
        self.player.setPosition(int(self._current_item.trim_in_sec * 1000))
        self.player.play()

    # --- Stars, Notes & Timestamped Feedback ---
    def _on_star_clicked(self, stars: int) -> None:
        if not self._current_item:
            return
        new_val = 0 if (stars > 0 and self._current_item.rating == stars) else stars
        self._refresh_stars_ui(new_val)
        self.rating_requested.emit(self._current_item, new_val)

    def _on_note_changed(self) -> None:
        if self._loading or not self._current_item:
            return
        self._current_item.user_note = self.txt_note.toPlainText()
        self.clip_edited.emit(self._current_item)

    def _add_feedback(self) -> None:
        if not self._current_item:
            return
        text = self.ed_fb.text().strip()
        if not text:
            return
        ts = round(self.player.position() / 1000.0, 2) if self.chk_fb_ts.isChecked() else None
        fb = FeedbackItem(
            timestamp_sec=ts,
            category=self.combo_fb_cat.currentText(),
            text=text,
            created_at=dt.datetime.now().strftime("%H:%M:%S"),
        )
        self._current_item.feedbacks.append(fb)
        self.ed_fb.clear()
        self._refresh_feedback_list()
        self.clip_edited.emit(self._current_item)

    def _on_fb_clicked(self, list_item: QListWidgetItem) -> None:
        if not self._current_item:
            return
        idx = list_item.data(Qt.UserRole)
        if isinstance(idx, int) and 0 <= idx < len(self._current_item.feedbacks):
            fb = self._current_item.feedbacks[idx]
            if fb.timestamp_sec is not None and self._ensure_player_armed():
                self.player.setPosition(int(fb.timestamp_sec * 1000))

    def _delete_selected_feedback(self) -> None:
        if not self._current_item:
            return
        cur = self.list_fb.currentItem()
        if not cur:
            return
        idx = cur.data(Qt.UserRole)
        if isinstance(idx, int) and 0 <= idx < len(self._current_item.feedbacks):
            self._current_item.feedbacks.pop(idx)
            self._refresh_feedback_list()
            self.clip_edited.emit(self._current_item)

    # --- Decision & Reveal ---
    def _on_pick(self) -> None:
        if self._current_item:
            new_d = ClipDecision.UNDECIDED if self._current_item.decision == ClipDecision.PICKED else ClipDecision.PICKED
            self.decision_requested.emit(self._current_item, new_d)

    def _on_reject(self) -> None:
        if self._current_item:
            new_d = ClipDecision.UNDECIDED if self._current_item.decision == ClipDecision.REJECTED else ClipDecision.REJECTED
            self.decision_requested.emit(self._current_item, new_d)

    def _open_in_explorer(self) -> None:
        if self._current_item and self._current_item.file_path.exists():
            if os.name == "nt":
                subprocess.Popen(["explorer", "/select,", str(self._current_item.file_path)])
