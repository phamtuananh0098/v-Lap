"""Fullscreen-capable Video Lightbox Player with:
- Playback (K / Space), Prev/Next (Left / Right), Speed (0.5x–2.0x)
- Pick (P), Reject (X), Star Ratings (1–5, 0 clear)
- Direct Trim In (I) & Out (O) shortcuts
- Quick Timestamped Feedback bar right inside fullscreen review!
"""

from __future__ import annotations

import datetime as dt
from typing import List

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from core.models import ClipDecision, FeedbackItem, VideoAnalysisResult
from ui.theme import profile_badge_colors


class VideoPlayerDialog(QDialog):
    decision_changed = Signal(object, object)
    rating_changed = Signal(object, int)
    clip_edited = Signal(object)

    def __init__(self, items: List[VideoAnalysisResult], start_index: int = 0, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VideoPickLab — Trình Phát Duyệt & Cắt Source")
        self.resize(1180, 760)
        self._items = items
        self._idx = max(0, min(start_index, len(items) - 1))
        self._seeking = False
        self._load_timer = QTimer(self)
        self._load_timer.setSingleShot(True)
        self._load_timer.setInterval(90)
        self._load_timer.timeout.connect(self._arm_current_media)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        # Header Info Bar
        top = QHBoxLayout()
        self.lbl_title = QLabel("")
        self.lbl_title.setStyleSheet("font-size:15px; font-weight:700;")
        self.lbl_profile = QLabel("")
        self.lbl_stars = QLabel("")
        self.lbl_stars.setStyleSheet("color:#FBBF24; font-size:14px; font-weight:700;")
        self.lbl_stats = QLabel("")
        self.lbl_stats.setStyleSheet("color:#9CA3AF;")
        top.addWidget(self.lbl_title)
        top.addWidget(self.lbl_profile)
        top.addWidget(self.lbl_stars)
        top.addStretch()
        top.addWidget(self.lbl_stats)
        lay.addLayout(top)

        # Video Surface
        self.video_widget = QVideoWidget()
        self.video_widget.setStyleSheet("background:#000000; border-radius:6px;")
        lay.addWidget(self.video_widget, 1)

        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setVolume(0.9)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.video_widget)
        self.player.positionChanged.connect(self._on_pos)
        self.player.durationChanged.connect(self._on_dur)
        self.player.playbackStateChanged.connect(self._on_state)
        self.player.errorOccurred.connect(self._on_error)

        # Seek Bar
        seek_row = QHBoxLayout()
        self.lbl_cur = QLabel("00:00")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.sliderPressed.connect(lambda: setattr(self, "_seeking", True))
        self.slider.sliderReleased.connect(self._on_seek)
        self.lbl_tot = QLabel("00:00")
        seek_row.addWidget(self.lbl_cur)
        seek_row.addWidget(self.slider, 1)
        seek_row.addWidget(self.lbl_tot)
        lay.addLayout(seek_row)

        # Quick Feedback + Trim Row
        fb_row = QHBoxLayout()
        fb_row.setSpacing(6)
        self.btn_in = QPushButton("[ Đặt IN (I)")
        self.btn_in.clicked.connect(self._mark_in)
        self.btn_out = QPushButton("Đặt OUT (O) ]")
        self.btn_out.clicked.connect(self._mark_out)
        self.lbl_trim = QLabel("Nguyên clip")
        self.lbl_trim.setStyleSheet("color:#34D399; font-weight:600;")

        self.combo_cat = QComboBox()
        self.combo_cat.addItems(["Chung", "Màu sắc", "Nét / Rung", "Âm thanh", "Dựng / Cắt", "Khách hàng"])
        self.ed_fb = QLineEdit()
        self.ed_fb.setPlaceholderText("Ghi feedback tại giây đang xem (Enter để lưu)...")
        self.ed_fb.returnPressed.connect(self._add_feedback)
        self.btn_add_fb = QPushButton("📝 Lưu Feedback")
        self.btn_add_fb.setObjectName("PrimaryBtn")
        self.btn_add_fb.clicked.connect(self._add_feedback)

        fb_row.addWidget(self.btn_in)
        fb_row.addWidget(self.btn_out)
        fb_row.addWidget(self.lbl_trim)
        fb_row.addSpacing(12)
        fb_row.addWidget(self.combo_cat)
        fb_row.addWidget(self.ed_fb, 1)
        fb_row.addWidget(self.btn_add_fb)
        lay.addLayout(fb_row)

        # Bottom Controls
        bot = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Trước (←)")
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_play = QPushButton("⏸ Dừng (K)")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_next = QPushButton("Sau (→) ▶")
        self.btn_next.clicked.connect(lambda: self._step(1))

        self.speed_combo = QComboBox()
        self.speed_combo.addItems(["0.5x", "1.0x", "1.5x", "2.0x"])
        self.speed_combo.setCurrentText("1.0x")
        self.speed_combo.currentTextChanged.connect(self._on_speed)

        self.btn_pick = QPushButton("✓ Chọn (P)")
        self.btn_pick.setObjectName("SuccessBtn")
        self.btn_pick.clicked.connect(lambda: self._set_decision(ClipDecision.PICKED))

        self.btn_reject = QPushButton("✕ Loại (X)")
        self.btn_reject.setObjectName("DangerBtn")
        self.btn_reject.clicked.connect(lambda: self._set_decision(ClipDecision.REJECTED))

        self.btn_close = QPushButton("Đóng (Esc)")
        self.btn_close.clicked.connect(self.accept)

        bot.addWidget(self.btn_prev)
        bot.addWidget(self.btn_play)
        bot.addWidget(self.btn_next)
        bot.addWidget(self.speed_combo)
        bot.addStretch()
        bot.addWidget(QLabel("Phím 1–5: Sao |"))
        bot.addWidget(self.btn_pick)
        bot.addWidget(self.btn_reject)
        bot.addWidget(self.btn_close)
        lay.addLayout(bot)

        self._load_current()

    def _fmt(self, ms: int) -> str:
        s = max(0, ms // 1000)
        return f"{s // 60:02d}:{s % 60:02d}"

    def _refresh_header(self) -> None:
        if not self._items:
            return
        item = self._items[self._idx]
        m = item.metadata
        p = m.camera_profile
        bg, fg = profile_badge_colors(p.profile_name, p.profile_family)
        self.lbl_title.setText(f"[{self._idx + 1}/{len(self._items)}] {item.filename}")
        self.lbl_profile.setText(f" {p.short_badge} ")
        self.lbl_profile.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:5px; padding:3px 8px; font-weight:700;")
        self.lbl_stars.setText(("★" * item.rating + "☆" * (5 - item.rating)) if item.rating > 0 else "☆☆☆☆☆")

        reasons = ", ".join(r.value for r in item.bad_reasons) or "Sạch lỗi"
        dec_txt = "✓ PICKED" if item.decision == ClipDecision.PICKED else ("✕ REJECTED" if item.decision == ClipDecision.REJECTED else "Chưa gắn nhãn")
        fb_txt = f" · 📝 {len(item.feedbacks)}" if item.feedbacks else ""
        self.lbl_stats.setText(f"{m.resolution_tier} · {m.fps:.1f}fps · AI {item.overall_score:.0f}/100 · {reasons} · [{dec_txt}]{fb_txt}")
        if item.has_trim:
            self.lbl_trim.setText(f"✂ {item.trim_in_sec:.1f}s → {item.effective_out_sec:.1f}s ({item.trimmed_duration_sec:.1f}s)")
        else:
            self.lbl_trim.setText(f"Nguyên clip ({m.duration_sec:.1f}s)")

    def _load_current(self) -> None:
        if not self._items:
            return
        self._refresh_header()
        self.player.stop()
        self._load_timer.start()

    def _arm_current_media(self) -> None:
        if not self._items:
            return
        item = self._items[self._idx]
        if item.file_path.exists() and item.file_path.suffix.lower() not in (".braw", ".r3d", ".crm"):
            self.player.setSource(QUrl.fromLocalFile(str(item.file_path)))
            self.player.play()

    def _on_error(self, _err, err_str: str) -> None:
        self.lbl_stats.setText(f"⚠ Không phát được trực tiếp ({err_str[:60]}) — vẫn lọc/cắt/xuất NLE bình thường")

    def _step(self, delta: int) -> None:
        if not self._items:
            return
        self._idx = (self._idx + delta) % len(self._items)
        self._load_current()

    def _toggle_play(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _on_speed(self, txt: str) -> None:
        try:
            self.player.setPlaybackRate(float(txt.replace("x", "")))
        except Exception:
            pass

    def _on_pos(self, pos: int) -> None:
        if not self._seeking:
            self.slider.setValue(pos)
        self.lbl_cur.setText(self._fmt(pos))

    def _on_dur(self, dur: int) -> None:
        self.slider.setRange(0, max(0, dur))
        self.lbl_tot.setText(self._fmt(dur))

    def _on_seek(self) -> None:
        self._seeking = False
        self.player.setPosition(self.slider.value())

    def _on_state(self, st) -> None:
        self.btn_play.setText("⏸ Dừng (K)" if st == QMediaPlayer.PlayingState else "▶ Phát (K)")

    def _set_decision(self, dec: ClipDecision) -> None:
        if not self._items:
            return
        item = self._items[self._idx]
        new_d = ClipDecision.UNDECIDED if item.decision == dec else dec
        self.decision_changed.emit(item, new_d)
        self._refresh_header()

    def _set_rating(self, stars: int) -> None:
        if not self._items:
            return
        item = self._items[self._idx]
        self.rating_changed.emit(item, stars)
        self._refresh_header()

    def _mark_in(self) -> None:
        if not self._items:
            return
        item = self._items[self._idx]
        cur = round(self.player.position() / 1000.0, 2)
        if cur < item.effective_out_sec - 0.1:
            item.trim_in_sec = cur
            self.clip_edited.emit(item)
            self._refresh_header()

    def _mark_out(self) -> None:
        if not self._items:
            return
        item = self._items[self._idx]
        cur = round(self.player.position() / 1000.0, 2)
        if cur > item.trim_in_sec + 0.1:
            item.trim_out_sec = cur
            self.clip_edited.emit(item)
            self._refresh_header()

    def _add_feedback(self) -> None:
        if not self._items:
            return
        text = self.ed_fb.text().strip()
        if not text:
            return
        item = self._items[self._idx]
        fb = FeedbackItem(
            timestamp_sec=round(self.player.position() / 1000.0, 2),
            category=self.combo_cat.currentText(),
            text=text,
            created_at=dt.datetime.now().strftime("%H:%M:%S"),
        )
        item.feedbacks.append(fb)
        self.ed_fb.clear()
        self.clip_edited.emit(item)
        self._refresh_header()

    def keyPressEvent(self, event) -> None:
        # Don't intercept typing inside the feedback input box!
        if self.ed_fb.hasFocus():
            super().keyPressEvent(event)
            return
        k = event.key()
        if k in (Qt.Key_K, Qt.Key_Space):
            self._toggle_play()
            return
        if k == Qt.Key_Left:
            self._step(-1)
            return
        if k == Qt.Key_Right:
            self._step(1)
            return
        if k == Qt.Key_P:
            self._set_decision(ClipDecision.PICKED)
            return
        if k == Qt.Key_X:
            self._set_decision(ClipDecision.REJECTED)
            return
        if k == Qt.Key_I:
            self._mark_in()
            return
        if k == Qt.Key_O:
            self._mark_out()
            return
        if Qt.Key_0 <= k <= Qt.Key_5:
            self._set_rating(k - Qt.Key_0)
            return
        super().keyPressEvent(event)

    def _release_player(self) -> None:
        self._load_timer.stop()
        try:
            self.player.stop()
            self.player.setSource(QUrl())
        except Exception:
            pass

    def done(self, r: int) -> None:
        self._release_player()
        super().done(r)

    def closeEvent(self, event) -> None:
        self._release_player()
        super().closeEvent(event)
