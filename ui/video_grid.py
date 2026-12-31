"""60fps Virtualized Video Grid with Hover Filmstrip Scrubbing, Camera Profile Pills,
AI Score Badges, and Instant Pick/Reject Controls (inspired by PickLab's PhotoGridView).
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QAbstractListModel, QModelIndex, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QListView, QStyleOptionViewItem, QStyledItemDelegate

from core.models import ClipDecision, VideoAnalysisResult
from core.timeline_organizer import time_slot_badge
from ui.theme import profile_badge_colors


class _PixmapLRU:
    def __init__(self, max_items: int = 800) -> None:
        self._max = max_items
        self._cache: OrderedDict[str, QPixmap] = OrderedDict()

    def get(self, path: str) -> Optional[QPixmap]:
        if not path:
            return None
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        if not Path(path).exists():
            return None
        pm = QPixmap(path)
        if pm.isNull():
            return None
        self._cache[path] = pm
        if len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return pm

    def clear(self) -> None:
        self._cache.clear()


def _format_duration(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


class VideoListModel(QAbstractListModel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._items: List[VideoAnalysisResult] = []

    def set_items(self, items: List[VideoAnalysisResult]) -> None:
        self.beginResetModel()
        self._items = list(items)
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._items)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._items)):
            return None
        if role == Qt.UserRole:
            return self._items[index.row()]
        if role == Qt.DisplayRole:
            return self._items[index.row()].filename
        return None

    def item_at(self, row: int) -> Optional[VideoAnalysisResult]:
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def notify_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._items):
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx)


class VideoCardDelegate(QStyledItemDelegate):
    CARD_W = 296
    CARD_H = 248
    THUMB_H = 160

    def __init__(self, grid_view: "VideoGridView") -> None:
        super().__init__(grid_view)
        self.grid_view = grid_view
        self.pix_cache = _PixmapLRU(900)

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(self.CARD_W, self.CARD_H)

    @staticmethod
    def _draw_pill(
        painter: QPainter,
        x: int,
        y: int,
        text: str,
        bg_hex: str,
        fg_hex: str,
        font_size: int = 9,
        max_w: int = 160,
    ) -> int:
        f = QFont("Segoe UI", font_size, QFont.Bold)
        painter.setFont(f)
        fm = painter.fontMetrics()
        elided = fm.elidedText(text, Qt.ElideRight, max_w - 12)
        tw = fm.horizontalAdvance(elided)
        pw = tw + 12
        ph = 20
        rect = QRect(x, y, pw, ph)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(bg_hex))
        painter.drawRoundedRect(rect, 5, 5)
        painter.setPen(QColor(fg_hex))
        painter.drawText(rect, Qt.AlignCenter, elided)
        return pw

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        item: Optional[VideoAnalysisResult] = index.data(Qt.UserRole)
        if item is None:
            return

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        rect = option.rect.adjusted(6, 6, -6, -6)
        is_selected = bool(option.state & QStyleOptionViewItem.State_Selected) if hasattr(QStyleOptionViewItem, "State_Selected") else (index.row() == self.grid_view.currentIndex().row())

        # Card background & decision border
        bg = QColor("#1A1E27")
        border = QColor("#2B3140")
        border_w = 1.5
        if item.decision == ClipDecision.PICKED:
            border = QColor("#10B981")
            border_w = 2.2
        elif item.decision == ClipDecision.REJECTED:
            border = QColor("#EF4444")
            border_w = 2.2
        if is_selected:
            bg = QColor("#202636")
            border = QColor("#38BDF8")
            border_w = 2.5

        painter.setBrush(bg)
        painter.setPen(QPen(border, border_w))
        painter.drawRoundedRect(rect, 9, 9)

        # Thumbnail box (supports live hover filmstrip scrubbing!)
        thumb_rect = QRect(rect.left() + 1, rect.top() + 1, rect.width() - 2, self.THUMB_H)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(thumb_rect.x(), thumb_rect.y(), thumb_rect.width(), thumb_rect.height(), 8, 8)
        painter.save()
        painter.setClipPath(clip_path)
        painter.fillRect(thumb_rect, QColor("#0B0D11"))

        frame_idx = 0
        hovered = self.grid_view.hover_row == index.row()
        if hovered and len(item.thumbnail_paths) > 1:
            frac = max(0.0, min(0.999, self.grid_view.hover_scrub_ratio))
            frame_idx = int(frac * len(item.thumbnail_paths))

        pm = self.pix_cache.get(item.thumbnail_paths[frame_idx]) if item.thumbnail_paths else None
        if pm is not None:
            scaled = pm.scaled(thumb_rect.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            sx = max(0, (scaled.width() - thumb_rect.width()) // 2)
            sy = max(0, (scaled.height() - thumb_rect.height()) // 2)
            painter.drawPixmap(thumb_rect, scaled, QRect(sx, sy, thumb_rect.width(), thumb_rect.height()))
        else:
            painter.setPen(QColor("#6B7280"))
            painter.drawText(thumb_rect, Qt.AlignCenter, "No Preview")

        # Subtle top & bottom gradient scrim for readability
        painter.fillRect(QRect(thumb_rect.left(), thumb_rect.top(), thumb_rect.width(), 32), QColor(0, 0, 0, 120))
        painter.fillRect(QRect(thumb_rect.left(), thumb_rect.bottom() - 28, thumb_rect.width(), 29), QColor(0, 0, 0, 155))

        # Top-Left: Camera Color Profile Pill (S-Log3 10b, D-Log M, HLG, Rec.709...)
        prof = item.metadata.camera_profile
        p_bg, p_fg = profile_badge_colors(prof.profile_name, prof.profile_family)
        pw_prof = self._draw_pill(painter, thumb_rect.left() + 7, thumb_rect.top() + 6, prof.short_badge, p_bg, p_fg, 8, 128)

        # Second-Row Left: Proxy / Linked-Proxy / Mono Audio Badges
        left_row2_x = thumb_rect.left() + 7
        if item.metadata.is_proxy:
            pw_px = self._draw_pill(painter, left_row2_x, thumb_rect.top() + 29, "⚡ PROXY", "#0E7490", "#CFFAFE", 8, 76)
            left_row2_x += pw_px + 4
        elif item.metadata.proxy_file_path:
            pw_px = self._draw_pill(painter, left_row2_x, thumb_rect.top() + 29, "+PROXY", "#1E3A8A", "#BFDBFE", 8, 66)
            left_row2_x += pw_px + 4

        if item.needs_stereo_fix:
            audio_tag = (
                "🎧 MONO" if item.audio_channel_mode == "mono"
                else ("⚠ L-ONLY" if item.audio_channel_mode == "one_sided_left" else "⚠ R-ONLY")
            )
            self._draw_pill(painter, left_row2_x, thumb_rect.top() + 29, audio_tag, "#B45309", "#FEF3C7", 8, 86)

        # Top-Right: Resolution + FPS + Duration
        fps_str = f"{int(round(item.metadata.fps))}p" if item.metadata.fps > 0 else ""
        meta_pill = f"{item.metadata.resolution_tier} {fps_str} · {_format_duration(item.metadata.duration_sec)}".strip()
        f_meta = QFont("Segoe UI", 8, QFont.Bold)
        painter.setFont(f_meta)
        mw = painter.fontMetrics().horizontalAdvance(meta_pill) + 12
        self._draw_pill(painter, thumb_rect.right() - mw - 6, thumb_rect.top() + 6, meta_pill, "#111827", "#E5E7EB", 8, 140)

        # Second-Row Right: Real-Time Shooting Clock & Time-of-Day Slot Pill (e.g. ☀️ 08:14 · Sáng)
        if item.metadata.time_of_day:
            t_icon, t_bg, t_fg = time_slot_badge(item.metadata.time_of_day)
            hhmm = item.metadata.capture_datetime_str[11:16] if len(item.metadata.capture_datetime_str) >= 16 else ""
            time_pill = f"{t_icon} {hhmm} · {item.metadata.time_of_day}".strip() if hhmm else f"{t_icon} {item.metadata.time_of_day}"
            painter.setFont(f_meta)
            tw_t = min(140, painter.fontMetrics().horizontalAdvance(time_pill) + 12)
            self._draw_pill(painter, thumb_rect.right() - tw_t - 6, thumb_rect.top() + 29, time_pill, t_bg, t_fg, 8, 140)

        # Bottom-Left of Thumbnail: AI Score + Stars + Trim/Note badges + Semantic Match
        score = item.overall_score
        s_bg = "#059669" if score >= 70 else ("#D97706" if score >= 45 else "#DC2626")
        cur_x = thumb_rect.left() + 7
        sw = self._draw_pill(painter, cur_x, thumb_rect.bottom() - 24, f"AI {score:.0f}", s_bg, "#FFFFFF", 8, 60)
        cur_x += sw + 4

        if item.rating > 0:
            stars_str = "★" * item.rating
            stw = self._draw_pill(painter, cur_x, thumb_rect.bottom() - 24, stars_str, "#451A03", "#FBBF24", 8, 72)
            cur_x += stw + 4

        if item.has_trim:
            tw = self._draw_pill(painter, cur_x, thumb_rect.bottom() - 24, f"✂ {item.trimmed_duration_sec:.1f}s", "#1E3A8A", "#BFDBFE", 8, 62)
            cur_x += tw + 4

        if item.has_notes_or_feedback:
            fb_cnt = len(item.feedbacks)
            nt_txt = f"📝{fb_cnt}" if fb_cnt > 0 else "📝"
            nw = self._draw_pill(painter, cur_x, thumb_rect.bottom() - 24, nt_txt, "#312E81", "#E0E7FF", 8, 42)
            cur_x += nw + 4

        if item.search_similarity > 0.0 and cur_x < thumb_rect.right() - 80:
            self._draw_pill(
                painter,
                cur_x,
                thumb_rect.bottom() - 24,
                f"{int(item.search_similarity * 100)}%",
                "#0284C7",
                "#FFFFFF",
                8,
                48,
            )

        # Bottom-Right of Thumbnail: Decision Status Icon
        if item.decision == ClipDecision.PICKED:
            self._draw_pill(painter, thumb_rect.right() - 62, thumb_rect.bottom() - 24, "✓ PICK", "#10B981", "#052E16", 8, 56)
        elif item.decision == ClipDecision.REJECTED:
            self._draw_pill(painter, thumb_rect.right() - 66, thumb_rect.bottom() - 24, "✕ LOẠI", "#EF4444", "#FFFFFF", 8, 60)

        # Hover filmstrip scrub indicator bar
        if hovered and len(item.thumbnail_paths) > 1:
            bar_y = thumb_rect.bottom() - 3
            painter.fillRect(QRect(thumb_rect.left(), bar_y, thumb_rect.width(), 3), QColor(255, 255, 255, 50))
            fill_w = int(thumb_rect.width() * max(0.05, self.grid_view.hover_scrub_ratio))
            painter.fillRect(QRect(thumb_rect.left(), bar_y, fill_w, 3), QColor("#38BDF8"))

        painter.restore()

        # Footer Info Area
        body_x = rect.left() + 10
        body_w = rect.width() - 20
        cur_y = thumb_rect.bottom() + 8

        # Filename
        f_title = QFont("Segoe UI", 9, QFont.DemiBold)
        painter.setFont(f_title)
        painter.setPen(QColor("#F3F4F6"))
        title_text = painter.fontMetrics().elidedText(item.filename, Qt.ElideMiddle, body_w)
        painter.drawText(QRect(body_x, cur_y, body_w, 18), Qt.AlignLeft | Qt.AlignVCenter, title_text)
        cur_y += 20

        # Sub-line: Camera Unit / Codec / Audio summary (highlights Mono / One-Sided channels!)
        cam_str = item.metadata.camera_unit or f"{prof.camera_make} {prof.camera_model}".strip() or item.metadata.codec
        if item.audio_channel_mode == "mono":
            ch_short = "Mono 1ch"
        elif item.audio_channel_mode == "one_sided_left":
            ch_short = "L-Only"
        elif item.audio_channel_mode == "one_sided_right":
            ch_short = "R-Only"
        elif item.audio_channel_mode == "dual_mono":
            ch_short = "2ch Dual-Mono"
        elif item.audio_channel_mode == "surround":
            ch_short = f"{item.metadata.audio_channels}ch"
        else:
            ch_short = "Stereo"

        if item.is_silent:
            audio_icon = "🔇 Tĩnh"
        elif item.speech_ratio >= 0.18:
            audio_icon = f"🎤 Thoại ({ch_short})"
        else:
            audio_icon = f"🔊 {ch_short} {item.audio_rms_db:.0f}dB"
        sub_line = f"{cam_str} · {prof.chroma_subsampling} · {audio_icon}"
        f_sub = QFont("Segoe UI", 8)
        painter.setFont(f_sub)
        painter.setPen(QColor("#9CA3AF"))
        painter.drawText(QRect(body_x, cur_y, body_w, 16), Qt.AlignLeft | Qt.AlignVCenter, painter.fontMetrics().elidedText(sub_line, Qt.ElideRight, body_w))
        cur_y += 20

        # Bottom Badge Row: Bad Reasons (priority) or Scene Tags / Good Tags
        pill_x = body_x
        if item.bad_reasons:
            for r in item.bad_reasons[:2]:
                w_used = self._draw_pill(painter, pill_x, cur_y, r.value, "#7F1D1D", "#FECACA", 8, 130)
                pill_x += w_used + 5
                if pill_x > rect.right() - 50:
                    break
        else:
            tags_to_show = item.scene_tags[:2] if item.scene_tags else [t.value for t in item.good_tags[:2]]
            for t in tags_to_show:
                w_used = self._draw_pill(painter, pill_x, cur_y, t, "#1E293B", "#93C5FD", 8, 130)
                pill_x += w_used + 5
                if pill_x > rect.right() - 50:
                    break

        painter.restore()


class VideoGridView(QListView):
    """60fps QListView with mouse-hover filmstrip scrub & quick keyboard/double-click signals."""

    clip_selected = Signal(object)       # VideoAnalysisResult
    clip_activated = Signal(object)      # Double-click or Enter -> open player
    decision_toggled = Signal(object, object)  # (VideoAnalysisResult, ClipDecision)
    rating_changed = Signal(object, int)       # (VideoAnalysisResult, 0..5)
    add_to_sequence_requested = Signal(list)   # List[VideoAnalysisResult]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("VideoGrid")
        self.setViewMode(QListView.IconMode)
        self.setResizeMode(QListView.Adjust)
        self.setMovement(QListView.Static)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setUniformItemSizes(True)
        self.setSpacing(6)
        self.setMouseTracking(True)

        self.video_model = VideoListModel(self)
        self.setModel(self.video_model)
        self.delegate = VideoCardDelegate(self)
        self.setItemDelegate(self.delegate)

        self.hover_row: int = -1
        self.hover_scrub_ratio: float = 0.0

        self.selectionModel().currentChanged.connect(self._on_current_changed)
        self.doubleClicked.connect(self._on_double_click)

    def set_clips(self, items: List[VideoAnalysisResult]) -> None:
        self.hover_row = -1
        self.video_model.set_items(items)
        if items:
            self.setCurrentIndex(self.video_model.index(0, 0))

    def selected_clips(self) -> List[VideoAnalysisResult]:
        out: List[VideoAnalysisResult] = []
        for idx in self.selectionModel().selectedIndexes():
            it = self.video_model.item_at(idx.row())
            if it is not None:
                out.append(it)
        if not out:
            cur = self.currentIndex()
            if cur.isValid():
                it = self.video_model.item_at(cur.row())
                if it is not None:
                    out.append(it)
        return out

    def refresh_current(self) -> None:
        for idx in self.selectionModel().selectedIndexes():
            self.video_model.notify_row_changed(idx.row())
        cur = self.currentIndex()
        if cur.isValid():
            self.video_model.notify_row_changed(cur.row())

    def _on_current_changed(self, current: QModelIndex, _prev: QModelIndex) -> None:
        if current.isValid():
            item = self.video_model.item_at(current.row())
            if item is not None:
                self.clip_selected.emit(item)

    def _on_double_click(self, index: QModelIndex) -> None:
        if index.isValid():
            item = self.video_model.item_at(index.row())
            if item is not None:
                self.clip_activated.emit(item)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos: QPoint = event.position().toPoint()
        idx = self.indexAt(pos)
        old_row = self.hover_row
        if idx.isValid():
            rect = self.visualRect(idx)
            self.hover_row = idx.row()
            self.hover_scrub_ratio = max(0.0, min(1.0, (pos.x() - rect.left()) / max(1, rect.width())))
            self.viewport().update(rect)
            if old_row != -1 and old_row != self.hover_row:
                self.viewport().update(self.visualRect(self.video_model.index(old_row, 0)))
        else:
            self.hover_row = -1
            if old_row != -1:
                self.viewport().update(self.visualRect(self.video_model.index(old_row, 0)))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self.hover_row != -1:
            old = self.hover_row
            self.hover_row = -1
            self.viewport().update(self.visualRect(self.video_model.index(old, 0)))
        super().leaveEvent(event)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key_Space:
            for item in self.selected_clips():
                new_dec = ClipDecision.UNDECIDED if item.decision == ClipDecision.PICKED else ClipDecision.PICKED
                self.decision_toggled.emit(item, new_dec)
            self.refresh_current()
            return
        if key == Qt.Key_X:
            for item in self.selected_clips():
                new_dec = ClipDecision.UNDECIDED if item.decision == ClipDecision.REJECTED else ClipDecision.REJECTED
                self.decision_toggled.emit(item, new_dec)
            self.refresh_current()
            return
        if Qt.Key_0 <= key <= Qt.Key_5:
            stars = key - Qt.Key_0
            for item in self.selected_clips():
                self.rating_changed.emit(item, stars)
            self.refresh_current()
            return
        if key == Qt.Key_T:
            sel = self.selected_clips()
            if sel:
                self.add_to_sequence_requested.emit(sel)
            return
        if key in (Qt.Key_Return, Qt.Key_Enter):
            cur = self.currentIndex()
            if cur.isValid():
                it = self.video_model.item_at(cur.row())
                if it:
                    self.clip_activated.emit(it)
            return
        super().keyPressEvent(event)
