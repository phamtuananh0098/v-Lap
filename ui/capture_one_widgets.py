"""Authentic Capture One Pro-style Interactive Widgets for v-Lap V1.1:
- CollapsibleSection (accordion panel with Reset button)
- LabeledSlider (compact Capture One slider + numeric readout)
- ColorWheelWidget (interactive Hue-Saturation circular wheel + Lightness slider for 3-Way Color Balance)
- CurveEditorWidget (interactive draggable spline curve with RGB/Luma/R/G/B tabs + live histogram background)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QConicalGradient,
    QFont,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class CollapsibleSection(QFrame):
    """Capture One Pro dark collapsible accordion section with optional Reset button."""

    reset_clicked = Signal()

    def __init__(self, title: str, expanded: bool = True, show_reset: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet("QFrame { background:#181B22; border:1px solid #262B36; border-radius:6px; }")
        self._expanded = expanded

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 6)
        outer.setSpacing(4)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 2, 2, 2)
        self.btn_toggle = QPushButton(f"{'▾' if expanded else '▸'}  {title}")
        self.btn_toggle.setStyleSheet(
            "QPushButton { background:transparent; border:none; color:#F3F4F6; font-weight:700; "
            "font-size:12px; text-align:left; padding:2px 4px; }"
            "QPushButton:hover { color:#F59E0B; }"
        )
        self.btn_toggle.clicked.connect(self._toggle)
        hdr.addWidget(self.btn_toggle, 1)

        if show_reset:
            btn_rst = QPushButton("↺")
            btn_rst.setToolTip(f"Đặt lại {title}")
            btn_rst.setFixedSize(22, 20)
            btn_rst.setStyleSheet("QPushButton { background:transparent; border:none; color:#9CA3AF; padding:0; } QPushButton:hover { color:#F59E0B; }")
            btn_rst.clicked.connect(self.reset_clicked.emit)
            hdr.addWidget(btn_rst)

        outer.addLayout(hdr)

        self.body = QWidget()
        self.body.setStyleSheet("background:transparent; border:none;")
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(4, 2, 4, 2)
        self.body_lay.setSpacing(5)
        self.body.setVisible(expanded)
        outer.addWidget(self.body)
        self._title = title

    def _toggle(self) -> None:
        self._expanded = not self._expanded
        self.body.setVisible(self._expanded)
        self.btn_toggle.setText(f"{'▾' if self._expanded else '▸'}  {self._title}")


class C1Slider(QWidget):
    """Capture One Pro compact horizontal slider with label, numeric badge & gradient option."""

    value_changed = Signal(float)

    def __init__(
        self,
        label: str,
        lo: float,
        hi: float,
        default: float = 0.0,
        scale: float = 1.0,
        suffix: str = "",
        decimals: int = 0,
        groove_qss: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._scale = scale
        self._default = default
        self._suffix = suffix
        self._decimals = decimals

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self.lbl = QLabel(label)
        self.lbl.setFixedWidth(84)
        self.lbl.setStyleSheet("color:#D1D5DB; font-size:11px; border:none;")

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(round(lo * scale)), int(round(hi * scale)))
        self.slider.setValue(int(round(default * scale)))
        if groove_qss:
            self.slider.setStyleSheet(groove_qss)
        self.slider.valueChanged.connect(self._on_int_changed)

        self.val_lbl = QLabel(self._fmt(default))
        self.val_lbl.setFixedWidth(48)
        self.val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.val_lbl.setStyleSheet(
            "background:#11141A; color:#F3F4F6; border:1px solid #2A303E; border-radius:3px; padding:1px 4px; font-size:11px;"
        )

        lay.addWidget(self.lbl)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.val_lbl)

    def _fmt(self, v: float) -> str:
        if self._decimals > 0:
            return f"{v:.{self._decimals}f}{self._suffix}"
        return f"{int(round(v))}{self._suffix}"

    def _on_int_changed(self, iv: int) -> None:
        fv = iv / self._scale
        self.val_lbl.setText(self._fmt(fv))
        self.value_changed.emit(fv)

    def value(self) -> float:
        return self.slider.value() / self._scale

    def set_value(self, fv: float, silent: bool = True) -> None:
        if silent:
            self.slider.blockSignals(True)
        self.slider.setValue(int(round(fv * self._scale)))
        self.val_lbl.setText(self._fmt(fv))
        if silent:
            self.slider.blockSignals(False)

    def reset(self) -> None:
        self.set_value(self._default, silent=False)


class ColorWheelWidget(QWidget):
    """Capture One Pro interactive circular Hue/Saturation Wheel + Lightness slider for 3-Way Color Balance."""

    changed = Signal(float, float, float)  # hue_deg (0..360), sat (0..100), lum (-100..100)

    def __init__(self, title: str, wheel_size: int = 92, parent=None) -> None:
        super().__init__(parent)
        self._title = title
        self._hue = 0.0
        self._sat = 0.0
        self._lum = 0.0
        self._dragging = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(3)

        self.lbl = QLabel(title)
        self.lbl.setAlignment(Qt.AlignCenter)
        self.lbl.setStyleSheet("color:#D1D5DB; font-size:11px; font-weight:600; border:none;")
        lay.addWidget(self.lbl)

        self.canvas = _WheelCanvas(wheel_size, self)
        self.canvas.moved.connect(self._on_wheel_moved)
        lay.addWidget(self.canvas, 0, Qt.AlignCenter)

        self.lum_slider = QSlider(Qt.Horizontal)
        self.lum_slider.setRange(-50, 50)
        self.lum_slider.setValue(0)
        self.lum_slider.setToolTip(f"{title} Lightness")
        self.lum_slider.valueChanged.connect(self._on_lum_changed)
        lay.addWidget(self.lum_slider)

        self.lbl_val = QLabel("H:0° S:0 L:0")
        self.lbl_val.setAlignment(Qt.AlignCenter)
        self.lbl_val.setStyleSheet("color:#9CA3AF; font-size:9px; border:none;")
        lay.addWidget(self.lbl_val)

    def set_values(self, hue: float, sat: float, lum: float, silent: bool = True) -> None:
        self._hue = hue % 360.0
        self._sat = max(0.0, min(100.0, sat))
        self._lum = max(-50.0, min(50.0, lum))
        self.canvas.set_hs(self._hue, self._sat)
        if silent:
            self.lum_slider.blockSignals(True)
        self.lum_slider.setValue(int(round(self._lum)))
        if silent:
            self.lum_slider.blockSignals(False)
        self.lbl_val.setText(f"H:{int(self._hue)}° S:{int(self._sat)} L:{int(self._lum)}")

    def values(self) -> Tuple[float, float, float]:
        return (self._hue, self._sat, self._lum)

    def _on_wheel_moved(self, hue: float, sat: float) -> None:
        self._hue, self._sat = hue, sat
        self.lbl_val.setText(f"H:{int(self._hue)}° S:{int(self._sat)} L:{int(self._lum)}")
        self.changed.emit(self._hue, self._sat, self._lum)

    def _on_lum_changed(self, v: int) -> None:
        self._lum = float(v)
        self.lbl_val.setText(f"H:{int(self._hue)}° S:{int(self._sat)} L:{int(self._lum)}")
        self.changed.emit(self._hue, self._sat, self._lum)


class _WheelCanvas(QWidget):
    moved = Signal(float, float)

    def __init__(self, size: int = 92, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setCursor(Qt.CrossCursor)
        self._hue = 0.0
        self._sat = 0.0
        self._dragging = False

    def set_hs(self, hue: float, sat: float) -> None:
        self._hue = hue
        self._sat = sat
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.RightButton:
            self._hue, self._sat = 0.0, 0.0
            self.update()
            self.moved.emit(0.0, 0.0)
            return
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._update_from_pos(event.position())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._update_from_pos(event.position())

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._dragging = False

    def _update_from_pos(self, pos: QPointF) -> None:
        cx, cy = self.width() / 2.0, self.height() / 2.0
        rad = min(cx, cy) - 6.0
        dx, dy = pos.x() - cx, cy - pos.y()
        dist = math.hypot(dx, dy)
        sat = min(100.0, (dist / max(1.0, rad)) * 100.0)
        hue = (math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0
        if sat < 4.0:
            sat = 0.0
        self._hue, self._sat = hue, sat
        self.update()
        self.moved.emit(self._hue, self._sat)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        rad = min(cx, cy) - 5.0
        rect = QRectF(cx - rad, cy - rad, rad * 2, rad * 2)

        # Dark interior + rainbow hue rim (matching Capture One Color Balance look!)
        p.setBrush(QColor("#14171E"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(rect)

        conical = QConicalGradient(cx, cy, 0.0)
        for stop, col in (
            (0.0, "#EF4444"),
            (0.166, "#EAB308"),
            (0.333, "#22C55E"),
            (0.50, "#06B6D4"),
            (0.666, "#3B82F6"),
            (0.833, "#D946EF"),
            (1.0, "#EF4444"),
        ):
            conical.setColorAt(stop, QColor(col))
        p.setPen(QPen(conical, 4.0))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(rect)

        # Center crosshair
        p.setPen(QPen(QColor("#4B5563"), 1))
        p.drawEllipse(QPointF(cx, cy), 3.0, 3.0)

        # Active puck
        ang = math.radians(self._hue)
        r_px = (self._sat / 100.0) * (rad - 4.0)
        px = cx + math.cos(ang) * r_px
        py = cy - math.sin(ang) * r_px
        if self._sat > 0.5:
            p.setPen(QPen(QColor("#F59E0B"), 1.5))
            p.drawLine(QPointF(cx, cy), QPointF(px, py))
        p.setBrush(QColor("#F9FAFB"))
        p.setPen(QPen(QColor("#F59E0B"), 1.8))
        p.drawEllipse(QPointF(px, py), 4.5, 4.5)


class CurveEditorWidget(QWidget):
    """Interactive Capture One Pro Tone Curve Editor (RGB / Luma / Red / Green / Blue) with live histogram."""

    curve_changed = Signal(str, list)  # (channel_name, [[x, y], ...])

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._channel = "RGB"
        self._curves: Dict[str, List[List[float]]] = {
            ch: [[0.0, 0.0], [1.0, 1.0]] for ch in ("RGB", "Luma", "Red", "Green", "Blue")
        }
        self._hists: Optional[List[np.ndarray]] = None
        self._drag_idx: int = -1

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        tab_row = QHBoxLayout()
        tab_row.setSpacing(2)
        self._tab_btns: Dict[str, QPushButton] = {}
        for ch in ("RGB", "Luma", "Red", "Green", "Blue"):
            b = QPushButton(ch)
            b.setFixedHeight(22)
            b.clicked.connect(lambda _=False, c=ch: self.set_channel(c))
            self._tab_btns[ch] = b
            tab_row.addWidget(b)
        lay.addLayout(tab_row)

        self.canvas = _CurveCanvas(self)
        self.canvas.points_edited.connect(self._on_points_edited)
        lay.addWidget(self.canvas)

        hint = QLabel("Nhấn để thêm/kéo điểm · Chuột phải để xóa điểm")
        hint.setStyleSheet("color:#6B7280; font-size:10px; border:none;")
        lay.addWidget(hint)

        self.set_channel("RGB")

    def set_channel(self, ch: str) -> None:
        self._channel = ch
        for k, b in self._tab_btns.items():
            active = k == ch
            b.setStyleSheet(
                "QPushButton { background:#232834; color:#F59E0B; border:none; border-bottom:2px solid #F59E0B; font-size:11px; font-weight:700; padding:1px 6px; }"
                if active
                else "QPushButton { background:transparent; color:#9CA3AF; border:none; font-size:11px; padding:1px 6px; }"
            )
        self.canvas.set_state(ch, self._curves[ch], self._hists)

    def set_all_curves(self, curves: Dict[str, List[List[float]]]) -> None:
        for ch in ("RGB", "Luma", "Red", "Green", "Blue"):
            if ch in curves:
                self._curves[ch] = [list(p) for p in curves[ch]]
        self.canvas.set_state(self._channel, self._curves[self._channel], self._hists)

    def set_histogram_frame(self, rgb: Optional[np.ndarray]) -> None:
        if rgb is None or rgb.size == 0:
            self._hists = None
        else:
            self._hists = []
            for ch in range(3):
                h, _ = np.histogram(rgb[:, :, ch], bins=64, range=(0, 256))
                self._hists.append(h.astype(np.float32) / max(1.0, float(h.max())))
        self.canvas.set_state(self._channel, self._curves[self._channel], self._hists)

    def _on_points_edited(self, pts: List[List[float]]) -> None:
        self._curves[self._channel] = pts
        self.curve_changed.emit(self._channel, pts)


class _CurveCanvas(QWidget):
    points_edited = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(162)
        self.setCursor(Qt.CrossCursor)
        self._channel = "RGB"
        self._pts: List[List[float]] = [[0.0, 0.0], [1.0, 1.0]]
        self._hists: Optional[List[np.ndarray]] = None
        self._drag_idx: int = -1

    def set_state(self, ch: str, pts: List[List[float]], hists: Optional[List[np.ndarray]]) -> None:
        self._channel = ch
        self._pts = sorted([list(p) for p in pts], key=lambda x: x[0])
        self._hists = hists
        self.update()

    def _to_px(self, x: float, y: float) -> QPointF:
        m = 8.0
        w = self.width() - 2 * m
        h = self.height() - 2 * m
        return QPointF(m + x * w, m + (1.0 - y) * h)

    def _from_px(self, pos: QPointF) -> Tuple[float, float]:
        m = 8.0
        w = max(1.0, self.width() - 2 * m)
        h = max(1.0, self.height() - 2 * m)
        return (
            float(np.clip((pos.x() - m) / w, 0.0, 1.0)),
            float(np.clip(1.0 - (pos.y() - m) / h, 0.0, 1.0)),
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        nearest_idx, nearest_d = -1, 14.0
        for idx, (x, y) in enumerate(self._pts):
            pt = self._to_px(x, y)
            d = math.hypot(pt.x() - pos.x(), pt.y() - pos.y())
            if d < nearest_d:
                nearest_d = d
                nearest_idx = idx

        if event.button() == Qt.RightButton:
            if nearest_idx > 0 and nearest_idx < len(self._pts) - 1:
                self._pts.pop(nearest_idx)
                self.update()
                self.points_edited.emit([list(p) for p in self._pts])
            return

        if event.button() == Qt.LeftButton:
            if nearest_idx != -1:
                self._drag_idx = nearest_idx
            else:
                nx, ny = self._from_px(pos)
                self._pts.append([round(nx, 3), round(ny, 3)])
                self._pts.sort(key=lambda p: p[0])
                self._drag_idx = min(range(len(self._pts)), key=lambda i: abs(self._pts[i][0] - nx))
                self.update()
                self.points_edited.emit([list(p) for p in self._pts])

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_idx < 0 or self._drag_idx >= len(self._pts):
            return
        nx, ny = self._from_px(event.position())
        if self._drag_idx == 0:
            nx = 0.0
        elif self._drag_idx == len(self._pts) - 1:
            nx = 1.0
        else:
            lo = self._pts[self._drag_idx - 1][0] + 0.02
            hi = self._pts[self._drag_idx + 1][0] - 0.02
            nx = float(np.clip(nx, lo, hi))
        self._pts[self._drag_idx] = [round(nx, 3), round(ny, 3)]
        self.update()
        self.points_edited.emit([list(p) for p in self._pts])

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._drag_idx = -1

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect()
        p.fillRect(r, QColor("#111318"))
        p.setPen(QPen(QColor("#2A303D"), 1))
        p.drawRect(r.adjusted(0, 0, -1, -1))

        # 4x4 grid
        p.setPen(QPen(QColor("#1E222C"), 1))
        for k in (0.25, 0.5, 0.75):
            a, b = self._to_px(k, 0.0), self._to_px(k, 1.0)
            p.drawLine(a, b)
            c, d = self._to_px(0.0, k), self._to_px(1.0, k)
            p.drawLine(c, d)

        # Diagonal reference
        p.setPen(QPen(QColor("#2D3342"), 1, Qt.DashLine))
        p.drawLine(self._to_px(0.0, 0.0), self._to_px(1.0, 1.0))

        # Background RGB histogram
        if self._hists:
            cols = [QColor(239, 68, 68, 90), QColor(34, 197, 94, 90), QColor(59, 130, 246, 100)]
            for h_arr, col in zip(self._hists, cols):
                path = QPainterPath()
                n = len(h_arr)
                for i, val in enumerate(h_arr):
                    pt = self._to_px(i / max(1, n - 1), float(val) * 0.85)
                    if i == 0:
                        path.moveTo(pt)
                    else:
                        path.lineTo(pt)
                p.setPen(QPen(col, 1.2))
                p.drawPath(path)

        # Curve line
        ch_color = {
            "RGB": "#F3F4F6",
            "Luma": "#F59E0B",
            "Red": "#EF4444",
            "Green": "#22C55E",
            "Blue": "#3B82F6",
        }.get(self._channel, "#F3F4F6")

        from core.capture_one_grade import _eval_curve_1d

        xs = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        ys = _eval_curve_1d(xs, self._pts)
        cpath = QPainterPath()
        for i, (xv, yv) in enumerate(zip(xs, ys)):
            pt = self._to_px(float(xv), float(yv))
            if i == 0:
                cpath.moveTo(pt)
            else:
                cpath.lineTo(pt)
        p.setPen(QPen(QColor(ch_color), 2.0))
        p.drawPath(cpath)

        # Control points
        for x, y in self._pts:
            pt = self._to_px(x, y)
            p.setBrush(QColor("#111318"))
            p.setPen(QPen(QColor("#F59E0B"), 2.0))
            p.drawRect(QRectF(pt.x() - 3.5, pt.y() - 3.5, 7.0, 7.0))
