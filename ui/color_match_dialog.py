"""Interactive Color Match, Capture One Pro Deep Grading & 19 Camera Film Simulation Studio for v-Lap V1.1.

Full Capture One Pro-style Right Grading Column:
- 19 Iconic Camera & Film Simulation Presets (XT4, XT30, DSCT1, C5050ZOOM, F30, SD1200IS,
  M MONOCHROM, X100V, XPRO3, ONESTEP2, XA2, T3, MJUI1, SQ6, MINI8, SLR690, FUNSAVER, AE1, PENEE3)
  + Save/Load Custom User Recipes
- Match Look AI (MKL 3D / Hybrid 3-Way / Deep IDT / Reinhard + Auto De-Log + Skin Guard)
- White Balance (Kelvin gradient bar + Tint gradient bar)
- Exposure (Exposure, Contrast, Brightness, Saturation)
- High Dynamic Range (Highlight, Shadow, White, Black)
- Levels (RGB / Red / Green / Blue channels)
- Curve (Interactive Draggable Spline Curve with RGB / Luma / R / G / B + live histogram)
- Color Editor (Basic 8 Color Swatches H/S/L + Skin Tone Smoothness / Amount / Uniformity)
- Color Balance (Interactive 3-Way Wheels: Shadow, Midtone, Highlight)
- Black & White (Enable + 6-Channel Color Sensitivity: Red, Yellow, Green, Cyan, Blue, Magenta)
- Clarity · Structure · Dehaze · Vignetting
- Refine (Sharpening, Noise Reduction, Film Grain Type/Impact/Granularity)
- Native Export & 1-Click Install to Lightroom (.xmp), Capture One (.costyle), Photoshop (.cube + .jsx),
  Premiere Pro 2022+, DaVinci Resolve 19+, Full-Res Photo, and Video (.mp4)!
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QImage, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.capture_one_grade import (
    BASIC_COLOR_BANDS,
    GRAIN_TYPES,
    CaptureOneGrade,
    apply_capture_one_full_image,
    apply_capture_one_full_image_float,
    load_all_recipes,
    save_custom_recipe,
)
from core.color_matcher import (
    ColorDNA,
    ColorMatchModel,
    ColorMatchParams,
    IMAGE_EXTENSIONS,
    analyze_color_dna,
    apply_delog_curve,
    bake_c1_grade_cube_lut,
    batch_match_and_render,
    install_lut_to_nles,
    load_reference_frame,
    render_graded_video,
)
from core.models import VideoAnalysisResult
from core.photo_color_export import (
    detect_installed_photo_apps,
    export_capture_one_style,
    export_lightroom_xmp,
    export_photoshop_jsx,
    install_presets_to_photo_apps,
    save_graded_photo,
)
from core.photo_io import PHOTO_FILE_DIALOG_FILTER, PhotoItem, apply_rotation_np, build_photo_item, load_photo_rgb_u8
from core.preset_library import (
    LUT_EXTS,
    LoadedCubeLUT,
    PresetEntry,
    apply_loaded_lut_float,
    create_library_folder,
    import_preset_files,
    list_library_folders,
    load_grade_from_entry,
    load_lut_file,
    save_grade_to_library_folder,
)
from core.video_io import probe_video_metadata
from ui.capture_one_widgets import C1Slider, CollapsibleSection, ColorWheelWidget, CurveEditorWidget
from ui.drop_utils import extract_dropped_payload, has_droppable_media
from ui.preset_library_panel import PresetLibraryPanel
from ui.progress_dialog import ProgressDialog
from ui.upscale_dialog import AIUpscaleArrayWorker, AIUpscaleDialog


def _np_rgb_to_pixmap(rgb: Optional[np.ndarray]) -> Optional[QPixmap]:
    if rgb is None or rgb.size == 0:
        return None
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, ch = arr.shape
    qimg = QImage(arr.data, w, h, w * ch, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class SplitCompareWidget(QWidget):
    """Interactive Zoomable & Pannable Before / After Split-Screen & Side-by-Side Color Preview Canvas.

    - Mouse Wheel / buttons: Smooth Zoom In / Out from Fit up to 800% (100% = true 1:1 pixel-peeping)
    - Drag orange divider handle: Wipe Before vs After
    - Drag away from divider (when zoomed) or Right/Middle-drag: Pan Before & After in 100% lockstep
    - Double-click: Instant toggle Fit <-> 100% pixel inspection
    - Supports comparing different resolutions (e.g. Original 1x vs AI Upscaled 2x/4x) aligned seamlessly!
    """

    zoom_changed = Signal(float, bool)  # (effective_zoom_ratio, is_fit_mode)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 340)
        self.setMouseTracking(True)
        self.setCursor(Qt.SplitHCursor)
        self._before_pm: Optional[QPixmap] = None
        self._after_pm: Optional[QPixmap] = None
        self._after_badge: str = "v-Lap GRADE"
        self._split: float = 0.5
        self._side_by_side: bool = False

        # Zoom & Pan state (pan stored in normalized image coordinates [-0.5..0.5])
        self._fit_mode: bool = True
        self._zoom: float = 1.0
        self._pan_u: float = 0.0
        self._pan_v: float = 0.0

        self._drag_mode: str = ""  # "" | "split" | "pan"
        self._last_pos: QPointF = QPointF()
        self._last_draw_rect: QRectF = QRectF()

    def set_images(
        self,
        before_rgb: Optional[np.ndarray],
        after_rgb: Optional[np.ndarray],
        after_badge: str = "v-Lap GRADE",
    ) -> None:
        old_size = self._ref_size()
        self._before_pm = _np_rgb_to_pixmap(before_rgb)
        self._after_pm = _np_rgb_to_pixmap(after_rgb)
        self._after_badge = after_badge
        new_size = self._ref_size()
        if old_size != new_size and self._fit_mode:
            self._pan_u = 0.0
            self._pan_v = 0.0
        self._emit_zoom()
        self.update()

    def set_side_by_side(self, enabled: bool) -> None:
        self._side_by_side = enabled
        self.setCursor(Qt.OpenHandCursor if (enabled and not self._fit_mode) else (Qt.ArrowCursor if enabled else Qt.SplitHCursor))
        self._emit_zoom()
        self.update()

    def _ref_size(self) -> tuple[int, int]:
        pm = self._after_pm or self._before_pm
        if pm is None or pm.isNull():
            return (0, 0)
        return (pm.width(), pm.height())

    def _fit_scale_for_rect(self, target: QRectF) -> float:
        rw, rh = self._ref_size()
        if rw <= 0 or rh <= 0 or target.width() <= 0 or target.height() <= 0:
            return 1.0
        return min(target.width() / float(rw), target.height() / float(rh))

    def _effective_scale(self, target: QRectF) -> float:
        return self._fit_scale_for_rect(target) if self._fit_mode else self._zoom

    def _active_panel_rect(self) -> QRectF:
        r = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        if self._side_by_side:
            return QRectF(r.left(), r.top(), max(10.0, r.width() / 2.0 - 4.0), r.height())
        return r

    def _clamp_pan(self) -> None:
        if self._fit_mode:
            self._pan_u = 0.0
            self._pan_v = 0.0
            return
        rw, rh = self._ref_size()
        if rw <= 0 or rh <= 0:
            return
        panel = self._active_panel_rect()
        sc = self._effective_scale(panel)
        vis_u = min(1.0, panel.width() / max(1.0, rw * sc))
        vis_v = min(1.0, panel.height() / max(1.0, rh * sc))
        max_u = max(0.0, (1.0 - vis_u) * 0.5)
        max_v = max(0.0, (1.0 - vis_v) * 0.5)
        self._pan_u = max(-max_u, min(max_u, self._pan_u))
        self._pan_v = max(-max_v, min(max_v, self._pan_v))

    def _emit_zoom(self) -> None:
        sc = self._effective_scale(self._active_panel_rect())
        self.zoom_changed.emit(sc, self._fit_mode)

    def zoom_fit(self) -> None:
        self._fit_mode = True
        self._pan_u = 0.0
        self._pan_v = 0.0
        self._emit_zoom()
        self.update()

    def set_zoom(self, factor: float) -> None:
        self._fit_mode = False
        self._zoom = max(0.15, min(8.0, float(factor)))
        self._clamp_pan()
        self._emit_zoom()
        self.update()

    def zoom_in(self) -> None:
        cur = self._effective_scale(self._active_panel_rect())
        self.set_zoom(cur * 1.25)

    def zoom_out(self) -> None:
        cur = self._effective_scale(self._active_panel_rect())
        self.set_zoom(cur / 1.25)

    def zoom_100(self) -> None:
        self.set_zoom(1.0)

    def zoom_200(self) -> None:
        self.set_zoom(2.0)

    def current_zoom_label(self) -> str:
        sc = self._effective_scale(self._active_panel_rect())
        pct = int(round(sc * 100))
        return f"Fit ({pct}%)" if self._fit_mode else f"{pct}%"

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._before_pm is None:
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self.zoom_in()
        elif delta < 0:
            self.zoom_out()
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._before_pm is None:
            return
        if self._fit_mode:
            self.zoom_100()
        else:
            self.zoom_fit()
        event.accept()

    def _split_line_x(self) -> float:
        r = self._last_draw_rect if not self._last_draw_rect.isEmpty() else self._active_panel_rect()
        return r.left() + r.width() * self._split

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._before_pm is None:
            return
        self._last_pos = event.position()
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._drag_mode = "pan"
            self.setCursor(Qt.ClosedHandCursor)
            return
        if event.button() == Qt.LeftButton:
            if self._side_by_side:
                if not self._fit_mode:
                    self._drag_mode = "pan"
                    self.setCursor(Qt.ClosedHandCursor)
            else:
                near_divider = abs(event.position().x() - self._split_line_x()) <= 20.0
                if self._fit_mode or near_divider:
                    self._drag_mode = "split"
                    self._update_split(event.position().x())
                else:
                    self._drag_mode = "pan"
                    self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode == "split" and not self._side_by_side:
            self._update_split(event.position().x())
            return
        if self._drag_mode == "pan":
            delta = event.position() - self._last_pos
            self._last_pos = event.position()
            rw, rh = self._ref_size()
            if rw > 0 and rh > 0:
                sc = self._effective_scale(self._active_panel_rect())
                self._pan_u -= delta.x() / max(1.0, rw * sc)
                self._pan_v -= delta.y() / max(1.0, rh * sc)
                self._clamp_pan()
                self.update()
            return
        # Update hover cursor feedback
        if not self._side_by_side and self._before_pm is not None:
            near_divider = abs(event.position().x() - self._split_line_x()) <= 20.0
            if self._fit_mode or near_divider:
                self.setCursor(Qt.SplitHCursor)
            else:
                self.setCursor(Qt.OpenHandCursor)

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._drag_mode = ""
        if self._side_by_side:
            self.setCursor(Qt.OpenHandCursor if not self._fit_mode else Qt.ArrowCursor)
        else:
            self.setCursor(Qt.SplitHCursor)

    def _update_split(self, x: float) -> None:
        r = self._last_draw_rect if not self._last_draw_rect.isEmpty() else self._active_panel_rect()
        self._split = max(0.02, min(0.98, (x - r.left()) / max(1.0, r.width())))
        self.update()

    def _compute_viewport_rects(self, target: QRectF) -> tuple[QRectF, tuple[float, float, float, float]]:
        """Compute (destination_rect_in_widget, normalized_uv_crop (u0, v0, u1, v1)) for any zoom/pan."""
        rw, rh = self._ref_size()
        sc = self._effective_scale(target)
        disp_w = rw * sc
        disp_h = rh * sc

        if disp_w <= target.width():
            dst_x = target.left() + (target.width() - disp_w) * 0.5
            dst_w = disp_w
            u0, u1 = 0.0, 1.0
        else:
            dst_x = target.left()
            dst_w = target.width()
            vis_u = target.width() / max(1.0, disp_w)
            cu = 0.5 + self._pan_u
            u0 = max(0.0, min(1.0 - vis_u, cu - vis_u * 0.5))
            u1 = u0 + vis_u

        if disp_h <= target.height():
            dst_y = target.top() + (target.height() - disp_h) * 0.5
            dst_h = disp_h
            v0, v1 = 0.0, 1.0
        else:
            dst_y = target.top()
            dst_h = target.height()
            vis_v = target.height() / max(1.0, disp_h)
            cv = 0.5 + self._pan_v
            v0 = max(0.0, min(1.0 - vis_v, cv - vis_v * 0.5))
            v1 = v0 + vis_v

        return QRectF(dst_x, dst_y, dst_w, dst_h), (u0, v0, u1, v1)

    @staticmethod
    def _draw_uv_crop(p: QPainter, pm: QPixmap, dst: QRectF, uv: tuple[float, float, float, float]) -> None:
        u0, v0, u1, v1 = uv
        pw, ph = float(pm.width()), float(pm.height())
        src = QRectF(u0 * pw, v0 * ph, max(1.0, (u1 - u0) * pw), max(1.0, (v1 - v0) * ph))
        p.drawPixmap(dst, pm, src)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        rect = self.rect()
        p.fillRect(rect, QColor("#090B0F"))
        p.setPen(QPen(QColor("#262C3A"), 1))
        p.drawRoundedRect(rect.adjusted(0, 0, -1, -1), 8, 8)

        if self._before_pm is None:
            p.setPen(QColor("#6B7280"))
            p.drawText(rect, Qt.AlignCenter, "Kéo thả Ảnh / Video nguồn vào đây (hoặc thả file mẫu vào cột trái) để chỉnh màu ngay")
            return

        after = self._after_pm or self._before_pm

        if self._side_by_side:
            half_w = rect.width() / 2.0 - 6.0
            r_left = QRectF(4.0, 4.0, max(10.0, half_w), max(10.0, rect.height() - 8.0))
            r_right = QRectF(half_w + 8.0, 4.0, max(10.0, half_w), max(10.0, rect.height() - 8.0))
            dst_l, uv = self._compute_viewport_rects(r_left)
            dst_r, _ = self._compute_viewport_rects(r_right)
            self._last_draw_rect = dst_l
            self._draw_uv_crop(p, self._before_pm, dst_l, uv)
            self._draw_uv_crop(p, after, dst_r, uv)
            self._draw_label(p, int(r_left.left()) + 10, int(r_left.top()) + 10, "GỐC (BEFORE)", "#111827")
            self._draw_label(p, int(r_right.left()) + 10, int(r_right.top()) + 10, self._after_badge, "#059669")
            return

        panel = self._active_panel_rect()
        draw_rect, uv = self._compute_viewport_rects(panel)
        self._last_draw_rect = draw_rect
        split_x = draw_rect.left() + draw_rect.width() * self._split

        p.save()
        p.setClipRect(QRectF(draw_rect.left(), draw_rect.top(), max(0.0, split_x - draw_rect.left()), draw_rect.height()))
        self._draw_uv_crop(p, self._before_pm, draw_rect, uv)
        p.restore()

        p.save()
        p.setClipRect(QRectF(split_x, draw_rect.top(), max(0.0, draw_rect.right() - split_x + 1.0), draw_rect.height()))
        self._draw_uv_crop(p, after, draw_rect, uv)
        p.restore()

        ix = int(round(split_x))
        p.setPen(QPen(QColor("#F59E0B"), 2))
        p.drawLine(ix, int(draw_rect.top()), ix, int(draw_rect.bottom()))
        cy = int(draw_rect.center().y())
        p.setBrush(QColor("#D97706"))
        p.setPen(QPen(QColor("#FFFFFF"), 1.5))
        p.drawEllipse(QPoint(ix, cy), 12, 12)
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.drawText(QRect(ix - 12, cy - 10, 24, 20), Qt.AlignCenter, "⇄")

        self._draw_label(p, int(draw_rect.left()) + 10, int(draw_rect.top()) + 10, "GỐC", "#111827")
        lbl_w = p.fontMetrics().horizontalAdvance(self._after_badge) + 18
        self._draw_label(p, max(int(draw_rect.left()) + 70, int(draw_rect.right()) - lbl_w - 8), int(draw_rect.top()) + 10, self._after_badge, "#059669")

    @staticmethod
    def _draw_label(p: QPainter, x: int, y: int, txt: str, bg: str) -> None:
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        w = p.fontMetrics().horizontalAdvance(txt) + 14
        r = QRect(x, y, w, 20)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(bg))
        p.drawRoundedRect(r, 4, 4)
        p.setPen(QColor("#F9FAFB"))
        p.drawText(r, Qt.AlignCenter, txt)


class RGBScopeWidget(QWidget):
    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self._title = title
        self.setFixedHeight(74)
        self._hists: Optional[List[np.ndarray]] = None

    def set_frame(self, rgb: Optional[np.ndarray]) -> None:
        if rgb is None or rgb.size == 0:
            self._hists = None
        else:
            self._hists = []
            for ch in range(3):
                h, _ = np.histogram(rgb[:, :, ch], bins=64, range=(0, 256))
                self._hists.append(h.astype(np.float32) / max(1.0, float(h.max())))
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect()
        p.fillRect(r, QColor("#0B0D12"))
        p.setPen(QPen(QColor("#232834"), 1))
        p.drawRoundedRect(r.adjusted(0, 0, -1, -1), 5, 5)
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.setPen(QColor("#9CA3AF"))
        p.drawText(QRect(8, 3, r.width() - 16, 15), Qt.AlignLeft, self._title)
        if not self._hists:
            return
        colors = [QColor(239, 68, 68, 175), QColor(34, 197, 94, 175), QColor(59, 130, 246, 185)]
        plot_top = 18
        plot_h = r.height() - plot_top - 4
        plot_w = r.width() - 12
        for h_arr, col in zip(self._hists, colors):
            path = QPainterPath()
            n = len(h_arr)
            for i, val in enumerate(h_arr):
                x = 6.0 + (i / max(1, n - 1)) * plot_w
                y = plot_top + plot_h * (1.0 - float(val))
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            p.setPen(QPen(col, 1.5))
            p.drawPath(path)


class PaletteBar(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(30)
        self._palette: List[tuple] = []

    def set_palette(self, palette: List[tuple]) -> None:
        self._palette = list(palette)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect()
        if not self._palette:
            p.fillRect(r, QColor("#11141B"))
            return
        n = len(self._palette)
        w = r.width() / max(1, n)
        for idx, (hex_col, _ratio) in enumerate(self._palette):
            box = QRect(int(idx * w) + 1, 2, int(w) - 2, r.height() - 4)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(hex_col))
            p.drawRoundedRect(box, 4, 4)
            p.setFont(QFont("Segoe UI", 7, QFont.Bold))
            c = QColor(hex_col)
            lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
            p.setPen(QColor("#0F172A") if lum > 145 else QColor("#F8FAFC"))
            p.drawText(box, Qt.AlignCenter, hex_col)


class _SingleRenderWorker(QThread):
    done = Signal(bool, str)

    def __init__(
        self,
        item: VideoAnalysisResult,
        model: Optional[ColorMatchModel],
        params: ColorMatchParams,
        c1_grade: CaptureOneGrade,
        out_mp4: Path,
        ffmpeg: Optional[str],
        custom_lut: Optional[LoadedCubeLUT] = None,
        custom_lut_strength: float = 1.0,
    ) -> None:
        super().__init__()
        self.item = item
        self.model = model
        self.params = params
        self.c1_grade = c1_grade
        self.out_mp4 = out_mp4
        self.ffmpeg = ffmpeg
        self.custom_lut = custom_lut
        self.custom_lut_strength = custom_lut_strength

    def run(self) -> None:
        tmp_cube = Path(tempfile.gettempdir()) / f"vlap_single_{self.item.file_path.stem}.cube"
        try:
            if self.model is not None:
                self.model.bake_cube_lut(
                    tmp_cube,
                    size=33,
                    params=self.params,
                    c1_grade=self.c1_grade,
                    custom_lut=self.custom_lut,
                    custom_lut_strength=self.custom_lut_strength,
                )
            else:
                bake_c1_grade_cube_lut(
                    self.c1_grade,
                    tmp_cube,
                    src_profile=self.item.metadata.camera_profile,
                    auto_delog=self.params.auto_delog,
                    size=33,
                    custom_lut=self.custom_lut,
                    custom_lut_strength=self.custom_lut_strength,
                )
            ok, msg = render_graded_video(self.item, tmp_cube, self.out_mp4, respect_trim=True, ffmpeg_path=self.ffmpeg)
            self.done.emit(ok, msg)
        finally:
            try:
                tmp_cube.unlink(missing_ok=True)
            except Exception:
                pass


class _BatchRenderWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(int, list)

    def __init__(
        self,
        clips: List[VideoAnalysisResult],
        ref_rgb: Optional[np.ndarray],
        params: ColorMatchParams,
        c1_grade: CaptureOneGrade,
        out_dir: Path,
        ffmpeg: Optional[str],
        custom_lut: Optional[LoadedCubeLUT] = None,
        custom_lut_strength: float = 1.0,
    ) -> None:
        super().__init__()
        self.clips = clips
        self.ref_rgb = ref_rgb
        self.params = params
        self.c1_grade = c1_grade
        self.out_dir = out_dir
        self.ffmpeg = ffmpeg
        self.custom_lut = custom_lut
        self.custom_lut_strength = custom_lut_strength

    def run(self) -> None:
        ok_n, errs = batch_match_and_render(
            self.clips,
            self.ref_rgb,
            self.params,
            self.out_dir,
            export_luts_alongside=True,
            ffmpeg_path=self.ffmpeg,
            progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
            c1_grade=self.c1_grade,
            custom_lut=self.custom_lut,
            custom_lut_strength=self.custom_lut_strength,
        )
        self.done.emit(ok_n, errs)


class ColorMatchStudioDialog(QDialog):
    """v-Lap V1.1 Capture One Pro Deep Grading, 19 Camera Film Simulations & AI Color Match Studio."""

    def __init__(
        self,
        clips: Sequence[VideoAnalysisResult],
        initial_clip: Optional[VideoAnalysisResult] = None,
        ffmpeg_path: Optional[str] = None,
        ffprobe_path: Optional[str] = None,
        default_dir: Optional[Path] = None,
        photo_items: Optional[Sequence[PhotoItem]] = None,
        initial_photo: Optional[PhotoItem] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("v-Lap V1.1 — 🎨 Capture One Grading · 19 Film Camera Recipes · AI Fake Màu Studio")
        self.resize(1460, 890)

        self.clips: List[VideoAnalysisResult] = list(clips)
        self.photo_items: List[PhotoItem] = list(photo_items or [])
        self.ffmpeg_path = ffmpeg_path
        self.ffprobe_path = ffprobe_path
        self.default_dir = default_dir or Path.home()
        self.photo_apps = detect_installed_photo_apps()
        self.recipes: Dict[str, CaptureOneGrade] = load_all_recipes()

        self.ref_path: Optional[Path] = None
        self.ref_duration: float = 0.0
        self.ref_rgb: Optional[np.ndarray] = None
        self.ref_dna: Optional[ColorDNA] = None

        self.src_clip: Optional[VideoAnalysisResult] = initial_clip or (self.clips[0] if self.clips else None)
        self.src_photo_item: Optional[PhotoItem] = initial_photo
        self.src_photo_path: Optional[Path] = initial_photo.file_path if initial_photo else None
        self.src_photo_rotation: int = initial_photo.rotation_deg if initial_photo else 0
        self.src_rgb: Optional[np.ndarray] = None
        self.matched_rgb: Optional[np.ndarray] = None
        self._upscaled_preview_rgb: Optional[np.ndarray] = None
        self._upscaled_scale_tag: str = ""
        self.model: Optional[ColorMatchModel] = None
        self.params = ColorMatchParams()
        self.c1_grade = CaptureOneGrade()
        self.custom_lut: Optional[LoadedCubeLUT] = None
        self.custom_lut_strength: float = 1.0
        self._active_levels_ch = "RGB"
        self._active_ce_band = "Red"
        self._suppress = False
        self._worker = None

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(30)
        self._preview_timer.timeout.connect(self._recompute_preview)

        self.setAcceptDrops(True)
        self._build_ui()
        if initial_photo is not None:
            self._load_photo_item(initial_photo)
        elif self.src_clip is not None:
            idx = self.clips.index(self.src_clip) if self.src_clip in self.clips else 0
            self.combo_src.setCurrentIndex(idx)
            self._load_source_frame(0.5)

    def _schedule_preview(self) -> None:
        if not self._suppress:
            self._preview_timer.start()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # ==================== LEFT COLUMN: PRESET & LUT LIBRARY + REFERENCE COLOR DNA ====================
        left = QFrame()
        left.setObjectName("SidebarFrame")
        left.setFixedWidth(310)
        l_outer = QVBoxLayout(left)
        l_outer.setContentsMargins(6, 6, 6, 6)
        l_outer.setSpacing(4)

        left_tabs = QTabWidget()

        # Tab 1: Personal Preset & LUT Folder Collection (.xmp / .cube / .3dl / .costyle / 19 Films)
        self.preset_library = PresetLibraryPanel()
        self.preset_library.grade_selected.connect(self._on_library_grade_selected)
        self.preset_library.lut_selected.connect(self._on_library_lut_selected)
        self.preset_library.lut_strength_changed.connect(self._on_library_lut_strength)
        left_tabs.addTab(self.preset_library, "🗂 Bộ Sưu Tập LUT/Preset")

        # Tab 2: Reference Photo / Video (AI Fake Màu) + Palette + RGB Scopes
        ref_tab = QWidget()
        l_lay = QVBoxLayout(ref_tab)
        l_lay.setContentsMargins(6, 6, 6, 6)
        l_lay.setSpacing(6)

        lbl_r = QLabel("MÀU MẪU (FAKE MÀU AI TỪ ẢNH/VIDEO)")
        lbl_r.setObjectName("SectionTitle")
        l_lay.addWidget(lbl_r)

        btn_pick_ref = QPushButton("🖼 Chọn Ảnh / Video Mẫu Màu...")
        btn_pick_ref.setObjectName("PrimaryBtn")
        btn_pick_ref.clicked.connect(self._choose_reference_file)
        l_lay.addWidget(btn_pick_ref)

        ref_act = QHBoxLayout()
        btn_use_clip_ref = QPushButton("🎬 Lấy clip A-Cam")
        btn_use_clip_ref.clicked.connect(self._use_current_clip_as_ref)
        btn_clear_ref = QPushButton("✕ Xóa mẫu")
        btn_clear_ref.clicked.connect(self._clear_reference)
        ref_act.addWidget(btn_use_clip_ref, 1)
        ref_act.addWidget(btn_clear_ref)
        l_lay.addLayout(ref_act)

        self.lbl_ref_preview = QLabel("Chế độ Film / LUT cá nhân độc lập\n(hoặc chọn Ảnh/Video mẫu để Fake Màu)")
        self.lbl_ref_preview.setAlignment(Qt.AlignCenter)
        self.lbl_ref_preview.setWordWrap(True)
        self.lbl_ref_preview.setFixedHeight(140)
        self.lbl_ref_preview.setStyleSheet("background:#090B0F; border:1px solid #262C3A; border-radius:6px; color:#6B7280; font-size:11px;")
        l_lay.addWidget(self.lbl_ref_preview)

        ref_sc_row = QHBoxLayout()
        self.lbl_ref_ts = QLabel("Mốc mẫu: —")
        self.lbl_ref_ts.setStyleSheet("color:#9CA3AF; font-size:10px;")
        self.slider_ref_ts = QSlider(Qt.Horizontal)
        self.slider_ref_ts.setRange(0, 100)
        self.slider_ref_ts.setValue(30)
        self.slider_ref_ts.setEnabled(False)
        self.slider_ref_ts.sliderReleased.connect(self._reload_ref_video_frame)
        ref_sc_row.addWidget(self.lbl_ref_ts)
        ref_sc_row.addWidget(self.slider_ref_ts, 1)
        l_lay.addLayout(ref_sc_row)

        lbl_pal = QLabel("BẢNG MÀU CHỦ ĐẠO (COLOR PALETTE)")
        lbl_pal.setObjectName("SectionTitle")
        l_lay.addWidget(lbl_pal)

        self.palette_bar = PaletteBar()
        l_lay.addWidget(self.palette_bar)

        self.lbl_dna = QLabel("Chưa nạp ảnh mẫu — bạn có thể chọn Preset / LUT cá nhân hoặc 19 công thức film ở tab Bộ Sưu Tập!")
        self.lbl_dna.setWordWrap(True)
        self.lbl_dna.setStyleSheet("background:#11141B; border:1px solid #232834; border-radius:6px; padding:7px; color:#D1D5DB; font-size:11px;")
        l_lay.addWidget(self.lbl_dna)

        self.scope_ref = RGBScopeWidget("RGB SCOPE — MÀU MẪU (REFERENCE)")
        l_lay.addWidget(self.scope_ref)

        self.scope_out = RGBScopeWidget("RGB SCOPE — SAU CHỈNH MÀU (OUTPUT)")
        l_lay.addWidget(self.scope_out)

        l_lay.addStretch()
        left_tabs.addTab(ref_tab, "🎨 Màu Mẫu AI & Scope")
        self.left_panel = left
        self.left_tabs = left_tabs
        l_outer.addWidget(left_tabs, 1)
        root.addWidget(left)

        # ==================== CENTER COLUMN: LIVE BEFORE / AFTER CANVAS ====================
        center = QVBoxLayout()
        center.setSpacing(8)

        src_bar = QHBoxLayout()
        src_bar.addWidget(QLabel("Source:"))
        self.combo_src = QComboBox()
        for c in self.clips:
            self.combo_src.addItem(f"🎬 {c.filename}  [{c.metadata.camera_profile.short_badge}]", ("video", c))
        for ph in self.photo_items:
            self.combo_src.addItem(f"🖼 {ph.filename}  [{ph.format_ext}]", ("photo", ph))
        self.combo_src.currentIndexChanged.connect(self._on_src_changed)
        src_bar.addWidget(self.combo_src, 1)

        btn_pick_src_photo = QPushButton("🖼 Mở Ảnh nguồn...")
        btn_pick_src_photo.clicked.connect(self._choose_source_photo)
        src_bar.addWidget(btn_pick_src_photo)

        self.chk_sbs = QCheckBox("2 khung")
        self.chk_sbs.stateChanged.connect(lambda: self.canvas.set_side_by_side(self.chk_sbs.isChecked()))
        src_bar.addWidget(self.chk_sbs)
        center.addLayout(src_bar)

        # Zoom In/Out + 90-Degree Rotation + AI Upscale Quick Inspection Bar
        view_bar = QFrame()
        view_bar.setStyleSheet("background:#151820; border:1px solid #232834; border-radius:6px;")
        vb_lay = QHBoxLayout(view_bar)
        vb_lay.setContentsMargins(8, 4, 8, 4)
        vb_lay.setSpacing(5)

        lbl_z = QLabel("🔍 Zoom:")
        lbl_z.setStyleSheet("color:#9CA3AF; font-size:11px; font-weight:600; border:none;")
        vb_lay.addWidget(lbl_z)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setFixedSize(26, 24)
        self.btn_zoom_out.setToolTip("Thu nhỏ (Cuộn chuột xuống)")
        self.btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_out())

        self.btn_zoom_fit = QPushButton("Fit")
        self.btn_zoom_fit.setFixedHeight(24)
        self.btn_zoom_fit.setToolTip("Vừa khung (Double-click)")
        self.btn_zoom_fit.clicked.connect(lambda: self.canvas.zoom_fit())

        self.btn_zoom_100 = QPushButton("100%")
        self.btn_zoom_100.setFixedHeight(24)
        self.btn_zoom_100.setToolTip("Xem sắc nét 1:1 pixel (Double-click)")
        self.btn_zoom_100.clicked.connect(lambda: self.canvas.zoom_100())

        self.btn_zoom_200 = QPushButton("200%")
        self.btn_zoom_200.setFixedHeight(24)
        self.btn_zoom_200.setToolTip("Soi chi tiết 200% sau khi chỉnh màu / AI Upscale")
        self.btn_zoom_200.clicked.connect(lambda: self.canvas.zoom_200())

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedSize(26, 24)
        self.btn_zoom_in.setToolTip("Phóng to (Cuộn chuột lên)")
        self.btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_in())

        self.lbl_zoom_pct = QLabel("Fit")
        self.lbl_zoom_pct.setStyleSheet("color:#38BDF8; font-size:11px; font-weight:700; min-width:58px; border:none;")

        for bw in (self.btn_zoom_out, self.btn_zoom_fit, self.btn_zoom_100, self.btn_zoom_200, self.btn_zoom_in, self.lbl_zoom_pct):
            vb_lay.addWidget(bw)

        vb_lay.addSpacing(8)
        self.btn_rot_l = QPushButton("↺ -90°")
        self.btn_rot_l.setFixedHeight(24)
        self.btn_rot_l.setToolTip("Xoay ảnh ngược chiều kim đồng hồ 90°")
        self.btn_rot_l.clicked.connect(lambda: self._rotate_source(-90))

        self.btn_rot_r = QPushButton("↻ +90°")
        self.btn_rot_r.setFixedHeight(24)
        self.btn_rot_r.setToolTip("Xoay ảnh cùng chiều kim đồng hồ 90°")
        self.btn_rot_r.clicked.connect(lambda: self._rotate_source(90))

        self.btn_rot_180 = QPushButton("⇅ 180°")
        self.btn_rot_180.setFixedHeight(24)
        self.btn_rot_180.setToolTip("Lật xoay ảnh 180°")
        self.btn_rot_180.clicked.connect(lambda: self._rotate_source(180))

        vb_lay.addWidget(self.btn_rot_l)
        vb_lay.addWidget(self.btn_rot_r)
        vb_lay.addWidget(self.btn_rot_180)
        vb_lay.addStretch()

        self.btn_upscale_top = QPushButton("✨ AI Upscale 2x / 4x")
        self.btn_upscale_top.setFixedHeight(24)
        self.btn_upscale_top.setStyleSheet("background:#7C3AED; border:1px solid #A78BFA; color:#FFFFFF; font-size:11px; font-weight:700; padding:0 10px;")
        self.btn_upscale_top.setToolTip("Nâng độ phân giải ảnh lên 2x hoặc 4x bằng Local AI Real-ESRGAN (GPU CUDA)")
        self.btn_upscale_top.clicked.connect(self._ai_upscale_current_photo)
        vb_lay.addWidget(self.btn_upscale_top)
        center.addWidget(view_bar)

        self.canvas = SplitCompareWidget()
        self.canvas.zoom_changed.connect(lambda _sc, _fit: self.lbl_zoom_pct.setText(self.canvas.current_zoom_label()))
        center.addWidget(self.canvas, 1)

        sc_row = QHBoxLayout()
        sc_row.addWidget(QLabel("Tua khung hình xem thử:"))
        self.slider_src_ts = QSlider(Qt.Horizontal)
        self.slider_src_ts.setRange(0, 100)
        self.slider_src_ts.setValue(50)
        self.slider_src_ts.sliderReleased.connect(lambda: self._load_source_frame(self.slider_src_ts.value() / 100.0))
        self.lbl_src_prof = QLabel("—")
        self.lbl_src_prof.setStyleSheet("color:#F59E0B; font-weight:700; font-size:11px;")
        sc_row.addWidget(self.slider_src_ts, 1)
        sc_row.addWidget(self.lbl_src_prof)
        center.addLayout(sc_row)

        root.addLayout(center, 1)

        # ==================== RIGHT COLUMN: FULL CAPTURE ONE PRO + 19 FILM RECIPES ====================
        right = QFrame()
        right.setObjectName("InspectorFrame")
        right.setFixedWidth(415)
        r_outer = QVBoxLayout(right)
        r_outer.setContentsMargins(8, 8, 8, 8)
        r_outer.setSpacing(6)

        # --- Top Bar: 19 Camera / Film Simulation Presets + Save Recipe ---
        film_box = QFrame()
        film_box.setStyleSheet("background:#1B1F2A; border:1px solid #B45309; border-radius:6px;")
        fb_lay = QVBoxLayout(film_box)
        fb_lay.setContentsMargins(8, 6, 8, 6)
        fb_lay.setSpacing(5)

        fb_top = QHBoxLayout()
        lbl_f = QLabel("🎞 GIẢ LẬP MÀU FILM MÁY ẢNH (19 DÒNG MÁY)")
        lbl_f.setStyleSheet("color:#FBBF24; font-size:11px; font-weight:700; border:none;")
        btn_save_rec = QPushButton("💾 Lưu công thức")
        btn_save_rec.setFixedHeight(22)
        btn_save_rec.setStyleSheet("font-size:10px; padding:1px 7px;")
        btn_save_rec.clicked.connect(self._save_user_recipe)
        btn_rst_all = QPushButton("↺ Reset tất cả")
        btn_rst_all.setFixedHeight(22)
        btn_rst_all.setStyleSheet("font-size:10px; padding:1px 7px;")
        btn_rst_all.clicked.connect(self._reset_all_grade)
        fb_top.addWidget(lbl_f)
        fb_top.addStretch()
        fb_top.addWidget(btn_save_rec)
        fb_top.addWidget(btn_rst_all)
        fb_lay.addLayout(fb_top)

        self.combo_film = QComboBox()
        self._populate_film_combo()
        self.combo_film.currentTextChanged.connect(self._on_film_preset_selected)
        fb_lay.addWidget(self.combo_film)
        r_outer.addWidget(film_box)

        # --- Scrollable Capture One Pro Tool Stack ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        r_body = QWidget()
        r_lay = QVBoxLayout(r_body)
        r_lay.setContentsMargins(1, 2, 4, 8)
        r_lay.setSpacing(6)
        scroll.setWidget(r_body)
        r_outer.addWidget(scroll, 1)

        # 0. Match Look AI (when reference is loaded)
        sec_ai = CollapsibleSection("Match Look (AI Fake Màu theo ảnh mẫu)", expanded=True)
        sec_ai.reset_clicked.connect(self._reset_match_sliders)
        self.combo_algo = QComboBox()
        self.combo_algo.addItem("MKL 3D Optimal Match (Khuyên dùng)", "mkl")
        self.combo_algo.addItem("Hybrid 3-Way Wheels + Split-Tone", "hybrid")
        self.combo_algo.addItem("Deep 3D IDT Clone (Sát mẫu 95%)", "idt")
        self.combo_algo.addItem("Reinhard Tự nhiên (A/B Cam)", "reinhard")
        self.combo_algo.currentIndexChanged.connect(self._schedule_preview)
        sec_ai.body_lay.addWidget(self.combo_algo)

        self.chk_delog = QCheckBox("Auto De-Log source (S-Log3 / C-Log / D-Log / HLG)")
        self.chk_delog.setChecked(True)
        self.chk_delog.stateChanged.connect(self._refit_model)
        sec_ai.body_lay.addWidget(self.chk_delog)

        self.sl_strength = C1Slider("Strength", 0, 100, 85, suffix="%")
        self.sl_luma_m = C1Slider("Luma Match", 0, 100, 75, suffix="%")
        self.sl_color_m = C1Slider("Color Match", 0, 100, 90, suffix="%")
        self.sl_skin_guard = C1Slider("Skin Guard", 0, 100, 55, suffix="%")
        for s in (self.sl_strength, self.sl_luma_m, self.sl_color_m, self.sl_skin_guard):
            s.value_changed.connect(lambda _v: self._schedule_preview())
            sec_ai.body_lay.addWidget(s)
        r_lay.addWidget(sec_ai)

        # 1. White Balance (Kelvin + Tint with authentic color gradient grooves!)
        sec_wb = CollapsibleSection("White Balance", expanded=True)
        sec_wb.reset_clicked.connect(lambda: (self.sl_kelvin.set_value(5500, False), self.sl_tint.set_value(0, False)))
        kelvin_qss = "QSlider::groove:horizontal { height:4px; border-radius:2px; background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3B82F6, stop:0.5 #9CA3AF, stop:1 #EAB308); }"
        tint_qss = "QSlider::groove:horizontal { height:4px; border-radius:2px; background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #22C55E, stop:0.5 #9CA3AF, stop:1 #EC4899); }"
        self.sl_kelvin = C1Slider("Kelvin", 2000, 12000, 5500, suffix="K", groove_qss=kelvin_qss)
        self.sl_tint = C1Slider("Tint", -50, 50, 0, scale=2.0, decimals=1, groove_qss=tint_qss)
        for s in (self.sl_kelvin, self.sl_tint):
            s.value_changed.connect(lambda _v: self._sync_grade_and_preview())
            sec_wb.body_lay.addWidget(s)
        r_lay.addWidget(sec_wb)

        # 2. Exposure (Exposure, Contrast, Brightness, Saturation)
        sec_exp = CollapsibleSection("Exposure", expanded=True)
        sec_exp.reset_clicked.connect(self._reset_exposure)
        self.sl_exp = C1Slider("Exposure", -4.0, 4.0, 0.0, scale=20.0, decimals=2)
        self.sl_contrast = C1Slider("Contrast", -50, 50, 0)
        self.sl_bright = C1Slider("Brightness", -50, 50, 0)
        self.sl_sat = C1Slider("Saturation", -100, 100, 0)
        for s in (self.sl_exp, self.sl_contrast, self.sl_bright, self.sl_sat):
            s.value_changed.connect(lambda _v: self._sync_grade_and_preview())
            sec_exp.body_lay.addWidget(s)
        r_lay.addWidget(sec_exp)

        # 3. High Dynamic Range (Highlight, Shadow, White, Black)
        sec_hdr = CollapsibleSection("High Dynamic Range", expanded=True)
        sec_hdr.reset_clicked.connect(self._reset_hdr)
        self.sl_hdr_hi = C1Slider("Highlight", -100, 100, 0)
        self.sl_hdr_sh = C1Slider("Shadow", -100, 100, 0)
        self.sl_hdr_wh = C1Slider("White", -100, 100, 0)
        self.sl_hdr_bl = C1Slider("Black", -100, 100, 0)
        for s in (self.sl_hdr_hi, self.sl_hdr_sh, self.sl_hdr_wh, self.sl_hdr_bl):
            s.value_changed.connect(lambda _v: self._sync_grade_and_preview())
            sec_hdr.body_lay.addWidget(s)
        r_lay.addWidget(sec_hdr)

        # 4. Levels (RGB / Red / Green / Blue)
        sec_lv = CollapsibleSection("Levels", expanded=False)
        sec_lv.reset_clicked.connect(self._reset_levels)
        lv_tab_row = QHBoxLayout()
        self._lv_btns: Dict[str, QPushButton] = {}
        for ch in ("RGB", "Red", "Green", "Blue"):
            b = QPushButton(ch)
            b.setFixedHeight(22)
            b.clicked.connect(lambda _=False, c=ch: self._select_levels_ch(c))
            self._lv_btns[ch] = b
            lv_tab_row.addWidget(b)
        sec_lv.body_lay.addLayout(lv_tab_row)
        self.sl_lv_bin = C1Slider("Black In", 0, 240, 0)
        self.sl_lv_mid = C1Slider("Midtone", -1.0, 1.0, 0.0, scale=50.0, decimals=2)
        self.sl_lv_win = C1Slider("White In", 15, 255, 255)
        self.sl_lv_bout = C1Slider("Black Out", 0, 200, 0)
        self.sl_lv_wout = C1Slider("White Out", 55, 255, 255)
        for s in (self.sl_lv_bin, self.sl_lv_mid, self.sl_lv_win, self.sl_lv_bout, self.sl_lv_wout):
            s.value_changed.connect(lambda _v: self._on_levels_slider_changed())
            sec_lv.body_lay.addWidget(s)
        r_lay.addWidget(sec_lv)
        self._select_levels_ch("RGB")

        # 5. Curve (Interactive RGB / Luma / R / G / B Spline Curve)
        sec_cv = CollapsibleSection("Curve", expanded=False)
        sec_cv.reset_clicked.connect(self._reset_curves)
        self.curve_editor = CurveEditorWidget()
        self.curve_editor.curve_changed.connect(self._on_curve_edited)
        sec_cv.body_lay.addWidget(self.curve_editor)
        r_lay.addWidget(sec_cv)

        # 6. Color Editor (Basic 8 Swatches + Skin Tone Amount & Uniformity!)
        sec_ce = CollapsibleSection("Color Editor (Basic · Skin Tone)", expanded=False)
        sec_ce.reset_clicked.connect(self._reset_color_editor)
        ce_tabs = QTabWidget()
        ce_tabs.setMaximumHeight(235)

        # Basic tab
        w_basic = QWidget()
        wb_lay = QVBoxLayout(w_basic)
        wb_lay.setContentsMargins(4, 6, 4, 4)
        wb_lay.setSpacing(6)
        sw_row = QHBoxLayout()
        sw_row.setSpacing(4)
        self._ce_swatch_btns: Dict[str, QPushButton] = {}
        for name, vi_lbl, _h, hex_c in BASIC_COLOR_BANDS:
            sb = QPushButton("")
            sb.setFixedSize(26, 22)
            sb.setToolTip(f"{name} ({vi_lbl})")
            sb.clicked.connect(lambda _=False, bn=name: self._select_ce_band(bn))
            self._ce_swatch_btns[name] = sb
            sw_row.addWidget(sb)
        sw_row.addStretch()
        wb_lay.addLayout(sw_row)

        self.lbl_ce_band = QLabel("Kênh màu: Red (Đỏ)")
        self.lbl_ce_band.setStyleSheet("color:#F59E0B; font-size:11px; font-weight:600;")
        wb_lay.addWidget(self.lbl_ce_band)

        self.sl_ce_h = C1Slider("Hue", -30, 30, 0, scale=2.0, decimals=1)
        self.sl_ce_s = C1Slider("Saturation", -100, 100, 0)
        self.sl_ce_l = C1Slider("Lightness", -100, 100, 0)
        for s in (self.sl_ce_h, self.sl_ce_s, self.sl_ce_l):
            s.value_changed.connect(lambda _v: self._on_ce_basic_changed())
            wb_lay.addWidget(s)
        wb_lay.addStretch()
        ce_tabs.addTab(w_basic, "Basic (8 Màu)")

        # Skin Tone tab (matching Capture One screenshot #5!)
        w_skin = QWidget()
        ws_lay = QVBoxLayout(w_skin)
        ws_lay.setContentsMargins(4, 4, 4, 4)
        ws_lay.setSpacing(4)
        self.sl_sk_smooth = C1Slider("Smoothness", 0, 100, 25)
        self.sl_sk_h = C1Slider("Amt Hue", -30, 30, 0, scale=2.0, decimals=1)
        self.sl_sk_s = C1Slider("Amt Sat", -100, 100, 0)
        self.sl_sk_l = C1Slider("Amt Light", -100, 100, 0)
        self.sl_sk_uh = C1Slider("Uniform Hue", 0, 100, 0)
        self.sl_sk_us = C1Slider("Uniform Sat", 0, 100, 0)
        self.sl_sk_ul = C1Slider("Uniform Lgt", 0, 100, 0)
        for s in (self.sl_sk_smooth, self.sl_sk_h, self.sl_sk_s, self.sl_sk_l, self.sl_sk_uh, self.sl_sk_us, self.sl_sk_ul):
            s.value_changed.connect(lambda _v: self._sync_grade_and_preview())
            ws_lay.addWidget(s)
        ce_tabs.addTab(w_skin, "Skin Tone")

        sec_ce.body_lay.addWidget(ce_tabs)
        r_lay.addWidget(sec_ce)
        self._select_ce_band("Red")

        # 7. Color Balance (3-Way Interactive Color Wheels — matching Capture One screenshot #3!)
        sec_cb = CollapsibleSection("Color Balance (3-Way Wheels)", expanded=False)
        sec_cb.reset_clicked.connect(self._reset_color_balance)
        wheels_row = QHBoxLayout()
        wheels_row.setSpacing(4)
        self.wh_shadow = ColorWheelWidget("Shadow", 88)
        self.wh_mid = ColorWheelWidget("Midtone", 88)
        self.wh_high = ColorWheelWidget("Highlight", 88)
        for wh in (self.wh_shadow, self.wh_mid, self.wh_high):
            wh.changed.connect(lambda _h, _s, _l: self._sync_grade_and_preview())
            wheels_row.addWidget(wh)
        sec_cb.body_lay.addLayout(wheels_row)
        r_lay.addWidget(sec_cb)

        # 8. Black & White (Enable + 6-Channel Color Sensitivity — matching Capture One screenshot #3!)
        sec_bw = CollapsibleSection("Black & White (M Monochrom / B&W)", expanded=False)
        sec_bw.reset_clicked.connect(self._reset_bw)
        self.chk_bw = QCheckBox("Enable Black & White")
        self.chk_bw.stateChanged.connect(lambda: self._sync_grade_and_preview())
        sec_bw.body_lay.addWidget(self.chk_bw)
        self.sl_bw_r = C1Slider("Red", -100, 100, 0)
        self.sl_bw_y = C1Slider("Yellow", -100, 100, 0)
        self.sl_bw_g = C1Slider("Green", -100, 100, 0)
        self.sl_bw_c = C1Slider("Cyan", -100, 100, 0)
        self.sl_bw_b = C1Slider("Blue", -100, 100, 0)
        self.sl_bw_m = C1Slider("Magenta", -100, 100, 0)
        for s in (self.sl_bw_r, self.sl_bw_y, self.sl_bw_g, self.sl_bw_c, self.sl_bw_b, self.sl_bw_m):
            s.value_changed.connect(lambda _v: self._sync_grade_and_preview())
            sec_bw.body_lay.addWidget(s)
        r_lay.addWidget(sec_bw)

        # 9. Clarity, Dehaze & Vignetting (matching Capture One screenshot #4!)
        sec_cl = CollapsibleSection("Clarity · Dehaze · Vignetting", expanded=False)
        sec_cl.reset_clicked.connect(self._reset_clarity)
        self.combo_clarity_m = QComboBox()
        self.combo_clarity_m.addItems(["Natural", "Punch", "Neutral", "Classic"])
        self.combo_clarity_m.currentIndexChanged.connect(lambda: self._sync_grade_and_preview())
        sec_cl.body_lay.addWidget(self.combo_clarity_m)
        self.sl_clarity = C1Slider("Clarity", -100, 100, 0)
        self.sl_struct = C1Slider("Structure", -100, 100, 0)
        self.sl_dehaze = C1Slider("Dehaze", -100, 100, 0)
        self.sl_vignette = C1Slider("Vignetting", -100, 100, 0)
        for s in (self.sl_clarity, self.sl_struct, self.sl_dehaze, self.sl_vignette):
            s.value_changed.connect(lambda _v: self._sync_grade_and_preview())
            sec_cl.body_lay.addWidget(s)
        r_lay.addWidget(sec_cl)

        # 10. Refine: Sharpening, Noise Reduction & Film Grain (matching Capture One screenshot #8!)
        sec_ref = CollapsibleSection("Refine (Sharpening · Noise · Film Grain)", expanded=False)
        sec_ref.reset_clicked.connect(self._reset_refine)
        self.sl_sharp_amt = C1Slider("Sharpening", 0, 200, 0)
        self.sl_sharp_rad = C1Slider("Radius", 0.4, 3.0, 0.8, scale=10.0, decimals=1)
        self.sl_nr_lum = C1Slider("NR Luma", 0, 100, 0)
        self.sl_nr_col = C1Slider("NR Color", 0, 100, 0)
        self.combo_grain_type = QComboBox()
        self.combo_grain_type.addItems(GRAIN_TYPES)
        self.combo_grain_type.currentIndexChanged.connect(lambda: self._sync_grade_and_preview())
        self.sl_grain_imp = C1Slider("Grain Impact", 0, 100, 0)
        self.sl_grain_gran = C1Slider("Granularity", 0, 100, 35)
        for w_item in (self.sl_sharp_amt, self.sl_sharp_rad, self.sl_nr_lum, self.sl_nr_col):
            w_item.value_changed.connect(lambda _v: self._sync_grade_and_preview())
            sec_ref.body_lay.addWidget(w_item)
        sec_ref.body_lay.addWidget(self.combo_grain_type)
        for w_item in (self.sl_grain_imp, self.sl_grain_gran):
            w_item.value_changed.connect(lambda _v: self._sync_grade_and_preview())
            sec_ref.body_lay.addWidget(w_item)
        r_lay.addWidget(sec_ref)

        r_lay.addStretch()

        # ==================== EXPORT & APPLY BAR (ALL 5 PHOTO & VIDEO APPS) ====================
        g_exp = QGroupBox("XUẤT MÀU & 3D LUT (PHOTO + VIDEO APPS)")
        ge_lay = QVBoxLayout(g_exp)
        ge_lay.setContentsMargins(6, 6, 6, 6)
        ge_lay.setSpacing(4)

        row_p1 = QHBoxLayout()
        row_p1.setSpacing(4)
        btn_lr = QPushButton("📸 Lightroom (.xmp)")
        btn_lr.clicked.connect(self._export_lightroom_preset)
        btn_c1 = QPushButton("🎞 Capture One (.costyle)")
        btn_c1.clicked.connect(self._export_capture_one_preset)
        row_p1.addWidget(btn_lr, 1)
        row_p1.addWidget(btn_c1, 1)
        ge_lay.addLayout(row_p1)

        row_p2 = QHBoxLayout()
        row_p2.setSpacing(4)
        btn_ps = QPushButton("🖌 Photoshop (.cube+.jsx)")
        btn_ps.clicked.connect(self._export_photoshop_bundle)
        btn_lut = QPushButton("📦 3D LUT (.cube)")
        btn_lut.clicked.connect(self._export_cube_lut)
        row_p2.addWidget(btn_ps, 1)
        row_p2.addWidget(btn_lut, 1)
        ge_lay.addLayout(row_p2)

        btn_install_all = QPushButton("⚡ Cài 1-Click: Lightroom · Capture One · Photoshop · Resolve · Premiere")
        btn_install_all.setObjectName("PrimaryBtn")
        btn_install_all.clicked.connect(self._install_all_apps)
        ge_lay.addWidget(btn_install_all)

        row_out = QHBoxLayout()
        row_out.setSpacing(4)
        btn_save_photo = QPushButton("🖼 Xuất Ảnh")
        btn_save_photo.clicked.connect(self._export_graded_photo)
        btn_upscale_exp = QPushButton("✨ AI Upscale 2x/4x")
        btn_upscale_exp.setStyleSheet("background:#7C3AED; border:1px solid #A78BFA; color:#FFFFFF; font-weight:700;")
        btn_upscale_exp.clicked.connect(self._ai_upscale_current_photo)
        btn_render_one = QPushButton("🎬 Video")
        btn_render_one.setObjectName("SuccessBtn")
        btn_render_one.clicked.connect(self._render_single_clip)
        btn_batch = QPushButton(f"🎞 Batch ({len(self.clips) + len(self.photo_items)})")
        btn_batch.setEnabled((len(self.clips) + len(self.photo_items)) > 0)
        btn_batch.clicked.connect(self._render_batch_clips)
        row_out.addWidget(btn_save_photo, 1)
        row_out.addWidget(btn_upscale_exp, 1)
        row_out.addWidget(btn_render_one)
        row_out.addWidget(btn_batch)
        ge_lay.addLayout(row_out)

        r_outer.addWidget(g_exp)
        root.addWidget(right)

    # ==================== 19 CAMERA / FILM PRESET MANAGEMENT ====================
    def _populate_film_combo(self) -> None:
        self.combo_film.blockSignals(True)
        self.combo_film.clear()
        for name in self.recipes.keys():
            self.combo_film.addItem(name)
        self.combo_film.blockSignals(False)

    def _on_film_preset_selected(self, name: str) -> None:
        if name not in self.recipes:
            return
        self.c1_grade = CaptureOneGrade.from_dict(self.recipes[name].to_dict())
        self._load_c1_grade_into_ui(self.c1_grade)
        self._schedule_preview()

    def _on_library_grade_selected(self, grade: CaptureOneGrade, label: str) -> None:
        self.c1_grade = CaptureOneGrade.from_dict(grade.to_dict())
        self._load_c1_grade_into_ui(self.c1_grade)
        idx = self.combo_film.findText(label)
        if idx >= 0:
            self.combo_film.blockSignals(True)
            self.combo_film.setCurrentIndex(idx)
            self.combo_film.blockSignals(False)
        self._schedule_preview()

    def _on_library_lut_selected(self, lut: Optional[LoadedCubeLUT], strength: float) -> None:
        self.custom_lut = lut
        self.custom_lut_strength = strength
        self._schedule_preview()

    def _on_library_lut_strength(self, strength: float) -> None:
        self.custom_lut_strength = strength
        self._schedule_preview()

    def _save_user_recipe(self) -> None:
        self._read_c1_grade_from_ui()
        name, ok = QInputDialog.getText(self, "Lưu công thức màu vào Bộ Sưu Tập", "Đặt tên công thức màu của bạn (VD: My_X100V_Wedding):")
        if not ok or not name.strip():
            return
        folders = list_library_folders()
        choices = folders + ["+ Tạo thư mục mới..."]
        default_i = folders.index("Cong_Thuc_Ca_Nhan") if "Cong_Thuc_Ca_Nhan" in folders else 0
        folder, ok_f = QInputDialog.getItem(self, "Chọn thư mục lưu công thức", "Lưu vào thư mục nào trong Bộ Sưu Tập?", choices, default_i, False)
        if not ok_f:
            return
        if folder == "+ Tạo thư mục mới...":
            new_f, ok_nf = QInputDialog.getText(self, "Tạo thư mục mới", "Tên thư mục bộ sưu tập:")
            if not ok_nf or not new_f.strip():
                return
            create_library_folder(new_f.strip())
            folder = new_f.strip()
        save_custom_recipe(self.c1_grade, name.strip())
        save_grade_to_library_folder(self.c1_grade, name.strip(), folder_name=folder)
        self.recipes = load_all_recipes()
        self._populate_film_combo()
        self.preset_library.refresh_tree()
        idx = self.combo_film.findText(f"★ {name.strip()}")
        if idx >= 0:
            self.combo_film.setCurrentIndex(idx)
        QMessageBox.information(self, "Đã lưu công thức", f"Đã lưu '{name.strip()}' vào thư mục '{folder}' trong Bộ Sưu Tập!")

    def _load_c1_grade_into_ui(self, g: CaptureOneGrade) -> None:
        self._suppress = True
        try:
            self.sl_kelvin.set_value(g.wb_kelvin)
            self.sl_tint.set_value(g.wb_tint)
            self.sl_exp.set_value(g.exposure)
            self.sl_contrast.set_value(g.contrast)
            self.sl_bright.set_value(g.brightness)
            self.sl_sat.set_value(g.saturation)
            self.sl_hdr_hi.set_value(g.hdr_highlight)
            self.sl_hdr_sh.set_value(g.hdr_shadow)
            self.sl_hdr_wh.set_value(g.hdr_white)
            self.sl_hdr_bl.set_value(g.hdr_black)

            self._select_levels_ch(self._active_levels_ch)
            self.curve_editor.set_all_curves(g.curves)
            self._select_ce_band(self._active_ce_band)

            self.sl_sk_smooth.set_value(g.skin_smoothness)
            self.sl_sk_h.set_value(g.skin_hue)
            self.sl_sk_s.set_value(g.skin_sat)
            self.sl_sk_l.set_value(g.skin_lightness)
            self.sl_sk_uh.set_value(g.skin_uniform_hue)
            self.sl_sk_us.set_value(g.skin_uniform_sat)
            self.sl_sk_ul.set_value(g.skin_uniform_light)

            self.wh_shadow.set_values(g.cb_shadow_hue, g.cb_shadow_sat, g.cb_shadow_lum)
            self.wh_mid.set_values(g.cb_mid_hue, g.cb_mid_sat, g.cb_mid_lum)
            self.wh_high.set_values(g.cb_high_hue, g.cb_high_sat, g.cb_high_lum)

            self.chk_bw.setChecked(g.bw_enabled)
            self.sl_bw_r.set_value(g.bw_red)
            self.sl_bw_y.set_value(g.bw_yellow)
            self.sl_bw_g.set_value(g.bw_green)
            self.sl_bw_c.set_value(g.bw_cyan)
            self.sl_bw_b.set_value(g.bw_blue)
            self.sl_bw_m.set_value(g.bw_magenta)

            self.combo_clarity_m.setCurrentText(g.clarity_method)
            self.sl_clarity.set_value(g.clarity)
            self.sl_struct.set_value(g.structure)
            self.sl_dehaze.set_value(g.dehaze)
            self.sl_vignette.set_value(g.vignetting)

            self.sl_sharp_amt.set_value(g.sharp_amount)
            self.sl_sharp_rad.set_value(g.sharp_radius)
            self.sl_nr_lum.set_value(g.nr_luminance)
            self.sl_nr_col.set_value(g.nr_color)
            self.combo_grain_type.setCurrentText(g.grain_type)
            self.sl_grain_imp.set_value(g.grain_impact)
            self.sl_grain_gran.set_value(g.grain_granularity)
        finally:
            self._suppress = False

    def _read_c1_grade_from_ui(self) -> CaptureOneGrade:
        g = self.c1_grade
        g.wb_kelvin = int(round(self.sl_kelvin.value()))
        g.wb_tint = float(self.sl_tint.value())
        g.exposure = float(self.sl_exp.value())
        g.contrast = float(self.sl_contrast.value())
        g.brightness = float(self.sl_bright.value())
        g.saturation = float(self.sl_sat.value())
        g.hdr_highlight = float(self.sl_hdr_hi.value())
        g.hdr_shadow = float(self.sl_hdr_sh.value())
        g.hdr_white = float(self.sl_hdr_wh.value())
        g.hdr_black = float(self.sl_hdr_bl.value())

        g.skin_smoothness = float(self.sl_sk_smooth.value())
        g.skin_hue = float(self.sl_sk_h.value())
        g.skin_sat = float(self.sl_sk_s.value())
        g.skin_lightness = float(self.sl_sk_l.value())
        g.skin_uniform_hue = float(self.sl_sk_uh.value())
        g.skin_uniform_sat = float(self.sl_sk_us.value())
        g.skin_uniform_light = float(self.sl_sk_ul.value())

        g.cb_shadow_hue, g.cb_shadow_sat, g.cb_shadow_lum = self.wh_shadow.values()
        g.cb_mid_hue, g.cb_mid_sat, g.cb_mid_lum = self.wh_mid.values()
        g.cb_high_hue, g.cb_high_sat, g.cb_high_lum = self.wh_high.values()

        g.bw_enabled = self.chk_bw.isChecked()
        g.bw_red = float(self.sl_bw_r.value())
        g.bw_yellow = float(self.sl_bw_y.value())
        g.bw_green = float(self.sl_bw_g.value())
        g.bw_cyan = float(self.sl_bw_c.value())
        g.bw_blue = float(self.sl_bw_b.value())
        g.bw_magenta = float(self.sl_bw_m.value())

        g.clarity_method = self.combo_clarity_m.currentText()
        g.clarity = float(self.sl_clarity.value())
        g.structure = float(self.sl_struct.value())
        g.dehaze = float(self.sl_dehaze.value())
        g.vignetting = float(self.sl_vignette.value())

        g.sharp_amount = float(self.sl_sharp_amt.value())
        g.sharp_radius = float(self.sl_sharp_rad.value())
        g.nr_luminance = float(self.sl_nr_lum.value())
        g.nr_color = float(self.sl_nr_col.value())
        g.grain_type = self.combo_grain_type.currentText()
        g.grain_impact = float(self.sl_grain_imp.value())
        g.grain_granularity = float(self.sl_grain_gran.value())
        return g

    def _sync_grade_and_preview(self) -> None:
        if self._suppress:
            return
        self._read_c1_grade_from_ui()
        self._schedule_preview()

    # --- Levels, Curve, Color Editor Sub-Controls ---
    def _select_levels_ch(self, ch: str) -> None:
        self._active_levels_ch = ch
        for k, b in self._lv_btns.items():
            active = k == ch
            b.setStyleSheet(
                "QPushButton { background:#232834; color:#F59E0B; border:none; border-bottom:2px solid #F59E0B; font-size:11px; font-weight:700; }"
                if active
                else "QPushButton { background:transparent; color:#9CA3AF; border:none; font-size:11px; }"
            )
        lv = self.c1_grade.levels[ch]
        self.sl_lv_bin.set_value(lv[0])
        self.sl_lv_mid.set_value(lv[1])
        self.sl_lv_win.set_value(lv[2])
        self.sl_lv_bout.set_value(lv[3])
        self.sl_lv_wout.set_value(lv[4])

    def _on_levels_slider_changed(self) -> None:
        if self._suppress:
            return
        self.c1_grade.levels[self._active_levels_ch] = [
            self.sl_lv_bin.value(),
            self.sl_lv_mid.value(),
            self.sl_lv_win.value(),
            self.sl_lv_bout.value(),
            self.sl_lv_wout.value(),
        ]
        self._schedule_preview()

    def _on_curve_edited(self, ch: str, pts: list) -> None:
        self.c1_grade.curves[ch] = pts
        self._schedule_preview()

    def _select_ce_band(self, band: str) -> None:
        self._active_ce_band = band
        for name, vi_lbl, _h, hex_c in BASIC_COLOR_BANDS:
            btn = self._ce_swatch_btns[name]
            is_sel = name == band
            btn.setStyleSheet(
                f"background:{hex_c}; border:{'2px solid #FFFFFF' if is_sel else '1px solid #1F2430'}; border-radius:4px;"
            )
            if is_sel:
                self.lbl_ce_band.setText(f"Kênh màu: {name} ({vi_lbl})")
        vals = self.c1_grade.color_editor_basic[band]
        self.sl_ce_h.set_value(vals[0])
        self.sl_ce_s.set_value(vals[1])
        self.sl_ce_l.set_value(vals[2])

    def _on_ce_basic_changed(self) -> None:
        if self._suppress:
            return
        self.c1_grade.color_editor_basic[self._active_ce_band] = [
            self.sl_ce_h.value(),
            self.sl_ce_s.value(),
            self.sl_ce_l.value(),
        ]
        self._schedule_preview()

    # --- Section Reset Helpers ---
    def _reset_match_sliders(self) -> None:
        self.sl_strength.set_value(85)
        self.sl_luma_m.set_value(75)
        self.sl_color_m.set_value(90)
        self.sl_skin_guard.set_value(55)
        self._schedule_preview()

    def _reset_exposure(self) -> None:
        for s in (self.sl_exp, self.sl_contrast, self.sl_bright, self.sl_sat):
            s.set_value(0)
        self._sync_grade_and_preview()

    def _reset_hdr(self) -> None:
        for s in (self.sl_hdr_hi, self.sl_hdr_sh, self.sl_hdr_wh, self.sl_hdr_bl):
            s.set_value(0)
        self._sync_grade_and_preview()

    def _reset_levels(self) -> None:
        self.c1_grade.levels = {k: [0.0, 0.0, 255.0, 0.0, 255.0] for k in ("RGB", "Red", "Green", "Blue")}
        self._select_levels_ch(self._active_levels_ch)
        self._schedule_preview()

    def _reset_curves(self) -> None:
        self.c1_grade.curves = {k: [[0.0, 0.0], [1.0, 1.0]] for k in ("RGB", "Luma", "Red", "Green", "Blue")}
        self.curve_editor.set_all_curves(self.c1_grade.curves)
        self._schedule_preview()

    def _reset_color_editor(self) -> None:
        self.c1_grade.color_editor_basic = {n: [0.0, 0.0, 0.0] for n, _, _, _ in BASIC_COLOR_BANDS}
        self._select_ce_band(self._active_ce_band)
        self.sl_sk_smooth.set_value(25)
        for s in (self.sl_sk_h, self.sl_sk_s, self.sl_sk_l, self.sl_sk_uh, self.sl_sk_us, self.sl_sk_ul):
            s.set_value(0)
        self._sync_grade_and_preview()

    def _reset_color_balance(self) -> None:
        for wh in (self.wh_shadow, self.wh_mid, self.wh_high):
            wh.set_values(0.0, 0.0, 0.0)
        self._sync_grade_and_preview()

    def _reset_bw(self) -> None:
        self.chk_bw.setChecked(False)
        for s in (self.sl_bw_r, self.sl_bw_y, self.sl_bw_g, self.sl_bw_c, self.sl_bw_b, self.sl_bw_m):
            s.set_value(0)
        self._sync_grade_and_preview()

    def _reset_clarity(self) -> None:
        for s in (self.sl_clarity, self.sl_struct, self.sl_dehaze, self.sl_vignette):
            s.set_value(0)
        self._sync_grade_and_preview()

    def _reset_refine(self) -> None:
        self.sl_sharp_amt.set_value(0)
        self.sl_sharp_rad.set_value(0.8)
        self.sl_nr_lum.set_value(0)
        self.sl_nr_col.set_value(0)
        self.sl_grain_imp.set_value(0)
        self.sl_grain_gran.set_value(35)
        self._sync_grade_and_preview()

    def _reset_all_grade(self) -> None:
        self.combo_film.setCurrentIndex(0)
        self.c1_grade = CaptureOneGrade()
        self._load_c1_grade_into_ui(self.c1_grade)
        self._schedule_preview()

    # ==================== SMART-ZONE DRAG & DROP (SOURCE / REFERENCE / LUT-PRESET) ====================
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if has_droppable_media(event.mimeData(), allow_videos=True, allow_photos=True, allow_presets=True, allow_folders=False):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        payload = extract_dropped_payload(event.mimeData(), expand_folders=False)
        if payload.is_empty:
            event.ignore()
            return
        event.acceptProposedAction()
        drop_x = event.position().x()
        over_left = drop_x <= (self.left_panel.x() + self.left_panel.width() + 12)
        zone = "reference" if (over_left and self.left_tabs.currentIndex() == 1) else "source"
        self.handle_dropped_media(payload.videos, payload.photos, payload.presets, zone=zone)

    def handle_dropped_media(
        self,
        video_files: List[Path],
        photo_files: List[Path],
        preset_files: List[Path],
        zone: str = "source",
    ) -> None:
        """
        Smart Drag-and-Drop directly into Color Match Studio (ZERO reload of existing list!):
        - Dropped .cube/.3dl/.xmp/.costyle/.json -> imports into Personal Preset Library & applies live!
        - Dropped Photo/Video onto Left Reference Tab -> loads directly as AI Reference Look!
        - Dropped Photo(s)/Video(s) onto Center Canvas -> adds to Source selector & opens immediately!
        """
        # 1. Dropped LUT / Preset files
        if preset_files:
            import_preset_files(preset_files, target_folder=None)
            self.preset_library.refresh_tree()
            first_p = preset_files[0]
            if first_p.suffix.lower() in LUT_EXTS:
                lut = load_lut_file(first_p)
                if lut is not None:
                    self._on_library_lut_selected(lut, 1.0)
            else:
                entry = PresetEntry(
                    name=first_p.stem,
                    folder="Dropped",
                    file_path=first_p,
                    ext=first_p.suffix.lower(),
                    kind="preset",
                )
                grade = load_grade_from_entry(entry)
                if grade is not None:
                    self._on_library_grade_selected(grade, first_p.stem)

        media_files = list(photo_files) + list(video_files)
        if not media_files:
            return

        # 2. Dropped on Left Reference Look tab -> load as AI Reference Look
        if zone == "reference":
            self._load_reference(media_files[0])
            return

        # 3. Dropped on Center Canvas -> append to Source list & display immediately!
        if photo_files:
            existing_paths = {p.file_path for p in self.photo_items}
            first_item: Optional[PhotoItem] = None
            for pf in photo_files:
                if pf in existing_paths:
                    item = next(p for p in self.photo_items if p.file_path == pf)
                else:
                    item = build_photo_item(pf)
                    self.photo_items.append(item)
                    self.combo_src.blockSignals(True)
                    self.combo_src.addItem(f"🖼 {item.filename}  [{item.format_ext}]", ("photo", item))
                    self.combo_src.blockSignals(False)
                if first_item is None:
                    first_item = item
            if first_item is not None:
                # Select in combo_src & load immediately
                for i in range(self.combo_src.count()):
                    d = self.combo_src.itemData(i)
                    if d and d[0] == "photo" and d[1].file_path == first_item.file_path:
                        self.combo_src.blockSignals(True)
                        self.combo_src.setCurrentIndex(i)
                        self.combo_src.blockSignals(False)
                        break
                self._load_photo_item(first_item)
        elif video_files:
            vf = video_files[0]
            existing_v = {c.file_path: c for c in self.clips}
            if vf in existing_v:
                clip = existing_v[vf]
            else:
                meta = probe_video_metadata(vf, ffprobe_path=self.ffprobe_path)
                clip = VideoAnalysisResult(file_path=vf, metadata=meta)
                self.clips.append(clip)
                self.combo_src.blockSignals(True)
                self.combo_src.addItem(f"🎬 {clip.filename}  [{clip.metadata.camera_profile.short_badge}]", ("video", clip))
                self.combo_src.blockSignals(False)
            for i in range(self.combo_src.count()):
                d = self.combo_src.itemData(i)
                if d and d[0] == "video" and d[1].file_path == clip.file_path:
                    self.combo_src.blockSignals(True)
                    self.combo_src.setCurrentIndex(i)
                    self.combo_src.blockSignals(False)
                    break
            self.src_photo_item = None
            self.src_photo_path = None
            self.src_photo_rotation = 0
            self.src_clip = clip
            self.slider_src_ts.setEnabled(True)
            self._load_source_frame(0.5)

    # ==================== REFERENCE & SOURCE LOADING ====================
    def _choose_reference_file(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn Ảnh (RAW / HEIC / JPG) hoặc Video có màu mẫu đẹp",
            str(self.default_dir),
            f"{PHOTO_FILE_DIALOG_FILTER};;Video (*.mp4 *.mov *.mkv *.mxf);;Tất cả (*.*)",
        )
        if fp:
            self._load_reference(Path(fp))

    def _use_current_clip_as_ref(self) -> None:
        if self.src_clip:
            self._load_reference(self.src_clip.file_path)

    def _clear_reference(self) -> None:
        self.ref_path = None
        self.ref_rgb = None
        self.ref_dna = None
        self.model = None
        self.lbl_ref_preview.setPixmap(QPixmap())
        self.lbl_ref_preview.setText("Chế độ Film / Capture One độc lập\n(hoặc chọn Ảnh/Video mẫu để Fake Màu)")
        self.palette_bar.set_palette([])
        self.scope_ref.set_frame(None)
        self.lbl_dna.setText("Đang chạy chế độ Giả lập Màu Film & Capture One Pro độc lập.")
        self._recompute_preview()

    def _load_reference(self, path: Path) -> None:
        self.ref_path = path
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            self.ref_duration = 0.0
            self.slider_ref_ts.setEnabled(False)
            self.lbl_ref_ts.setText(f"Ảnh: {path.name[:18]}")
            ts = 0.0
        else:
            meta = probe_video_metadata(path, ffprobe_path=self.ffprobe_path)
            self.ref_duration = max(0.5, meta.duration_sec)
            self.slider_ref_ts.setEnabled(True)
            ts = self.ref_duration * (self.slider_ref_ts.value() / 100.0)
            self.lbl_ref_ts.setText(f"Video: {ts:.1f}s")

        rgb = load_reference_frame(path, timestamp_sec=ts, max_width=760, ffmpeg_path=self.ffmpeg_path)
        if rgb is None:
            QMessageBox.warning(self, "Không đọc được file mẫu", f"Không thể trích xuất hình ảnh từ:\n{path}")
            return
        self._apply_reference_rgb(rgb)

    def _reload_ref_video_frame(self) -> None:
        if not self.ref_path or self.ref_duration <= 0:
            return
        ts = self.ref_duration * (self.slider_ref_ts.value() / 100.0)
        self.lbl_ref_ts.setText(f"Video: {ts:.1f}s")
        rgb = load_reference_frame(self.ref_path, timestamp_sec=ts, max_width=760, ffmpeg_path=self.ffmpeg_path)
        if rgb is not None:
            self._apply_reference_rgb(rgb)

    def _apply_reference_rgb(self, rgb: np.ndarray) -> None:
        self.ref_rgb = rgb
        pm = _np_rgb_to_pixmap(rgb)
        if pm:
            self.lbl_ref_preview.setPixmap(pm.scaled(264, 144, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.ref_dna = analyze_color_dna(rgb)
        self.palette_bar.set_palette(self.ref_dna.palette_hex)
        self.scope_ref.set_frame(rgb)
        d = self.ref_dna
        self.lbl_dna.setText(
            f"<b>Phong cách:</b> {d.style_summary}<br>"
            f"<b>Sáng (Sh/Mid/Hi):</b> {int(d.shadow_luma*100)}% / {int(d.mid_luma*100)}% / {int(d.highlight_luma*100)}%<br>"
            f"<b>Tương phản:</b> {int(d.contrast_span*100)}% · <b>Bão hòa:</b> {int(d.mean_saturation*100)}%"
        )
        self._refit_model()

    def _load_photo_item(self, ph: PhotoItem) -> None:
        rgb = load_reference_frame(ph.file_path, max_width=1600, rotation_deg=ph.rotation_deg)
        if rgb is None:
            return
        self.src_clip = None
        self.src_photo_item = ph
        self.src_photo_path = ph.file_path
        self.src_photo_rotation = ph.rotation_deg
        self.src_rgb = rgb
        self._upscaled_preview_rgb = None
        self._upscaled_scale_tag = ""
        self.slider_src_ts.setEnabled(False)
        rot_txt = f" · ↻{ph.rotation_deg}°" if ph.rotation_deg % 360 != 0 else ""
        self.lbl_src_prof.setText(f"Ảnh {ph.format_ext}: {ph.filename}{rot_txt}")
        self.canvas.zoom_fit()
        self._refit_model()

    def _on_src_changed(self, _idx: int) -> None:
        data = self.combo_src.currentData()
        if not data:
            return
        kind, obj = data
        if kind == "photo":
            self._load_photo_item(obj)
        else:
            self.src_photo_item = None
            self.src_photo_path = None
            self.src_photo_rotation = 0
            self.src_clip = obj
            self._upscaled_preview_rgb = None
            self._upscaled_scale_tag = ""
            self.slider_src_ts.setEnabled(self.src_clip is not None)
            self.canvas.zoom_fit()
            self._load_source_frame(self.slider_src_ts.value() / 100.0)

    def _choose_source_photo(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn Ảnh nguồn cần áp màu (Hỗ trợ Camera RAW, HEIC, AVIF, JPG, PNG, TIFF)",
            str(self.default_dir),
            PHOTO_FILE_DIALOG_FILTER,
        )
        if not fp:
            return
        p = Path(fp)
        rgb = load_reference_frame(p, max_width=1600)
        if rgb is None:
            QMessageBox.warning(self, "Lỗi mở ảnh", f"Không thể đọc file ảnh:\n{p}")
            return
        self.src_clip = None
        self.src_photo_item = None
        self.src_photo_path = p
        self.src_photo_rotation = 0
        self.src_rgb = rgb
        self._upscaled_preview_rgb = None
        self._upscaled_scale_tag = ""
        self.slider_src_ts.setEnabled(False)
        self.lbl_src_prof.setText(f"Ảnh {p.suffix.lstrip('.').upper()}: {p.name}")
        self.canvas.zoom_fit()
        self._refit_model()

    def _rotate_source(self, delta_deg: int) -> None:
        """Rotate current photo/frame by any 90-degree angle and keep export rotation in sync."""
        if self.src_rgb is None:
            return
        self.src_photo_rotation = (self.src_photo_rotation + delta_deg) % 360
        if self.src_photo_item is not None:
            self.src_photo_item.rotation_deg = self.src_photo_rotation
        self.src_rgb = apply_rotation_np(self.src_rgb, delta_deg)
        self._upscaled_preview_rgb = None
        self._upscaled_scale_tag = ""
        if self.src_photo_path is not None:
            rot_txt = f" · ↻{self.src_photo_rotation}°" if self.src_photo_rotation % 360 != 0 else ""
            ext = self.src_photo_path.suffix.lstrip(".").upper()
            self.lbl_src_prof.setText(f"Ảnh {ext}: {self.src_photo_path.name}{rot_txt}")
        self._refit_model()

    def _load_source_frame(self, frac: float) -> None:
        if not self.src_clip:
            return
        dur = max(0.2, self.src_clip.metadata.duration_sec)
        ts = frac * dur
        p = self.src_clip.metadata.camera_profile
        self.lbl_src_prof.setText(f"{p.short_badge} · {ts:.1f}s")
        rgb = load_reference_frame(self.src_clip.file_path, timestamp_sec=ts, max_width=820, ffmpeg_path=self.ffmpeg_path)
        if rgb is None:
            return
        self.src_rgb = rgb
        self._refit_model()

    # ==================== REAL-TIME RENDER PIPELINE ====================
    def _read_match_params(self) -> ColorMatchParams:
        return ColorMatchParams(
            algorithm=str(self.combo_algo.currentData() or "mkl"),
            strength=self.sl_strength.value() / 100.0,
            luma_match=self.sl_luma_m.value() / 100.0,
            color_match=self.sl_color_m.value() / 100.0,
            skin_protect=self.sl_skin_guard.value() / 100.0,
            auto_delog=(False if self.src_photo_path is not None else self.chk_delog.isChecked()),
        )

    def _refit_model(self) -> None:
        if self.src_rgb is None:
            return
        self.params = self._read_match_params()
        if self.ref_rgb is not None:
            prof = None if self.src_photo_path is not None else (self.src_clip.metadata.camera_profile if self.src_clip else None)
            self.model = ColorMatchModel(self.src_rgb, self.ref_rgb, src_profile=prof, params=self.params)
        else:
            self.model = None
        self._recompute_preview()

    def _recompute_preview(self) -> None:
        if self.src_rgb is None:
            return
        self.params = self._read_match_params()
        self._read_c1_grade_from_ui()
        if self.model is not None:
            self.matched_rgb = self.model.transform_u8(
                self.src_rgb,
                params=self.params,
                c1_grade=self.c1_grade,
                custom_lut=self.custom_lut,
                custom_lut_strength=self.custom_lut_strength,
            )
        else:
            work_f = self.src_rgb.astype(np.float32) / 255.0
            if self.params.auto_delog and self.src_clip is not None and self.src_photo_path is None:
                work_f = apply_delog_curve(work_f, self.src_clip.metadata.camera_profile)
            if self.custom_lut is not None and self.custom_lut_strength > 1e-3:
                work_f = apply_loaded_lut_float(work_f, self.custom_lut, strength=self.custom_lut_strength)
            out_f = apply_capture_one_full_image_float(work_f, self.c1_grade)
            self.matched_rgb = np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)

        self._upscaled_preview_rgb = None
        self._upscaled_scale_tag = ""
        self.canvas.set_images(self.src_rgb, self.matched_rgb, after_badge="v-Lap GRADE")
        self.scope_out.set_frame(self.matched_rgb)
        self.curve_editor.set_histogram_frame(self.matched_rgb)

    # ==================== LOCAL AI UPSCALER (2x / 4x REAL-ESRGAN CUDA) ====================
    def _build_fullres_graded_rgb(self) -> Optional[np.ndarray]:
        """Build full-resolution graded & rotated RGB image for high-quality AI Upscale."""
        if self.src_rgb is None:
            return None
        self.params = self._read_match_params()
        self._read_c1_grade_from_ui()
        if self.src_photo_path and self.src_photo_path.exists():
            full_src = load_photo_rgb_u8(
                self.src_photo_path,
                max_dim=None,
                fast_raw_preview=False,
                rotation_deg=self.src_photo_rotation,
            )
            if full_src is None:
                full_src = self.src_rgb
        else:
            full_src = self.src_rgb

        if self.model is not None:
            return self.model.transform_u8(
                full_src,
                params=self.params,
                c1_grade=self.c1_grade,
                custom_lut=self.custom_lut,
                custom_lut_strength=self.custom_lut_strength,
            )
        work_f = full_src.astype(np.float32) / 255.0
        if self.params.auto_delog and self.src_clip is not None and self.src_photo_path is None:
            work_f = apply_delog_curve(work_f, self.src_clip.metadata.camera_profile)
        if self.custom_lut is not None and self.custom_lut_strength > 1e-3:
            work_f = apply_loaded_lut_float(work_f, self.custom_lut, strength=self.custom_lut_strength)
        out_f = apply_capture_one_full_image_float(work_f, self.c1_grade)
        return np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)

    def _ai_upscale_current_photo(self) -> None:
        if self.src_rgb is None:
            QMessageBox.warning(self, "Chưa có ảnh nguồn", "Hãy mở Ảnh hoặc chọn Video nguồn trước khi AI Upscale.")
            return
        # Determine full input dimensions for live preview in dialog
        if self.src_photo_item is not None:
            in_size = self.src_photo_item.effective_size
            title_src = f"Upscale Ảnh đã chỉnh màu: {self.src_photo_item.filename}"
        elif self.src_photo_path is not None:
            from PIL import Image as _PILImg
            try:
                with _PILImg.open(self.src_photo_path) as im:
                    w, h = im.size
                    in_size = (h, w) if (self.src_photo_rotation % 180 == 90) else (w, h)
            except Exception:
                in_size = (self.src_rgb.shape[1], self.src_rgb.shape[0])
            title_src = f"Upscale Ảnh đã chỉnh màu: {self.src_photo_path.name}"
        else:
            in_size = (self.src_rgb.shape[1], self.src_rgb.shape[0])
            title_src = f"Upscale Khung hình đã chỉnh màu ({in_size[0]}×{in_size[1]})"

        default_out = self.default_dir / f"{self._base_look_name()}_AI2x.jpg"
        cfg_dlg = AIUpscaleDialog(
            title_summary=title_src,
            src_size=in_size,
            is_batch=False,
            default_output=default_out,
            allow_preview_only=True,
            parent=self,
        )
        if not cfg_dlg.exec():
            return
        cfg = cfg_dlg.get_config()

        graded_full = self._build_fullres_graded_rgb()
        if graded_full is None:
            return

        prog = ProgressDialog(f"Đang chạy Local AI Upscale {cfg['scale']}x (Real-ESRGAN)...", self)
        self._worker = AIUpscaleArrayWorker(
            rgb_u8=graded_full,
            scale=cfg["scale"],
            detail_blend=cfg["detail_blend"],
            use_gpu=cfg["use_gpu"],
            save_path=cfg["save_path"],
        )
        self._worker.progress.connect(prog.update_progress)
        prog.cancel_requested.connect(self._worker.cancel)

        def on_done(ok: bool, msg: str, up_rgb) -> None:
            prog.accept()
            if ok and up_rgb is not None:
                if cfg["update_preview"]:
                    self._upscaled_preview_rgb = up_rgb
                    self._upscaled_scale_tag = f"AI UPSCALE {cfg['scale']}x"
                    self.canvas.set_images(self.src_rgb, up_rgb, after_badge=self._upscaled_scale_tag)
                    self.canvas.zoom_100()
                QMessageBox.information(self, f"Hoàn tất Local AI Upscale {cfg['scale']}x", msg)
            else:
                QMessageBox.critical(self, "Lỗi AI Upscale", msg)

        self._worker.done.connect(on_done)
        self._worker.start()
        prog.exec()

    # ==================== EXPORTS & 1-CLICK INSTALL ====================
    def _base_look_name(self) -> str:
        parts = ["vLap"]
        if self.custom_lut is not None:
            parts.append(self.custom_lut.title.replace(" ", "_")[:18])
        film_tag = self.combo_film.currentText().split("—")[0].strip().replace("★", "").strip()
        if film_tag and "Neutral" not in film_tag:
            parts.append(film_tag.replace(" ", "_"))
        if self.ref_path:
            parts.append(self.ref_path.stem[:18])
        return "_".join(parts)

    def _bake_current_cube(self, out_cube: Path) -> None:
        self.params = self._read_match_params()
        self._read_c1_grade_from_ui()
        if self.model is not None:
            self.model.bake_cube_lut(
                out_cube,
                size=33,
                title=out_cube.stem,
                params=self.params,
                c1_grade=self.c1_grade,
                custom_lut=self.custom_lut,
                custom_lut_strength=self.custom_lut_strength,
            )
        else:
            prof = None if self.src_photo_path is not None else (self.src_clip.metadata.camera_profile if self.src_clip else None)
            bake_c1_grade_cube_lut(
                self.c1_grade,
                out_cube,
                src_profile=prof,
                auto_delog=self.params.auto_delog,
                size=33,
                title=out_cube.stem,
                custom_lut=self.custom_lut,
                custom_lut_strength=self.custom_lut_strength,
            )

    def _export_lightroom_preset(self) -> None:
        name = self._base_look_name()
        fp, _ = QFileDialog.getSaveFileName(self, "Lưu Preset Lightroom / Camera Raw (.xmp)", str(self.default_dir / f"{name}.xmp"), "Adobe XMP Preset (*.xmp)")
        if not fp:
            return
        self.params = self._read_match_params()
        self._read_c1_grade_from_ui()
        export_lightroom_xmp(self.src_rgb, self.ref_rgb, self.model, self.params, Path(fp), preset_name=Path(fp).stem, c1_grade=self.c1_grade)
        QMessageBox.information(self, "Đã xuất Lightroom (.xmp)", f"Đã lưu Preset đầy đủ cho Adobe Lightroom / Camera Raw:\n{fp}")

    def _export_capture_one_preset(self) -> None:
        name = self._base_look_name()
        fp, _ = QFileDialog.getSaveFileName(self, "Lưu Style Capture One Pro (.costyle)", str(self.default_dir / f"{name}.costyle"), "Capture One Style (*.costyle)")
        if not fp:
            return
        self.params = self._read_match_params()
        self._read_c1_grade_from_ui()
        export_capture_one_style(self.src_rgb, self.ref_rgb, self.model, self.params, Path(fp), c1_grade=self.c1_grade)
        QMessageBox.information(self, "Đã xuất Capture One (.costyle)", f"Đã lưu Style đầy đủ mọi thông số Capture One:\n{fp}")

    def _export_photoshop_bundle(self) -> None:
        name = self._base_look_name()
        fp, _ = QFileDialog.getSaveFileName(self, "Lưu gói Adobe Photoshop (.cube + .jsx)", str(self.default_dir / f"{name}.cube"), "Photoshop 3D LUT (*.cube)")
        if not fp:
            return
        cube_p = Path(fp)
        jsx_p = cube_p.with_suffix(".jsx")
        self._bake_current_cube(cube_p)
        export_photoshop_jsx(cube_p, jsx_p, layer_name=f"v-Lap {cube_p.stem}")
        QMessageBox.information(self, "Đã xuất gói Photoshop", f"• 3D LUT: {cube_p.name}\n• Script tự áp Layer: {jsx_p.name}")

    def _export_cube_lut(self) -> None:
        name = self._base_look_name()
        fp, _ = QFileDialog.getSaveFileName(self, "Lưu 3D LUT (.cube 33×33)", str(self.default_dir / f"{name}.cube"), "Iridas 3D LUT (*.cube)")
        if not fp:
            return
        self._bake_current_cube(Path(fp))
        QMessageBox.information(self, "Đã xuất 3D LUT (.cube)", f"Đã lưu 3D LUT 33×33×33:\n{fp}")

    def _install_all_apps(self) -> None:
        name = self._base_look_name()
        tmp_dir = Path(tempfile.gettempdir())
        tmp_cube = tmp_dir / f"{name}.cube"
        tmp_xmp = tmp_dir / f"{name}.xmp"
        tmp_c1 = tmp_dir / f"{name}.costyle"

        self.params = self._read_match_params()
        self._read_c1_grade_from_ui()
        self._bake_current_cube(tmp_cube)
        export_lightroom_xmp(self.src_rgb, self.ref_rgb, self.model, self.params, tmp_xmp, preset_name=name, c1_grade=self.c1_grade)
        export_capture_one_style(self.src_rgb, self.ref_rgb, self.model, self.params, tmp_c1, c1_grade=self.c1_grade)

        installed = []
        installed.extend(install_presets_to_photo_apps(xmp_path=tmp_xmp, costyle_path=tmp_c1, cube_path=tmp_cube))
        installed.extend(install_lut_to_nles(tmp_cube))
        for p in (tmp_cube, tmp_xmp, tmp_c1):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        if installed:
            QMessageBox.information(
                self,
                "Cài 1-Click thành công!",
                "Đã cài Preset / Style / 3D LUT vào hệ thống:\n\n• " + "\n• ".join(installed),
            )
        else:
            QMessageBox.warning(self, "Không thể cài tự động", "Hãy dùng nút xuất thủ công (.xmp / .costyle / .cube).")

    def _export_graded_photo(self) -> None:
        if self.src_rgb is None:
            QMessageBox.warning(self, "Chưa có ảnh/video nguồn", "Hãy mở Ảnh hoặc chọn Video nguồn trước.")
            return
        name = self._base_look_name()
        fp, _ = QFileDialog.getSaveFileName(self, "Lưu Ảnh đã áp màu", str(self.default_dir / f"{name}.jpg"), "JPEG (*.jpg);;PNG (*.png);;TIFF (*.tif)")
        if not fp:
            return
        self.params = self._read_match_params()
        self._read_c1_grade_from_ui()
        if self.src_photo_path and self.src_photo_path.exists():
            ok, msg = save_graded_photo(
                self.src_photo_path,
                self.model,
                self.params,
                Path(fp),
                c1_grade=self.c1_grade,
                custom_lut=self.custom_lut,
                custom_lut_strength=self.custom_lut_strength,
                rotation_deg=self.src_photo_rotation,
            )
            if ok:
                QMessageBox.information(self, "Đã lưu ảnh full độ phân giải", f"{msg}\n\nFile: {fp}")
            else:
                QMessageBox.critical(self, "Lỗi lưu ảnh", msg)
        elif self.matched_rgb is not None:
            from PIL import Image

            Image.fromarray(self.matched_rgb).save(fp, quality=96)
            QMessageBox.information(self, "Đã lưu khung hình đã áp màu", f"File: {fp}")

    def _render_single_clip(self) -> None:
        if self.src_clip is None:
            QMessageBox.warning(self, "Chưa chọn Video", "Hãy chọn 1 clip video trong danh sách phía trên để Render Video.")
            return
        name = self._base_look_name()
        default_out = self.src_clip.file_path.with_name(f"{self.src_clip.file_path.stem}_{name}.mp4")
        fp, _ = QFileDialog.getSaveFileName(self, "Lưu Video đã áp màu (.mp4)", str(default_out), "MP4 Video (*.mp4)")
        if not fp:
            return
        self.params = self._read_match_params()
        self._read_c1_grade_from_ui()
        dlg = ProgressDialog(f"Đang render áp màu lên {self.src_clip.filename}...", self)
        dlg.update_progress(1, 2, f"Đang xuất FFmpeg lut3d: {Path(fp).name}")
        self._worker = _SingleRenderWorker(
            self.src_clip,
            self.model,
            self.params,
            self.c1_grade,
            Path(fp),
            self.ffmpeg_path,
            custom_lut=self.custom_lut,
            custom_lut_strength=self.custom_lut_strength,
        )

        def on_done(ok: bool, msg: str) -> None:
            dlg.accept()
            if ok:
                QMessageBox.information(self, "Hoàn tất Render Video", f"{msg}\n\nFile: {fp}")
            else:
                QMessageBox.critical(self, "Lỗi render video", msg)

        self._worker.done.connect(on_done)
        self._worker.start()
        dlg.exec()

    def _render_batch_clips(self) -> None:
        if self.photo_items and not self.clips:
            dest = QFileDialog.getExistingDirectory(self, f"Chọn thư mục xuất {len(self.photo_items)} ảnh đã áp màu", str(self.default_dir))
            if not dest:
                return
            self.params = self._read_match_params()
            self._read_c1_grade_from_ui()
            ok_n = 0
            errs: List[str] = []
            for ph in self.photo_items:
                out_p = Path(dest) / f"{ph.file_path.stem}_{self._base_look_name()}.jpg"
                ok, msg = save_graded_photo(
                    ph.file_path,
                    self.model,
                    self.params,
                    out_p,
                    c1_grade=self.c1_grade,
                    custom_lut=self.custom_lut,
                    custom_lut_strength=self.custom_lut_strength,
                    rotation_deg=ph.rotation_deg,
                )
                if ok:
                    ok_n += 1
                else:
                    errs.append(msg)
            QMessageBox.information(
                self,
                "Hoàn tất Batch áp màu Ảnh",
                f"Đã áp màu & xuất full độ phân giải {ok_n}/{len(self.photo_items)} ảnh tại:\n{dest}"
                + (f"\nLỗi ({len(errs)}): " + "; ".join(errs[:3]) if errs else ""),
            )
            return

        if not self.clips:
            return
        dest = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu các Video & 3D LUT", str(self.default_dir))
        if not dest:
            return
        self.params = self._read_match_params()
        self._read_c1_grade_from_ui()
        dlg = ProgressDialog(f"Đang Batch áp màu {len(self.clips)} clip...", self)
        self._worker = _BatchRenderWorker(
            self.clips,
            self.ref_rgb,
            self.params,
            self.c1_grade,
            Path(dest),
            self.ffmpeg_path,
            custom_lut=self.custom_lut,
            custom_lut_strength=self.custom_lut_strength,
        )
        self._worker.progress.connect(dlg.update_progress)

        def on_done(ok_n: int, errs: list) -> None:
            dlg.accept()
            QMessageBox.information(
                self,
                "Hoàn tất Batch Áp Màu",
                f"Đã áp màu & xuất thành công {ok_n}/{len(self.clips)} clip (kèm .cube LUT) tại:\n{dest}"
                + (f"\n\nLỗi ({len(errs)}): " + "; ".join(errs[:3]) if errs else ""),
            )

        self._worker.done.connect(on_done)
        self._worker.start()
        dlg.exec()
