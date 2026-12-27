"""Batch Photo Preview, Culling & 90-Degree Rotation Studio for v-Lap V1.1.

Supports ALL Phone (HEIC/AVIF/JPG/PNG/WEBP) & Camera RAW (.ARW/.CR2/.CR3/.NEF/.RAF/.DNG/.RW2/.ORF/.IIQ/.3FR...) formats!
Features:
- Batch Open Folder or Multi-File Select with parallel thumbnail decoding
- 3 Switchable Preview Layouts:
  1. Grid View (Dạng Lưới) with adjustable thumbnail size
  2. Horizontal Filmstrip (Dạng Ngang: Large Live Preview on top + Horizontal Strip on bottom)
  3. Vertical Filmstrip (Dạng Dọc: Vertical Strip on left + Large Live Preview on right)
- Instant 90-degree Rotation (Left -90°, Right +90°, 180°, Reset) for 1 or multiple selected photos!
- Filter by Format (RAW / HEIC / JPG), Orientation (Ngang / Dọc / Vuông), Picked, Stars, Search
- Direct handoff to Color Match / Capture One / 19 Film Recipes Studio & Batch Export!
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Sequence

from PySide6.QtCore import QAbstractListModel, QModelIndex, QPointF, QRect, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QTransform, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QStyleOptionViewItem,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)
from send2trash import send2trash

from core.photo_io import (
    PHOTO_FILE_DIALOG_FILTER,
    PhotoItem,
    build_photo_item,
    export_photo_with_rotation,
    load_photo_pil,
    scan_photo_files,
)
from ui.drop_utils import extract_dropped_payload, has_droppable_media
from ui.progress_dialog import ProgressDialog
from ui.upscale_dialog import AIUpscaleBatchWorker, AIUpscaleDialog


def _pil_to_pixmap(im) -> QPixmap:
    if im is None:
        return QPixmap()
    import numpy as np
    from PySide6.QtGui import QImage

    arr = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
    h, w, ch = arr.shape
    qimg = QImage(arr.data, w, h, w * ch, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _format_badge_color(ext: str, group: str) -> str:
    e = ext.upper()
    if e in ("ARW", "SRF", "SR2"):
        return "#6D28D9"  # Sony RAW purple
    if e in ("CR2", "CR3", "CRW"):
        return "#C2410C"  # Canon RAW orange
    if e in ("NEF", "NRW"):
        return "#A16207"  # Nikon RAW gold
    if e == "RAF":
        return "#15803D"  # Fuji RAW emerald
    if e in ("DNG", "RWL"):
        return "#0F766E"  # DNG/Leica/Apple ProRAW teal
    if group == "RAW":
        return "#7C2D12"
    if group == "HEIC/AVIF":
        return "#0284C7"
    return "#2563EB"


class _PhotoThumbCache:
    def __init__(self, max_items: int = 1200) -> None:
        self._max = max_items
        self._cache: OrderedDict[tuple, QPixmap] = OrderedDict()

    def get(self, path: str, rotation_deg: int = 0) -> Optional[QPixmap]:
        if not path:
            return None
        key = (path, int(rotation_deg) % 360)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        base_key = (path, 0)
        if base_key in self._cache:
            base_pm = self._cache[base_key]
        else:
            if not Path(path).exists():
                return None
            base_pm = QPixmap(path)
            if base_pm.isNull():
                return None
            self._cache[base_key] = base_pm
        deg = int(rotation_deg) % 360
        pm = base_pm.transformed(QTransform().rotate(deg), Qt.SmoothTransformation) if deg != 0 else base_pm
        self._cache[key] = pm
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return pm


class PhotoListModel(QAbstractListModel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._items: List[PhotoItem] = []

    def set_items(self, items: Sequence[PhotoItem]) -> None:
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

    def item_at(self, row: int) -> Optional[PhotoItem]:
        return self._items[row] if 0 <= row < len(self._items) else None

    def notify_rows(self, rows: Sequence[int]) -> None:
        for r in rows:
            if 0 <= r < len(self._items):
                idx = self.index(r, 0)
                self.dataChanged.emit(idx, idx)


class PhotoCardDelegate(QStyledItemDelegate):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.card_w = 220
        self.card_h = 200
        self.cache = _PhotoThumbCache()

    def set_card_size(self, w: int, h: int) -> None:
        self.card_w = w
        self.card_h = h

    def sizeHint(self, _opt: QStyleOptionViewItem, _idx: QModelIndex) -> QSize:
        return QSize(self.card_w, self.card_h)

    @staticmethod
    def _pill(p: QPainter, x: int, y: int, text: str, bg: str, fg: str = "#FFFFFF") -> int:
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        w = p.fontMetrics().horizontalAdvance(text) + 10
        r = QRect(x, y, w, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(bg))
        p.drawRoundedRect(r, 4, 4)
        p.setPen(QColor(fg))
        p.drawText(r, Qt.AlignCenter, text)
        return w

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        item: Optional[PhotoItem] = index.data(Qt.UserRole)
        if item is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        rect = option.rect.adjusted(5, 5, -5, -5)
        is_sel = bool(option.state & QStyleOptionViewItem.State_Selected) if hasattr(QStyleOptionViewItem, "State_Selected") else False

        border = QColor("#2B3140")
        bw = 1.5
        if item.picked:
            border, bw = QColor("#10B981"), 2.2
        elif item.rejected:
            border, bw = QColor("#EF4444"), 2.2
        if is_sel:
            border, bw = QColor("#38BDF8"), 2.6

        painter.setBrush(QColor("#1A1E27"))
        painter.setPen(QPen(border, bw))
        painter.drawRoundedRect(rect, 8, 8)

        footer_h = 34
        thumb_rect = QRect(rect.left() + 2, rect.top() + 2, rect.width() - 4, max(40, rect.height() - footer_h - 4))
        clip = QPainterPath()
        clip.addRoundedRect(thumb_rect.x(), thumb_rect.y(), thumb_rect.width(), thumb_rect.height(), 6, 6)
        painter.save()
        painter.setClipPath(clip)
        painter.fillRect(thumb_rect, QColor("#0B0D11"))

        pm = self.cache.get(item.thumb_path, item.rotation_deg)
        if pm is not None:
            scaled = pm.scaled(thumb_rect.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            dx = thumb_rect.left() + (thumb_rect.width() - scaled.width()) // 2
            dy = thumb_rect.top() + (thumb_rect.height() - scaled.height()) // 2
            painter.drawPixmap(dx, dy, scaled)
        else:
            painter.setPen(QColor("#6B7280"))
            painter.drawText(thumb_rect, Qt.AlignCenter, item.format_ext)

        # Format pill (ARW / CR3 / NEF / RAF / DNG / HEIC / JPG)
        w1 = self._pill(painter, thumb_rect.left() + 5, thumb_rect.top() + 5, item.format_ext, _format_badge_color(item.format_ext, item.format_group))
        if item.rotation_deg % 360 != 0:
            self._pill(painter, thumb_rect.left() + 9 + w1, thumb_rect.top() + 5, f"↻{item.rotation_deg}°", "#B45309")

        if item.picked:
            self._pill(painter, thumb_rect.right() - 46, thumb_rect.bottom() - 22, "✓", "#10B981", "#052E16")
        elif item.rejected:
            self._pill(painter, thumb_rect.right() - 46, thumb_rect.bottom() - 22, "✕", "#EF4444")

        if item.rating > 0:
            self._pill(painter, thumb_rect.left() + 5, thumb_rect.bottom() - 22, "★" * item.rating, "#451A03", "#FBBF24")

        painter.restore()

        # Footer text
        fy = thumb_rect.bottom() + 4
        fw = rect.width() - 12
        painter.setFont(QFont("Segoe UI", 8, QFont.DemiBold))
        painter.setPen(QColor("#F3F4F6"))
        name_el = painter.fontMetrics().elidedText(item.filename, Qt.ElideMiddle, fw)
        painter.drawText(QRect(rect.left() + 6, fy, fw, 15), Qt.AlignLeft | Qt.AlignVCenter, name_el)

        ew, eh = item.effective_size
        sub = f"{ew}×{eh} · {item.orientation} · {item.file_size_mb:.1f}MB"
        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(QColor("#9CA3AF"))
        painter.drawText(QRect(rect.left() + 6, fy + 14, fw, 14), Qt.AlignLeft | Qt.AlignVCenter, painter.fontMetrics().elidedText(sub, Qt.ElideRight, fw))

        painter.restore()


class PhotoBrowserView(QListView):
    """Multi-layout 60fps Photo View supporting Grid, Horizontal Filmstrip, and Vertical Filmstrip!"""

    photo_selected = Signal(object)
    rotate_requested = Signal(int)
    pick_requested = Signal()
    reject_requested = Signal()
    rate_requested = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("VideoGrid")
        self.setViewMode(QListView.IconMode)
        self.setResizeMode(QListView.Adjust)
        self.setMovement(QListView.Static)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setUniformItemSizes(True)
        self.setSpacing(4)

        self.photo_model = PhotoListModel(self)
        self.setModel(self.photo_model)
        self.delegate = PhotoCardDelegate(self)
        self.setItemDelegate(self.delegate)
        self.selectionModel().currentChanged.connect(self._on_cur)

    def set_layout_mode(self, mode: str, grid_size: int = 220) -> None:
        """Switch seamlessly between 'grid' | 'horizontal' | 'vertical' layouts."""
        if mode == "horizontal":
            self.setFlow(QListView.LeftToRight)
            self.setWrapping(False)
            self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.delegate.set_card_size(172, 148)
        elif mode == "vertical":
            self.setFlow(QListView.TopToBottom)
            self.setWrapping(False)
            self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            self.delegate.set_card_size(215, 168)
        else:
            self.setFlow(QListView.LeftToRight)
            self.setWrapping(True)
            self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            self.delegate.set_card_size(grid_size, int(grid_size * 0.90))
        self.doItemsLayout()
        self.viewport().update()

    def selected_items_and_rows(self) -> tuple[List[PhotoItem], List[int]]:
        rows = sorted({idx.row() for idx in self.selectionModel().selectedIndexes()})
        if not rows and self.currentIndex().isValid():
            rows = [self.currentIndex().row()]
        items = [self.photo_model.item_at(r) for r in rows]
        return [i for i in items if i is not None], rows

    def _on_cur(self, current: QModelIndex, _prev: QModelIndex) -> None:
        if current.isValid():
            it = self.photo_model.item_at(current.row())
            if it:
                self.photo_selected.emit(it)

    def keyPressEvent(self, event) -> None:
        k = event.key()
        if k == Qt.Key_R:
            self.rotate_requested.emit(90)
            return
        if k == Qt.Key_L:
            self.rotate_requested.emit(-90)
            return
        if k == Qt.Key_Space:
            self.pick_requested.emit()
            return
        if k == Qt.Key_X:
            self.reject_requested.emit()
            return
        if Qt.Key_0 <= k <= Qt.Key_5:
            self.rate_requested.emit(k - Qt.Key_0)
            return
        super().keyPressEvent(event)


class LargePreviewCanvas(QWidget):
    """High-resolution Zoomable & Pannable live preview canvas for Horizontal & Vertical filmstrip modes.

    - Mouse Wheel / buttons: Smooth Zoom In/Out (Fit -> 100% -> 200% -> 800%)
    - Left-drag when zoomed: Smooth Pan to inspect focus, noise, and skin detail
    - Double-click: Toggle Fit <-> 100% pixel inspection
    """

    zoom_changed = Signal(float, bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 300)
        self.setMouseTracking(True)
        self._pm: Optional[QPixmap] = None
        self._fit_mode: bool = True
        self._zoom: float = 1.0
        self._pan_u: float = 0.0
        self._pan_v: float = 0.0
        self._dragging: bool = False
        self._last_pos: QPointF = QPointF()

    def set_pixmap_full(self, pm: Optional[QPixmap], reset_zoom: bool = False) -> None:
        self._pm = pm
        if reset_zoom or self._pm is None:
            self._fit_mode = True
            self._pan_u = 0.0
            self._pan_v = 0.0
        else:
            self._clamp_pan()
        self._emit_zoom()
        self.update()

    def _fit_scale(self) -> float:
        if self._pm is None or self._pm.isNull():
            return 1.0
        avail_w = max(10.0, float(self.width() - 12))
        avail_h = max(10.0, float(self.height() - 12))
        return min(avail_w / max(1.0, float(self._pm.width())), avail_h / max(1.0, float(self._pm.height())))

    def _eff_scale(self) -> float:
        return self._fit_scale() if self._fit_mode else self._zoom

    def _clamp_pan(self) -> None:
        if self._fit_mode or self._pm is None or self._pm.isNull():
            self._pan_u = 0.0
            self._pan_v = 0.0
            return
        sc = self._eff_scale()
        vis_u = min(1.0, max(10.0, float(self.width() - 12)) / max(1.0, self._pm.width() * sc))
        vis_v = min(1.0, max(10.0, float(self.height() - 12)) / max(1.0, self._pm.height() * sc))
        max_u = max(0.0, (1.0 - vis_u) * 0.5)
        max_v = max(0.0, (1.0 - vis_v) * 0.5)
        self._pan_u = max(-max_u, min(max_u, self._pan_u))
        self._pan_v = max(-max_v, min(max_v, self._pan_v))

    def _emit_zoom(self) -> None:
        self.zoom_changed.emit(self._eff_scale(), self._fit_mode)

    def zoom_fit(self) -> None:
        self._fit_mode = True
        self._pan_u = 0.0
        self._pan_v = 0.0
        self.setCursor(Qt.ArrowCursor)
        self._emit_zoom()
        self.update()

    def set_zoom(self, factor: float) -> None:
        self._fit_mode = False
        self._zoom = max(0.15, min(8.0, float(factor)))
        self._clamp_pan()
        self.setCursor(Qt.OpenHandCursor)
        self._emit_zoom()
        self.update()

    def zoom_in(self) -> None:
        self.set_zoom(self._eff_scale() * 1.25)

    def zoom_out(self) -> None:
        self.set_zoom(self._eff_scale() / 1.25)

    def zoom_100(self) -> None:
        self.set_zoom(1.0)

    def zoom_200(self) -> None:
        self.set_zoom(2.0)

    def current_zoom_label(self) -> str:
        pct = int(round(self._eff_scale() * 100))
        return f"Fit ({pct}%)" if self._fit_mode else f"{pct}%"

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pm is None or self._pm.isNull():
            return
        if event.angleDelta().y() > 0:
            self.zoom_in()
        elif event.angleDelta().y() < 0:
            self.zoom_out()
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._pm is None or self._pm.isNull():
            return
        if self._fit_mode:
            self.zoom_100()
        else:
            self.zoom_fit()
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self._fit_mode and event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._dragging = True
            self._last_pos = event.position()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._pm is not None and not self._pm.isNull():
            delta = event.position() - self._last_pos
            self._last_pos = event.position()
            sc = self._eff_scale()
            self._pan_u -= delta.x() / max(1.0, self._pm.width() * sc)
            self._pan_v -= delta.y() / max(1.0, self._pm.height() * sc)
            self._clamp_pan()
            self.update()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._dragging = False
        self.setCursor(Qt.OpenHandCursor if not self._fit_mode else Qt.ArrowCursor)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        r = self.rect()
        p.fillRect(r, QColor("#08090C"))
        p.setPen(QPen(QColor("#242934"), 1))
        p.drawRoundedRect(r.adjusted(0, 0, -1, -1), 8, 8)

        if self._pm is None or self._pm.isNull():
            p.setPen(QColor("#6B7280"))
            p.drawText(r, Qt.AlignCenter, "Kéo thả Ảnh / Thư mục vào đây hoặc chọn ảnh (RAW, HEIC, AVIF, JPG, PNG, TIFF)")
            return

        target = QRectF(r).adjusted(6, 6, -6, -6)
        pw, ph = float(self._pm.width()), float(self._pm.height())
        sc = self._eff_scale()
        disp_w, disp_h = pw * sc, ph * sc

        if disp_w <= target.width():
            dst_x, dst_w = target.left() + (target.width() - disp_w) * 0.5, disp_w
            u0, u1 = 0.0, 1.0
        else:
            dst_x, dst_w = target.left(), target.width()
            vis_u = target.width() / max(1.0, disp_w)
            u0 = max(0.0, min(1.0 - vis_u, 0.5 + self._pan_u - vis_u * 0.5))
            u1 = u0 + vis_u

        if disp_h <= target.height():
            dst_y, dst_h = target.top() + (target.height() - disp_h) * 0.5, disp_h
            v0, v1 = 0.0, 1.0
        else:
            dst_y, dst_h = target.top(), target.height()
            vis_v = target.height() / max(1.0, disp_h)
            v0 = max(0.0, min(1.0 - vis_v, 0.5 + self._pan_v - vis_v * 0.5))
            v1 = v0 + vis_v

        dst = QRectF(dst_x, dst_y, dst_w, dst_h)
        src = QRectF(u0 * pw, v0 * ph, max(1.0, (u1 - u0) * pw), max(1.0, (v1 - v0) * ph))
        p.drawPixmap(dst, self._pm, src)


class _PhotoScanWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(list)

    def __init__(self, paths: List[Path]) -> None:
        super().__init__()
        self.paths = paths
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        total = len(self.paths)
        results: List[Optional[PhotoItem]] = [None] * total
        done_n = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            fut_map = {pool.submit(build_photo_item, p): idx for idx, p in enumerate(self.paths)}
            for fut in as_completed(fut_map):
                if self._cancel:
                    break
                idx = fut_map[fut]
                try:
                    results[idx] = fut.result()
                except Exception:
                    pass
                done_n += 1
                self.progress.emit(done_n, total, f"Đang đọc {self.paths[idx].name}")
        self.done.emit([r for r in results if r is not None])


class _BatchPhotoExportWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(int, list)

    def __init__(self, items: List[PhotoItem], out_dir: Path, ext: str) -> None:
        super().__init__()
        self.items = items
        self.out_dir = out_dir
        self.ext = ext

    def run(self) -> None:
        ok_n = 0
        errs: List[str] = []
        total = len(self.items)
        for idx, it in enumerate(self.items, start=1):
            self.progress.emit(idx, total, f"Đang xuất ({idx}/{total}): {it.filename}")
            out_p = self.out_dir / f"{it.file_path.stem}{self.ext}"
            ok, msg = export_photo_with_rotation(it, out_p)
            if ok:
                ok_n += 1
            else:
                errs.append(msg)
        self.done.emit(ok_n, errs)


class PhotoStudioDialog(QDialog):
    """Unified Batch Photo Preview, Multi-Layout (Grid / Horizontal / Vertical), 90° Rotation & RAW/HEIC Studio."""

    open_color_match_requested = Signal(list, object)  # (List[PhotoItem], current PhotoItem)

    def __init__(
        self,
        default_dir: Optional[Path] = None,
        initial_paths: Optional[List[Path]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("v-Lap V1.1 — 📸 Studio Ảnh Hàng Loạt (Camera RAW · Phone HEIC/AVIF · Kéo thả trực tiếp)")
        self.resize(1460, 880)

        self.default_dir = default_dir or Path.home()
        self.all_photos: List[PhotoItem] = []
        self.filtered_photos: List[PhotoItem] = []
        self.current_photo: Optional[PhotoItem] = None
        self.layout_mode: str = "horizontal"  # grid | horizontal | vertical
        self._worker = None

        self.setAcceptDrops(True)
        self._build_ui()
        self._apply_layout_mode("horizontal" if initial_paths and len(initial_paths) <= 4 else "grid")
        if initial_paths:
            QTimer.singleShot(0, lambda: self.append_photo_paths(initial_paths))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # ==================== TOP TOOLBAR ====================
        top = QFrame()
        top.setStyleSheet("background:#181B22; border:1px solid #262B36; border-radius:8px;")
        t_lay = QHBoxLayout(top)
        t_lay.setContentsMargins(10, 7, 10, 7)
        t_lay.setSpacing(7)

        btn_folder = QPushButton("📂 Mở thư mục ảnh")
        btn_folder.setObjectName("PrimaryBtn")
        btn_folder.clicked.connect(self._open_folder)

        btn_files = QPushButton("🖼 Mở nhiều file ảnh (RAW/HEIC/JPG)...")
        btn_files.clicked.connect(self._open_multiple_files)

        self.chk_rec = QCheckBox("Thư mục con")
        self.chk_rec.setChecked(False)

        t_lay.addWidget(btn_folder)
        t_lay.addWidget(btn_files)
        t_lay.addWidget(self.chk_rec)
        t_lay.addSpacing(10)

        # 3 Layout Mode Switcher Buttons (Grid / Horizontal / Vertical)
        lbl_ly = QLabel("Hiển thị:")
        lbl_ly.setStyleSheet("color:#9CA3AF; font-weight:600; border:none;")
        t_lay.addWidget(lbl_ly)

        self.btn_mode_grid = QPushButton("⊞ Lưới")
        self.btn_mode_horiz = QPushButton("▬ Ngang")
        self.btn_mode_vert = QPushButton("▮ Dọc")
        for m, b in (("grid", self.btn_mode_grid), ("horizontal", self.btn_mode_horiz), ("vertical", self.btn_mode_vert)):
            b.setObjectName("TabBtn")
            b.clicked.connect(lambda _=False, mode=m: self._apply_layout_mode(mode))
            t_lay.addWidget(b)

        # Grid zoom slider
        self.sl_zoom = QSlider(Qt.Horizontal)
        self.sl_zoom.setRange(150, 340)
        self.sl_zoom.setValue(220)
        self.sl_zoom.setFixedWidth(90)
        self.sl_zoom.setToolTip("Cỡ ảnh trên lưới")
        self.sl_zoom.valueChanged.connect(lambda v: self.layout_mode == "grid" and self.browser.set_layout_mode("grid", v))
        t_lay.addWidget(self.sl_zoom)

        t_lay.addSpacing(8)

        # 90-Degree Rotation Buttons
        btn_rot_l = QPushButton("↺ Xoay trái 90° (L)")
        btn_rot_l.clicked.connect(lambda: self._rotate_selected(-90))
        btn_rot_r = QPushButton("↻ Xoay phải 90° (R)")
        btn_rot_r.clicked.connect(lambda: self._rotate_selected(90))
        btn_rot_180 = QPushButton("⇅ 180°")
        btn_rot_180.clicked.connect(lambda: self._rotate_selected(180))
        t_lay.addWidget(btn_rot_l)
        t_lay.addWidget(btn_rot_r)
        t_lay.addWidget(btn_rot_180)
        t_lay.addStretch()

        self.lbl_count = QLabel("0 ảnh")
        self.lbl_count.setStyleSheet("color:#38BDF8; font-weight:700; border:none;")
        t_lay.addWidget(self.lbl_count)
        root.addWidget(top)

        # ==================== FILTER BAR ====================
        fbar = QHBoxLayout()
        fbar.setSpacing(6)
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("🔍 Tìm tên ảnh, đuôi RAW (ARW, CR3, NEF, RAF, DNG, HEIC)...")
        self.ed_search.textChanged.connect(self._apply_filters)

        self.combo_fmt = QComboBox()
        self.combo_fmt.addItem("Định dạng: Tất cả", "all")
        self.combo_fmt.addItem("Chỉ Camera RAW (ARW/CR3/NEF/RAF/DNG...)", "RAW")
        self.combo_fmt.addItem("Ảnh Điện thoại (HEIC / HEIF / AVIF)", "HEIC/AVIF")
        self.combo_fmt.addItem("Ảnh phổ biến (JPG / PNG / TIF / WEBP)", "JPG/PNG/TIF")
        self.combo_fmt.currentIndexChanged.connect(self._apply_filters)

        self.combo_ori = QComboBox()
        self.combo_ori.addItem("Chiều ảnh: Tất cả", "all")
        self.combo_ori.addItem("Ảnh Ngang (Landscape)", "Ngang")
        self.combo_ori.addItem("Ảnh Dọc (Portrait)", "Dọc")
        self.combo_ori.addItem("Ảnh Vuông (Square)", "Vuông")
        self.combo_ori.currentIndexChanged.connect(self._apply_filters)

        self.combo_state = QComboBox()
        self.combo_state.addItem("Trạng thái: Tất cả", "all")
        self.combo_state.addItem("✓ Đã chọn (Picked)", "picked")
        self.combo_state.addItem("★ 3 sao trở lên", "stars3")
        self.combo_state.addItem("↻ Đã xoay góc", "rotated")
        self.combo_state.currentIndexChanged.connect(self._apply_filters)

        btn_sel_all = QPushButton("Chọn tất cả (Ctrl+A)")
        btn_sel_all.clicked.connect(lambda: self.browser.selectAll())

        fbar.addWidget(self.ed_search, 1)
        fbar.addWidget(self.combo_fmt)
        fbar.addWidget(self.combo_ori)
        fbar.addWidget(self.combo_state)
        fbar.addWidget(btn_sel_all)
        root.addLayout(fbar)

        # ==================== MAIN DYNAMIC WORKSPACE (SPLITTER) ====================
        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.setHandleWidth(6)

        self.preview_container = QWidget()
        pc_lay = QVBoxLayout(self.preview_container)
        pc_lay.setContentsMargins(0, 0, 0, 0)
        pc_lay.setSpacing(4)
        self.preview_canvas = LargePreviewCanvas()

        # Preview info + Zoom In/Out bar
        p_info_row = QHBoxLayout()
        p_info_row.setContentsMargins(2, 0, 2, 0)
        p_info_row.setSpacing(5)
        self.lbl_preview_info = QLabel("Chưa chọn ảnh")
        self.lbl_preview_info.setStyleSheet("color:#9CA3AF; font-size:11px; padding:2px 4px;")

        btn_pz_out = QPushButton("🔍 −")
        btn_pz_out.setFixedHeight(23)
        btn_pz_out.clicked.connect(lambda: self.preview_canvas.zoom_out())
        btn_pz_fit = QPushButton("Fit")
        btn_pz_fit.setFixedHeight(23)
        btn_pz_fit.clicked.connect(lambda: self.preview_canvas.zoom_fit())
        btn_pz_100 = QPushButton("100%")
        btn_pz_100.setFixedHeight(23)
        btn_pz_100.clicked.connect(lambda: self.preview_canvas.zoom_100())
        btn_pz_200 = QPushButton("200%")
        btn_pz_200.setFixedHeight(23)
        btn_pz_200.clicked.connect(lambda: self.preview_canvas.zoom_200())
        btn_pz_in = QPushButton("🔍 +")
        btn_pz_in.setFixedHeight(23)
        btn_pz_in.clicked.connect(lambda: self.preview_canvas.zoom_in())
        self.lbl_p_zoom = QLabel("Fit")
        self.lbl_p_zoom.setStyleSheet("color:#38BDF8; font-size:11px; font-weight:700; min-width:58px;")
        self.preview_canvas.zoom_changed.connect(lambda _s, _f: self.lbl_p_zoom.setText(self.preview_canvas.current_zoom_label()))

        p_info_row.addWidget(self.lbl_preview_info, 1)
        for bw in (btn_pz_out, btn_pz_fit, btn_pz_100, btn_pz_200, btn_pz_in, self.lbl_p_zoom):
            p_info_row.addWidget(bw)

        pc_lay.addWidget(self.preview_canvas, 1)
        pc_lay.addLayout(p_info_row)

        self.browser = PhotoBrowserView()
        self.browser.photo_selected.connect(self._on_photo_selected)
        self.browser.doubleClicked.connect(lambda _idx: self.layout_mode == "grid" and self._apply_layout_mode("horizontal"))
        self.browser.rotate_requested.connect(self._rotate_selected)
        self.browser.pick_requested.connect(self._toggle_pick_selected)
        self.browser.reject_requested.connect(self._toggle_reject_selected)
        self.browser.rate_requested.connect(self._rate_selected)

        self.splitter.addWidget(self.preview_container)
        self.splitter.addWidget(self.browser)
        root.addWidget(self.splitter, 1)

        # ==================== BOTTOM ACTION BAR ====================
        bot = QHBoxLayout()
        bot.setSpacing(8)

        btn_pick = QPushButton("✓ Chọn (Space)")
        btn_pick.setObjectName("SuccessBtn")
        btn_pick.clicked.connect(self._toggle_pick_selected)

        btn_reject = QPushButton("✕ Loại (X)")
        btn_reject.setObjectName("DangerBtn")
        btn_reject.clicked.connect(self._toggle_reject_selected)

        btn_trash = QPushButton("🗑 Đưa ảnh Loại vào Thùng rác")
        btn_trash.clicked.connect(self._trash_rejected)

        btn_color = QPushButton("🎨 Chỉnh màu Capture One / 19 Film...")
        btn_color.setStyleSheet("background:#6D28D9; border:1px solid #8B5CF6; color:#FFFFFF;")
        btn_color.clicked.connect(self._send_to_color_studio)

        btn_ai_up = QPushButton("✨ AI Upscale 2x / 4x (GPU)...")
        btn_ai_up.setStyleSheet("background:#7C3AED; border:1px solid #A78BFA; color:#FFFFFF; font-weight:700;")
        btn_ai_up.setToolTip("Phóng đại & tăng nét 2x/4x cho 1 hoặc hàng loạt ảnh bằng Local AI Real-ESRGAN CUDA")
        btn_ai_up.clicked.connect(self._ai_upscale_selected_batch)

        self.combo_out_fmt = QComboBox()
        self.combo_out_fmt.addItem("Xuất .JPG (96%)", ".jpg")
        self.combo_out_fmt.addItem("Xuất .PNG (Lossless)", ".png")
        self.combo_out_fmt.addItem("Xuất .TIFF (16/8-bit)", ".tif")

        btn_export = QPushButton("💾 Xuất hàng loạt (RAW/HEIC)...")
        btn_export.setObjectName("PrimaryBtn")
        btn_export.clicked.connect(self._export_selected_batch)

        bot.addWidget(btn_pick)
        bot.addWidget(btn_reject)
        bot.addWidget(btn_trash)
        bot.addStretch()
        bot.addWidget(btn_color)
        bot.addWidget(btn_ai_up)
        bot.addWidget(self.combo_out_fmt)
        bot.addWidget(btn_export)
        root.addLayout(bot)

    # ==================== LAYOUT SWITCHING (GRID / HORIZONTAL / VERTICAL) ====================
    def _apply_layout_mode(self, mode: str) -> None:
        self.layout_mode = mode
        for m, b in (("grid", self.btn_mode_grid), ("horizontal", self.btn_mode_horiz), ("vertical", self.btn_mode_vert)):
            b.setProperty("active", m == mode)
            b.style().unpolish(b)
            b.style().polish(b)

        self.sl_zoom.setVisible(mode == "grid")

        if mode == "grid":
            self.preview_container.setVisible(False)
            self.splitter.setOrientation(Qt.Vertical)
            self.browser.set_layout_mode("grid", self.sl_zoom.value())
        elif mode == "horizontal":
            self.preview_container.setVisible(True)
            self.splitter.setOrientation(Qt.Vertical)
            # Preview on TOP, Horizontal Filmstrip on BOTTOM
            if self.splitter.widget(0) is not self.preview_container:
                self.splitter.insertWidget(0, self.preview_container)
            self.browser.set_layout_mode("horizontal")
            self.splitter.setSizes([560, 175])
        elif mode == "vertical":
            self.preview_container.setVisible(True)
            self.splitter.setOrientation(Qt.Horizontal)
            # Vertical Filmstrip on LEFT, Large Preview on RIGHT
            if self.splitter.widget(0) is not self.browser:
                self.splitter.insertWidget(0, self.browser)
            self.browser.set_layout_mode("vertical")
            self.splitter.setSizes([255, 1150])

        if self.current_photo and mode != "grid":
            self._update_large_preview(self.current_photo)

    # ==================== LOADING PHOTOS ====================
    def _open_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa Ảnh (RAW / HEIC / JPG / PNG)", str(self.default_dir))
        if not chosen:
            return
        self.default_dir = Path(chosen)
        paths = scan_photo_files(self.default_dir, recursive=self.chk_rec.isChecked())
        if not paths:
            QMessageBox.information(self, "Không tìm thấy ảnh", f"Không tìm thấy file ảnh nào trong:\n{chosen}")
            return
        self._load_paths(paths, append=False)

    def _open_multiple_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Chọn hàng loạt Ảnh (Điện thoại + Máy ảnh RAW)", str(self.default_dir), PHOTO_FILE_DIALOG_FILTER
        )
        if not files:
            return
        paths = [Path(f) for f in files]
        self.default_dir = paths[0].parent
        self._load_paths(paths, append=bool(self.all_photos))

    # ==================== DIRECT DRAG & DROP (APPEND WITHOUT RELOADING!) ====================
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if has_droppable_media(event.mimeData(), allow_videos=False, allow_photos=True, allow_folders=True):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        payload = extract_dropped_payload(
            event.mimeData(),
            expand_folders=True,
            recursive=self.chk_rec.isChecked(),
        )
        if not payload.photos:
            event.ignore()
            return
        event.acceptProposedAction()
        self.append_photo_paths(payload.photos)

    def append_photo_paths(self, paths: List[Path]) -> None:
        """Decode ONLY newly dropped/added photo files and append without reloading already-loaded photos!"""
        existing_map = {}
        for p in self.all_photos:
            try:
                existing_map[p.file_path.resolve()] = p
            except Exception:
                existing_map[p.file_path] = p

        new_paths: List[Path] = []
        first_existing: Optional[PhotoItem] = None
        for raw in paths:
            try:
                key = raw.resolve()
            except Exception:
                key = raw
            if key in existing_map:
                if first_existing is None:
                    first_existing = existing_map[key]
            else:
                new_paths.append(raw)

        if not new_paths:
            if first_existing is not None:
                self._focus_photo(first_existing)
            return

        self.default_dir = new_paths[0].parent
        self._load_paths(new_paths, append=True, focus_first_new=True)

    def _focus_photo(self, target: PhotoItem) -> None:
        try:
            row = self.filtered_photos.index(target)
        except ValueError:
            row = -1
        if row >= 0:
            idx = self.browser.photo_model.index(row, 0)
            self.browser.setCurrentIndex(idx)
            self.browser.scrollTo(idx)
            self._on_photo_selected(target)

    def _load_paths(self, paths: List[Path], append: bool = False, focus_first_new: bool = False) -> None:
        dlg = ProgressDialog(f"Đang nạp nhanh {len(paths)} ảnh mới (RAW / HEIC / JPG)...", self)
        self._worker = _PhotoScanWorker(paths)
        self._worker.progress.connect(dlg.update_progress)
        dlg.cancel_requested.connect(self._worker.cancel)

        def on_done(items: List[PhotoItem]) -> None:
            dlg.accept()
            first_new: Optional[PhotoItem] = None
            if append:
                existing = {p.file_path for p in self.all_photos}
                for it in items:
                    if it.file_path not in existing:
                        if first_new is None:
                            first_new = it
                        self.all_photos.append(it)
            else:
                self.all_photos = items
                first_new = items[0] if items else None
            self._apply_filters()
            if focus_first_new and first_new is not None:
                self._focus_photo(first_new)

        self._worker.done.connect(on_done)
        self._worker.start()
        dlg.exec()

    # ==================== FILTERING, PREVIEW & 90-DEG ROTATION ====================
    def _apply_filters(self) -> None:
        q = self.ed_search.text().strip().lower()
        fmt = str(self.combo_fmt.currentData() or "all")
        ori = str(self.combo_ori.currentData() or "all")
        st = str(self.combo_state.currentData() or "all")

        matched: List[PhotoItem] = []
        for p in self.all_photos:
            if q and q not in p.filename.lower() and q not in p.format_ext.lower() and q not in p.camera_info.lower():
                continue
            if fmt != "all" and p.format_group != fmt:
                continue
            if ori != "all" and p.orientation != ori:
                continue
            if st == "picked" and not p.picked:
                continue
            if st == "stars3" and p.rating < 3:
                continue
            if st == "rotated" and p.rotation_deg % 360 == 0:
                continue
            matched.append(p)

        self.filtered_photos = matched
        self.browser.photo_model.set_items(matched)
        picked_n = sum(1 for x in self.all_photos if x.picked)
        self.lbl_count.setText(f"{len(matched)} / {len(self.all_photos)} ảnh · ✓ {picked_n}")
        if matched:
            self.browser.setCurrentIndex(self.browser.photo_model.index(0, 0))
            self._on_photo_selected(matched[0])
        else:
            self.current_photo = None
            self.preview_canvas.set_pixmap_full(None)
            self.lbl_preview_info.setText("Không có ảnh nào khớp bộ lọc")

    def _on_photo_selected(self, item: PhotoItem) -> None:
        self.current_photo = item
        if self.layout_mode != "grid":
            self._update_large_preview(item)

    def _update_large_preview(self, item: PhotoItem, reset_zoom: bool = True) -> None:
        im = load_photo_pil(item.file_path, max_dim=2400, fast_raw_preview=True, rotation_deg=item.rotation_deg)
        self.preview_canvas.set_pixmap_full(_pil_to_pixmap(im), reset_zoom=reset_zoom)
        ew, eh = item.effective_size
        stars = "★" * item.rating if item.rating > 0 else "Chưa chấm sao"
        rot = f" · Đã xoay {item.rotation_deg}°" if item.rotation_deg % 360 != 0 else ""
        self.lbl_preview_info.setText(
            f"{item.filename}  |  {item.format_ext} ({item.camera_info})  |  {ew}×{eh} ({item.orientation})  |  {item.file_size_mb:.2f} MB  |  {stars}{rot}"
        )

    def _rotate_selected(self, delta_deg: int) -> None:
        items, rows = self.browser.selected_items_and_rows()
        if not items:
            return
        for it in items:
            it.rotation_deg = (it.rotation_deg + delta_deg) % 360
        self.browser.photo_model.notify_rows(rows)
        if self.current_photo in items and self.layout_mode != "grid":
            self._update_large_preview(self.current_photo)

    def _toggle_pick_selected(self) -> None:
        items, rows = self.browser.selected_items_and_rows()
        if not items:
            return
        for it in items:
            it.picked = not it.picked
            if it.picked:
                it.rejected = False
        self.browser.photo_model.notify_rows(rows)
        picked_n = sum(1 for x in self.all_photos if x.picked)
        self.lbl_count.setText(f"{len(self.filtered_photos)} / {len(self.all_photos)} ảnh · ✓ {picked_n}")

    def _toggle_reject_selected(self) -> None:
        items, rows = self.browser.selected_items_and_rows()
        if not items:
            return
        for it in items:
            it.rejected = not it.rejected
            if it.rejected:
                it.picked = False
        self.browser.photo_model.notify_rows(rows)

    def _rate_selected(self, stars: int) -> None:
        items, rows = self.browser.selected_items_and_rows()
        if not items:
            return
        for it in items:
            it.rating = max(0, min(5, stars))
        self.browser.photo_model.notify_rows(rows)
        if self.current_photo in items and self.layout_mode != "grid":
            self._update_large_preview(self.current_photo)

    def _trash_rejected(self) -> None:
        targets = [p for p in self.all_photos if p.rejected]
        if not targets:
            QMessageBox.information(self, "Chưa có ảnh Loại", "Hãy nhấn phím X trên các ảnh muốn loại trước.")
            return
        ans = QMessageBox.warning(
            self, "Xác nhận đưa vào Thùng rác", f"Chuyển {len(targets)} ảnh đã đánh dấu Loại vào Thùng rác Windows?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if ans != QMessageBox.Yes:
            return
        ok = 0
        for p in targets:
            try:
                if p.file_path.exists():
                    send2trash(str(p.file_path))
                    ok += 1
            except Exception:
                pass
        self.all_photos = [p for p in self.all_photos if p.file_path.exists()]
        self._apply_filters()
        QMessageBox.information(self, "Hoàn tất", f"Đã chuyển an toàn {ok} ảnh vào Thùng rác.")

    def _export_selected_batch(self) -> None:
        picked = [p for p in self.all_photos if p.picked]
        sel, _ = self.browser.selected_items_and_rows()
        targets = picked if picked else (sel if len(sel) > 1 else list(self.filtered_photos))
        if not targets:
            QMessageBox.information(self, "Chưa có ảnh", "Hãy mở ảnh trước khi xuất.")
            return
        dest = QFileDialog.getExistingDirectory(self, f"Chọn thư mục xuất {len(targets)} ảnh (giữ nguyên góc xoay 90°)", str(self.default_dir))
        if not dest:
            return
        ext = str(self.combo_out_fmt.currentData() or ".jpg")
        dlg = ProgressDialog(f"Đang giải mã & xuất {len(targets)} ảnh...", self)
        self._worker = _BatchPhotoExportWorker(targets, Path(dest), ext)
        self._worker.progress.connect(dlg.update_progress)

        def on_done(ok_n: int, errs: list) -> None:
            dlg.accept()
            QMessageBox.information(
                self,
                "Hoàn tất xuất ảnh",
                f"Đã xuất {ok_n}/{len(targets)} ảnh (đã áp dụng góc xoay & giải mã RAW/HEIC) tại:\n{dest}"
                + (f"\nLỗi ({len(errs)}): " + "; ".join(errs[:3]) if errs else ""),
            )

        self._worker.done.connect(on_done)
        self._worker.start()
        dlg.exec()

    def _send_to_color_studio(self) -> None:
        picked = [p for p in self.all_photos if p.picked]
        sel, _ = self.browser.selected_items_and_rows()
        targets = picked if picked else (sel if len(sel) > 1 else list(self.filtered_photos))
        if not targets:
            QMessageBox.information(self, "Chưa có ảnh", "Hãy mở ảnh trước khi chuyển sang Color Match Studio.")
            return
        cur = self.current_photo if self.current_photo in targets else targets[0]
        self.open_color_match_requested.emit(targets, cur)

    def _ai_upscale_selected_batch(self) -> None:
        picked = [p for p in self.all_photos if p.picked]
        sel, _ = self.browser.selected_items_and_rows()
        targets = picked if picked else (sel if sel else list(self.filtered_photos))
        if not targets:
            QMessageBox.information(self, "Chưa có ảnh", "Hãy mở và chọn ảnh trước khi chạy AI Upscale 2x / 4x.")
            return

        is_batch = len(targets) > 1
        src_sz = targets[0].effective_size if not is_batch else None
        title = (
            f"AI Upscale ảnh: {targets[0].filename}"
            if not is_batch
            else f"AI Upscale hàng loạt {len(targets)} ảnh (RAW / HEIC / JPG — giữ nguyên góc xoay 90°)"
        )
        default_out = (
            self.default_dir / "_AI_Upscaled"
            if is_batch
            else targets[0].file_path.with_name(f"{targets[0].file_path.stem}_AI2x.jpg")
        )
        cfg_dlg = AIUpscaleDialog(
            title_summary=title,
            src_size=src_sz,
            is_batch=is_batch,
            default_output=default_out,
            allow_preview_only=False,
            parent=self,
        )
        if not cfg_dlg.exec():
            return
        cfg = cfg_dlg.get_config()

        if is_batch:
            out_dir = cfg["save_path"]
            dlg = ProgressDialog(f"Đang chạy Local AI Upscale {cfg['scale']}x cho {len(targets)} ảnh...", self)
            self._worker = AIUpscaleBatchWorker(
                items=targets,
                out_dir=out_dir,
                scale=cfg["scale"],
                ext=cfg["ext"],
                detail_blend=cfg["detail_blend"],
                use_gpu=cfg["use_gpu"],
            )
            self._worker.progress.connect(dlg.update_progress)
            dlg.cancel_requested.connect(self._worker.cancel)

            def on_batch_done(ok_n: int, errs: list) -> None:
                dlg.accept()
                QMessageBox.information(
                    self,
                    f"Hoàn tất Local AI Upscale {cfg['scale']}x",
                    f"Đã nâng độ phân giải {cfg['scale']}x thành công {ok_n}/{len(targets)} ảnh tại:\n{out_dir}"
                    + (f"\n\nLỗi ({len(errs)}): " + "; ".join(errs[:3]) if errs else ""),
                )

            self._worker.done.connect(on_batch_done)
            self._worker.start()
            dlg.exec()
        else:
            from core.photo_io import load_photo_rgb_u8
            from ui.upscale_dialog import AIUpscaleArrayWorker

            it = targets[0]
            rgb = load_photo_rgb_u8(it.file_path, max_dim=None, fast_raw_preview=False, rotation_deg=it.rotation_deg)
            if rgb is None:
                QMessageBox.critical(self, "Lỗi đọc ảnh", f"Không thể giải mã ảnh: {it.filename}")
                return
            dlg = ProgressDialog(f"Đang chạy Local AI Upscale {cfg['scale']}x: {it.filename}...", self)
            self._worker = AIUpscaleArrayWorker(
                rgb_u8=rgb,
                scale=cfg["scale"],
                detail_blend=cfg["detail_blend"],
                use_gpu=cfg["use_gpu"],
                save_path=cfg["save_path"],
            )
            self._worker.progress.connect(dlg.update_progress)
            dlg.cancel_requested.connect(self._worker.cancel)

            def on_one_done(ok: bool, msg: str, _arr) -> None:
                dlg.accept()
                if ok:
                    QMessageBox.information(self, f"Hoàn tất Local AI Upscale {cfg['scale']}x", msg)
                else:
                    QMessageBox.critical(self, "Lỗi AI Upscale", msg)

            self._worker.done.connect(on_one_done)
            self._worker.start()
            dlg.exec()
