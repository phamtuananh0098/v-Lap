"""Local AI Image Upscaler (2x / 4x Real-ESRGAN CUDA) Configuration Dialog & Workers."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from core.ai_upscaler import get_ai_upscaler, is_model_downloaded, upscale_photo_file
from core.photo_io import PhotoItem


def _gpu_badge_text() -> Tuple[str, bool]:
    try:
        import torch

        if torch.cuda.is_available():
            return f"⚡ GPU CUDA FP16: {torch.cuda.get_device_name(0)} (Chạy Local AI siêu tốc)", True
    except Exception:
        pass
    return "🖥 Chế độ CPU (Không phát hiện GPU CUDA — vẫn chạy Local AI chính xác)", False


class AIUpscaleArrayWorker(QThread):
    """Upscale an in-memory RGB image (e.g., after Color Grading + 90° Rotation) and optionally save to disk."""

    progress = Signal(int, int, str)
    done = Signal(bool, str, object)  # (ok, message, upscaled_rgb_or_None)

    def __init__(
        self,
        rgb_u8: np.ndarray,
        scale: int,
        detail_blend: float,
        use_gpu: bool,
        save_path: Optional[Path] = None,
        jpeg_quality: int = 96,
    ) -> None:
        super().__init__()
        self.rgb_u8 = rgb_u8
        self.scale = scale
        self.detail_blend = detail_blend
        self.use_gpu = use_gpu
        self.save_path = save_path
        self.jpeg_quality = jpeg_quality
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            oh, ow = self.rgb_u8.shape[:2]
            up_rgb, engine = get_ai_upscaler().upscale_rgb(
                self.rgb_u8,
                scale=self.scale,
                use_gpu=self.use_gpu,
                detail_blend=self.detail_blend,
                progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
                cancel_check=lambda: self._cancel,
            )
            nh, nw = up_rgb.shape[:2]
            if self.save_path is not None:
                self.save_path.parent.mkdir(parents=True, exist_ok=True)
                im = Image.fromarray(up_rgb, mode="RGB")
                ext = self.save_path.suffix.lower()
                if ext in (".jpg", ".jpeg"):
                    im.save(self.save_path, format="JPEG", quality=self.jpeg_quality, subsampling=0)
                elif ext == ".png":
                    im.save(self.save_path, format="PNG")
                elif ext in (".tif", ".tiff"):
                    im.save(self.save_path, format="TIFF")
                else:
                    im.save(self.save_path)
                msg = f"{engine}\nKích thước: {ow}×{oh} → {nw}×{nh}\nĐã lưu: {self.save_path}"
            else:
                msg = f"{engine}\nKích thước: {ow}×{oh} → {nw}×{nh}"
            self.done.emit(True, msg, up_rgb)
        except InterruptedError:
            self.done.emit(False, "Đã hủy tiến trình AI Upscale.", None)
        except Exception as exc:
            self.done.emit(False, f"Lỗi AI Upscale: {exc}", None)


class AIUpscaleBatchWorker(QThread):
    """Batch AI Upscale 2x/4x for multiple PhotoItems (decoding full-res RAW/HEIC + applying 90° rotation)."""

    progress = Signal(int, int, str)
    done = Signal(int, list)  # (ok_count, errors)

    def __init__(
        self,
        items: List[PhotoItem],
        out_dir: Path,
        scale: int,
        ext: str,
        detail_blend: float,
        use_gpu: bool,
    ) -> None:
        super().__init__()
        self.items = items
        self.out_dir = out_dir
        self.scale = scale
        self.ext = ext
        self.detail_blend = detail_blend
        self.use_gpu = use_gpu
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        ok_n = 0
        errs: List[str] = []
        total = len(self.items)
        for idx, it in enumerate(self.items, start=1):
            if self._cancel:
                break
            out_p = self.out_dir / f"{it.file_path.stem}_AI{self.scale}x{self.ext}"

            def _sub_cb(c: int, t: int, m: str) -> None:
                self.progress.emit(idx - 1, total, f"[{idx}/{total}] {it.filename} — {m}")

            ok, msg = upscale_photo_file(
                it.file_path,
                out_p,
                scale=self.scale,
                rotation_deg=it.rotation_deg,
                use_gpu=self.use_gpu,
                detail_blend=self.detail_blend,
                progress_cb=_sub_cb,
                cancel_check=lambda: self._cancel,
            )
            if ok:
                ok_n += 1
            else:
                errs.append(msg)
            self.progress.emit(idx, total, f"Hoàn tất {idx}/{total}: {it.filename}")
        self.done.emit(ok_n, errs)


class AIUpscaleDialog(QDialog):
    """Configuration dialog for Local AI Super-Resolution (2x / 4x Real-ESRGAN)."""

    def __init__(
        self,
        title_summary: str,
        src_size: Optional[Tuple[int, int]] = None,
        is_batch: bool = False,
        default_output: Optional[Path] = None,
        allow_preview_only: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("✨ Local AI Upscaler 2x / 4x (Real-ESRGAN GPU)")
        self.setMinimumWidth(540)
        self.src_size = src_size
        self.is_batch = is_batch
        self.allow_preview_only = allow_preview_only
        self.default_output = default_output or (Path.home() / "_AI_Upscaled")
        self._build_ui(title_summary)
        self._refresh_dim_preview()

    def _build_ui(self, title_summary: str) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        # Info Header Card
        card = QFrame()
        card.setStyleSheet("background:#11141B; border:1px solid #2B3140; border-radius:8px;")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(4)

        lbl_t = QLabel(f"✨ {title_summary}")
        lbl_t.setStyleSheet("font-size:13px; font-weight:700; color:#F9FAFB;")
        c_lay.addWidget(lbl_t)

        gpu_txt, has_cuda = _gpu_badge_text()
        lbl_hw = QLabel(gpu_txt)
        lbl_hw.setStyleSheet(f"color:{'#34D399' if has_cuda else '#FBBF24'}; font-size:11px; font-weight:600;")
        c_lay.addWidget(lbl_hw)

        self.lbl_dims = QLabel("")
        self.lbl_dims.setStyleSheet("color:#93C5FD; font-size:12px; font-weight:600;")
        c_lay.addWidget(self.lbl_dims)
        lay.addWidget(card)

        # Scale & Model
        lbl_sc = QLabel("Chọn hệ số phóng đại Local AI (Real-ESRGAN Plus):")
        lbl_sc.setStyleSheet("font-weight:700; color:#E5E7EB;")
        lay.addWidget(lbl_sc)

        self.combo_scale = QComboBox()
        s2_tag = " (Đã tải sẵn)" if is_model_downloaded(2) else " (~64MB tải 1 lần)"
        s4_tag = " (Đã tải sẵn)" if is_model_downloaded(4) else " (~64MB tải 1 lần)"
        self.combo_scale.addItem(f"🔍 2x Real-ESRGAN Plus — Siêu nét tự nhiên (Chân dung / RAW / In ấn){s2_tag}", 2)
        self.combo_scale.addItem(f"🚀 4x Real-ESRGAN Plus — Phục hồi chi tiết cực đại (Crop sâu / Ảnh nhỏ){s4_tag}", 4)
        self.combo_scale.currentIndexChanged.connect(self._refresh_dim_preview)
        lay.addWidget(self.combo_scale)

        # Photographic Detail Fidelity Slider
        bl_row = QHBoxLayout()
        lbl_bl = QLabel("Độ mạnh tái tạo AI (giữ vân da/film tự nhiên):")
        lbl_bl.setStyleSheet("color:#D1D5DB; font-size:11px;")
        self.lbl_blend_val = QLabel("92%")
        self.lbl_blend_val.setStyleSheet("color:#F59E0B; font-weight:700; font-size:11px;")
        bl_row.addWidget(lbl_bl)
        bl_row.addStretch()
        bl_row.addWidget(self.lbl_blend_val)
        lay.addLayout(bl_row)

        self.sl_blend = QSlider(Qt.Horizontal)
        self.sl_blend.setRange(60, 100)
        self.sl_blend.setValue(92)
        self.sl_blend.valueChanged.connect(lambda v: self.lbl_blend_val.setText(f"{v}%"))
        lay.addWidget(self.sl_blend)

        self.chk_gpu = QCheckBox("Sử dụng GPU CUDA (FP16 + Tiling 512px chống tràn VRAM)")
        self.chk_gpu.setChecked(has_cuda)
        self.chk_gpu.setEnabled(has_cuda)
        lay.addWidget(self.chk_gpu)

        # Output Format & Path
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("Định dạng lưu:"))
        self.combo_fmt = QComboBox()
        self.combo_fmt.addItem("JPEG Chất lượng cao (96% · 4:4:4)", ".jpg")
        self.combo_fmt.addItem("PNG Lossless (Không nén mất chi tiết)", ".png")
        self.combo_fmt.addItem("TIFF (Chuẩn in ấn / Photoshop)", ".tif")
        self.combo_fmt.currentIndexChanged.connect(self._on_fmt_changed)
        fmt_row.addWidget(self.combo_fmt, 1)
        lay.addLayout(fmt_row)

        self.chk_save_file = QCheckBox(
            "Lưu ảnh Upscale ra file mới" if not self.is_batch else "Thư mục lưu loạt ảnh AI Upscale:"
        )
        self.chk_save_file.setChecked(True)
        self.chk_save_file.setEnabled(self.allow_preview_only)
        self.chk_save_file.toggled.connect(self._on_save_toggled)
        lay.addWidget(self.chk_save_file)

        p_row = QHBoxLayout()
        self.ed_path = QLineEdit(str(self.default_output))
        self.btn_browse = QPushButton("Chọn...")
        self.btn_browse.clicked.connect(self._browse)
        p_row.addWidget(self.ed_path, 1)
        p_row.addWidget(self.btn_browse)
        lay.addLayout(p_row)

        self.chk_update_preview = QCheckBox("Hiển thị ngay ảnh sau Upscale lên khung xem trước để Zoom soi chi tiết")
        self.chk_update_preview.setChecked(True)
        self.chk_update_preview.setVisible(self.allow_preview_only)
        lay.addWidget(self.chk_update_preview)

        # Action Buttons
        b_row = QHBoxLayout()
        b_row.addStretch()
        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        btn_go = QPushButton("✨ Bắt đầu AI Upscale")
        btn_go.setObjectName("PrimaryBtn")
        btn_go.setStyleSheet("background:#7C3AED; border:1px solid #A78BFA; color:#FFFFFF; font-weight:700; padding:6px 16px;")
        btn_go.clicked.connect(self._on_accept)
        b_row.addWidget(btn_cancel)
        b_row.addWidget(btn_go)
        lay.addLayout(b_row)

    def _refresh_dim_preview(self) -> None:
        sc = int(self.combo_scale.currentData() or 2)
        if self.src_size and self.src_size[0] > 0 and self.src_size[1] > 0:
            w, h = self.src_size
            nw, nh = w * sc, h * sc
            mp_in = (w * h) / 1_000_000.0
            mp_out = (nw * nh) / 1_000_000.0
            self.lbl_dims.setText(f"Độ phân giải: {w}×{h} ({mp_in:.1f}MP)  →  {nw}×{nh} ({mp_out:.1f}MP · {sc}x)")
        else:
            self.lbl_dims.setText(f"Hệ số phóng đại: {sc}x Real-ESRGAN Plus (giữ nguyên góc xoay 90° đã chỉnh)")

        if not self.is_batch:
            cur = Path(self.ed_path.text().strip() or str(self.default_output))
            stem = cur.stem.replace("_AI2x", "").replace("_AI4x", "")
            ext = str(self.combo_fmt.currentData() or ".jpg")
            self.ed_path.setText(str(cur.with_name(f"{stem}_AI{sc}x{ext}")))

    def _on_fmt_changed(self) -> None:
        if not self.is_batch:
            cur = Path(self.ed_path.text().strip() or str(self.default_output))
            ext = str(self.combo_fmt.currentData() or ".jpg")
            self.ed_path.setText(str(cur.with_suffix(ext)))

    def _on_save_toggled(self, checked: bool) -> None:
        self.ed_path.setEnabled(checked)
        self.btn_browse.setEnabled(checked)

    def _browse(self) -> None:
        if self.is_batch:
            d = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu ảnh AI Upscale", self.ed_path.text())
            if d:
                self.ed_path.setText(d)
        else:
            fp, _ = QFileDialog.getSaveFileName(
                self, "Lưu ảnh AI Upscale", self.ed_path.text(), "JPEG (*.jpg);;PNG (*.png);;TIFF (*.tif)"
            )
            if fp:
                self.ed_path.setText(fp)

    def _on_accept(self) -> None:
        if self.chk_save_file.isChecked() and not self.ed_path.text().strip():
            QMessageBox.warning(self, "Thiếu đường dẫn", "Vui lòng chọn nơi lưu ảnh Upscale.")
            return
        self.accept()

    def get_config(self) -> dict:
        return {
            "scale": int(self.combo_scale.currentData() or 2),
            "detail_blend": self.sl_blend.value() / 100.0,
            "use_gpu": self.chk_gpu.isChecked(),
            "ext": str(self.combo_fmt.currentData() or ".jpg"),
            "save_path": Path(self.ed_path.text().strip()) if self.chk_save_file.isChecked() else None,
            "update_preview": self.allow_preview_only and self.chk_update_preview.isChecked(),
        }
