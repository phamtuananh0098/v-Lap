"""End-to-End Verification for:
1. Local AI Image Upscaler 2x & 4x (Pure PyTorch Real-ESRGAN x2plus & x4plus on CUDA FP16 GPU + Tiling)
2. 90-degree Photo Rotation inside Color Match Studio (synced with PhotoItem & export)
3. Interactive Zoom In/Out & Pan on SplitCompareWidget (including 1x Before vs 2x AI After alignment)
4. Zoom In/Out & Batch AI Upscale in PhotoStudioDialog
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ai_upscaler import get_ai_upscaler, upscale_photo_file
from core.photo_io import build_photo_item


def _make_detailed_test_image(w: int = 321, h: int = 201) -> np.ndarray:
    """Create a rich synthetic photo with crisp geometric edges, gradients, and fine textures."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.clip(40 + 180 * (xx / w) + 25 * np.sin(xx * 0.25), 0, 255)
    g = np.clip(60 + 140 * (yy / h) + 20 * np.cos(yy * 0.22), 0, 255)
    b = np.clip(120 + 90 * np.sin((xx + yy) * 0.05), 0, 255)
    img = np.stack([r, g, b], axis=-1).astype(np.uint8)
    cv2.rectangle(img, (30, 30), (130, 120), (245, 220, 180), -1)
    cv2.circle(img, (215, 100), 48, (35, 185, 225), -1)
    cv2.putText(img, "v-Lap AI", (38, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 30, 40), 2, cv2.LINE_AA)
    return img


def main() -> None:
    upscaler = get_ai_upscaler()

    with tempfile.TemporaryDirectory(prefix="vlap_upscale_test_") as tmp:
        root = Path(tmp)
        src_odd = _make_detailed_test_image(321, 201)
        src_even = _make_detailed_test_image(320, 200)
        jpg_path = root / "sample_photo.jpg"
        Image.fromarray(src_even).save(jpg_path, quality=95)

        print("1) Testing Local AI Upscaler 2x (Real-ESRGAN x2plus on CUDA GPU, odd dimensions 321x201)...")
        up2, eng2 = upscaler.upscale_rgb(src_odd, scale=2, use_gpu=True, tile_size=256, detail_blend=0.92)
        print(f"   Engine 2x: {eng2} | Output shape: {up2.shape}")
        assert up2.shape == (402, 642, 3), f"Expected (402, 642, 3), got {up2.shape}"
        assert up2.dtype == np.uint8
        assert "Real-ESRGAN 2x Plus" in eng2 and "CUDA" in eng2, f"Expected CUDA Real-ESRGAN 2x, got {eng2}"

        print("2) Testing Local AI Upscaler 4x (Real-ESRGAN x4plus on CUDA GPU, 321x201 -> 1284x804)...")
        up4, eng4 = upscaler.upscale_rgb(src_odd, scale=4, use_gpu=True, tile_size=256, detail_blend=0.92)
        print(f"   Engine 4x: {eng4} | Output shape: {up4.shape}")
        assert up4.shape == (804, 1284, 3), f"Expected (804, 1284, 3), got {up4.shape}"
        assert up4.dtype == np.uint8
        assert "Real-ESRGAN 4x Plus" in eng4 and "CUDA" in eng4, f"Expected CUDA Real-ESRGAN 4x, got {eng4}"

        print("3) Testing upscale_photo_file() with 90-degree rotation + 2x AI Upscale...")
        out_rot_up = root / "sample_rot90_AI2x.png"
        ok, msg = upscale_photo_file(jpg_path, out_rot_up, scale=2, rotation_deg=90, use_gpu=True)
        print(f"   {msg}")
        assert ok and out_rot_up.exists(), msg
        with Image.open(out_rot_up) as im_chk:
            assert im_chk.size == (400, 640), f"Expected rotated 2x size (400, 640), got {im_chk.size}"

        print("4) Headless Qt6 UI test: ColorMatchStudioDialog (Zoom In/Out, 90° Rotate, 1x vs 2x Split Paint)...")
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QApplication
        from ui.color_match_dialog import ColorMatchStudioDialog
        from ui.photo_studio_dialog import PhotoStudioDialog
        from ui.upscale_dialog import AIUpscaleDialog

        app = QApplication.instance() or QApplication([])
        photo_item = build_photo_item(jpg_path)

        cdlg = ColorMatchStudioDialog(clips=[], photo_items=[photo_item], initial_photo=photo_item, default_dir=root)
        cdlg.resize(1360, 840)
        app.processEvents()

        # Verify initial shape (200, 320, 3)
        assert cdlg.src_rgb is not None and cdlg.src_rgb.shape[:2] == (200, 320)

        # Zoom In / 100% / 200% / Out / Fit
        cdlg.canvas.zoom_100()
        assert cdlg.lbl_zoom_pct.text() == "100%", f"Got {cdlg.lbl_zoom_pct.text()}"
        cdlg.canvas.zoom_200()
        assert cdlg.lbl_zoom_pct.text() == "200%", f"Got {cdlg.lbl_zoom_pct.text()}"
        cdlg.canvas.zoom_in()
        assert cdlg.lbl_zoom_pct.text() == "250%", f"Got {cdlg.lbl_zoom_pct.text()}"
        cdlg.canvas.zoom_out()
        assert cdlg.lbl_zoom_pct.text() == "200%", f"Got {cdlg.lbl_zoom_pct.text()}"
        cdlg.canvas.zoom_fit()
        assert cdlg.lbl_zoom_pct.text().startswith("Fit"), f"Got {cdlg.lbl_zoom_pct.text()}"

        # Paint SplitCompareWidget at 200% zoom with 1x Before vs 2x AI Upscaled After!
        cdlg.canvas.set_images(src_odd, up2, after_badge="AI UPSCALE 2x")
        cdlg.canvas.zoom_200()
        pm_split = QPixmap(640, 420)
        cdlg.canvas.resize(640, 420)
        cdlg.canvas.render(pm_split)
        cdlg.canvas.set_side_by_side(True)
        cdlg.canvas.render(pm_split)
        cdlg.canvas.set_side_by_side(False)

        # Verify 90-degree rotation & sync with PhotoItem
        cdlg._load_photo_item(photo_item)
        cdlg._rotate_source(90)
        assert cdlg.src_photo_rotation == 90
        assert photo_item.rotation_deg == 90
        assert cdlg.src_rgb.shape[:2] == (320, 200), f"Expected (320, 200) after +90°, got {cdlg.src_rgb.shape}"
        full_graded = cdlg._build_fullres_graded_rgb()
        assert full_graded is not None and full_graded.shape[:2] == (320, 200)

        cdlg._rotate_source(180)
        assert cdlg.src_photo_rotation == 270 and photo_item.rotation_deg == 270
        cdlg._rotate_source(90)
        assert cdlg.src_photo_rotation == 0 and photo_item.rotation_deg == 0
        assert cdlg.src_rgb.shape[:2] == (200, 320)

        print("5) Headless Qt6 UI test: PhotoStudioDialog (Zoomable Preview) & AIUpscaleDialog...")
        pdlg = PhotoStudioDialog(default_dir=root)
        pdlg.all_photos = [photo_item]
        pdlg._apply_filters()
        pdlg._apply_layout_mode("horizontal")
        app.processEvents()
        pdlg.preview_canvas.resize(700, 450)
        pdlg.preview_canvas.zoom_100()
        assert pdlg.lbl_p_zoom.text() == "100%"
        pdlg.preview_canvas.zoom_200()
        assert pdlg.lbl_p_zoom.text() == "200%"
        pm_prev = QPixmap(700, 450)
        pdlg.preview_canvas.render(pm_prev)

        udlg = AIUpscaleDialog("Test Photo", src_size=(320, 200), is_batch=False, default_output=root / "out_AI2x.jpg", allow_preview_only=True)
        cfg = udlg.get_config()
        assert cfg["scale"] == 2 and cfg["use_gpu"] is True and cfg["update_preview"] is True
        udlg.combo_scale.setCurrentIndex(1)
        cfg4 = udlg.get_config()
        assert cfg4["scale"] == 4 and "1280×800" in udlg.lbl_dims.text()

        cdlg.close()
        pdlg.close()
        udlg.close()
        upscaler.release_vram()
        app.processEvents()

    print("\nALL PHOTO ZOOM, 90-DEG ROTATION & LOCAL AI UPSCALER 2x/4x CUDA TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
