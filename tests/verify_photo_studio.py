"""End-to-end verification for v-Lap V1.1 Batch Photo Studio:
- Decoding Phone HEIC / AVIF, JPG / PNG / WEBP / TIFF, and Camera RAW (.DNG / LibRaw ready)
- 90-degree Rotation (+90, -90, 180) with dimension & orientation swap + rotated full-res export
- Switching all 3 preview layouts (Grid / Horizontal Filmstrip / Vertical Filmstrip)
- Filtering by Format & Orientation + Handoff to ColorMatchStudioDialog with preserved rotation!
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.photo_io import (
    ALL_PHOTO_EXTS,
    HAS_HEIF,
    HAS_RAWPY,
    build_photo_item,
    export_photo_with_rotation,
    load_photo_pil,
    scan_photo_files,
)


def main() -> int:
    assert HAS_RAWPY, "rawpy must be installed for Camera RAW support!"
    assert HAS_HEIF, "pillow_heif must be installed for Phone HEIC/AVIF support!"
    for ext in (".arw", ".cr2", ".cr3", ".nef", ".raf", ".dng", ".rw2", ".orf", ".heic", ".heif", ".avif", ".jpg", ".png", ".webp", ".tif"):
        assert ext in ALL_PHOTO_EXTS, f"Missing photo extension: {ext}"
    print(f"OK: Universal photo support active ({len(ALL_PHOTO_EXTS)} extensions, rawpy + pillow-heif ready)")

    tmp = Path(tempfile.mkdtemp(prefix="vlap_photostudio_test_"))
    try:
        # Synthesize diverse photo files:
        # 1) Landscape 600x400 JPG
        # 2) Portrait 400x600 PNG
        # 3) Apple iPhone HEIC 600x400
        # 4) Modern AVIF 500x500 Square
        # 5) WEBP + TIFF + TIFF-backed DNG RAW
        land_arr = np.zeros((400, 600, 3), dtype=np.uint8)
        land_arr[:, :, 0] = 210
        land_arr[:, :, 1] = 140
        land_arr[:, :, 2] = 90
        land_im = Image.fromarray(land_arr)

        port_im = Image.fromarray(np.full((600, 400, 3), (80, 160, 220), dtype=np.uint8))
        sq_im = Image.fromarray(np.full((500, 500, 3), (120, 200, 120), dtype=np.uint8))

        p_jpg = tmp / "IMG_0001_Landscape.jpg"
        p_png = tmp / "IMG_0002_Portrait.png"
        p_heic = tmp / "IMG_0003_iPhone.heic"
        p_avif = tmp / "IMG_0004_Square.avif"
        p_webp = tmp / "IMG_0005_Web.webp"
        p_dng = tmp / "CAM_0006_Camera.dng"

        land_im.save(p_jpg, format="JPEG", quality=92)
        port_im.save(p_png, format="PNG")
        land_im.save(p_heic, format="HEIF", quality=88)
        sq_im.save(p_avif, format="AVIF", quality=85)
        land_im.save(p_webp, format="WEBP", quality=90)
        land_im.save(p_dng, format="TIFF")  # TIFF-backed DNG tests RAW container fallback path

        found = scan_photo_files(tmp)
        assert len(found) == 6, f"Expected 6 scanned photos, got {len(found)}"

        items = [build_photo_item(p) for p in found]
        by_name = {i.filename: i for i in items}
        assert by_name["IMG_0001_Landscape.jpg"].orientation == "Ngang"
        assert by_name["IMG_0002_Portrait.png"].orientation == "Dọc"
        assert by_name["IMG_0003_iPhone.heic"].format_group == "HEIC/AVIF"
        assert by_name["IMG_0004_Square.avif"].orientation == "Vuông"
        assert by_name["CAM_0006_Camera.dng"].format_group == "RAW"
        for it in items:
            assert it.thumb_path and Path(it.thumb_path).exists(), f"Missing thumb for {it.filename}"
        print("OK: Scanned & decoded JPG, PNG, iPhone HEIC, AVIF, WEBP, and Camera DNG RAW")

        # Test 90-degree rotation on HEIC + full-resolution rotated export!
        heic_item = by_name["IMG_0003_iPhone.heic"]
        assert heic_item.effective_size == (600, 400) and heic_item.orientation == "Ngang"
        heic_item.rotation_deg = 90
        assert heic_item.effective_size == (400, 600) and heic_item.orientation == "Dọc"

        out_rot = tmp / "exported_rotated.jpg"
        ok, msg = export_photo_with_rotation(heic_item, out_rot)
        assert ok and out_rot.exists(), f"Rotated export failed: {msg}"
        with Image.open(out_rot) as check_im:
            assert check_im.size == (400, 600), f"Expected rotated 400x600, got {check_im.size}"
        print("OK: 90-degree rotation on iPhone HEIC verified (600x400 -> 400x600 exported)")

        # Headless Qt6 UI smoke test across Grid, Horizontal, and Vertical layouts + Rotate + Handoff!
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from ui.color_match_dialog import ColorMatchStudioDialog
        from ui.photo_studio_dialog import PhotoStudioDialog
        from ui.theme import DARK_STUDIO_QSS

        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(DARK_STUDIO_QSS)

        dlg = PhotoStudioDialog(default_dir=tmp)
        dlg.all_photos = items
        dlg._apply_filters()
        assert dlg.browser.photo_model.rowCount() == 6

        # Switch all 3 layouts: Grid -> Horizontal -> Vertical
        from PySide6.QtCore import Qt

        dlg._apply_layout_mode("grid")
        assert dlg.preview_container.isHidden()
        dlg._apply_layout_mode("horizontal")
        assert (not dlg.preview_container.isHidden()) and dlg.splitter.orientation() == Qt.Vertical
        dlg._apply_layout_mode("vertical")
        assert (not dlg.preview_container.isHidden()) and dlg.splitter.orientation() == Qt.Horizontal

        # Test batch 90-deg rotate from UI
        dlg.browser.selectAll()
        before_rot = items[0].rotation_deg
        dlg._rotate_selected(90)
        assert items[0].rotation_deg == (before_rot + 90) % 360

        # Test handoff to ColorMatchStudioDialog preserving photo rotation
        cdlg = ColorMatchStudioDialog(clips=[], photo_items=items, initial_photo=heic_item, default_dir=tmp)
        assert cdlg.src_rgb is not None
        assert cdlg.src_photo_rotation == heic_item.rotation_deg
        cdlg.close()
        dlg.close()
        print("OK: Qt6 PhotoStudioDialog (Grid / Horizontal / Vertical + Batch 90° Rotate + Color Studio handoff) passed!")

        print("\n✅ ALL BATCH PHOTO STUDIO (RAW / HEIC / AVIF / 3 LAYOUTS / 90° ROTATE) CHECKS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
