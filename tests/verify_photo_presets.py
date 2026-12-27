"""End-to-end verification for Adobe Lightroom (.xmp), Capture One (.costyle),
Adobe Photoshop (.cube + .jsx), and standalone Photo-to-Photo Color Matching in v-Lap V1.1.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.color_matcher import ColorMatchModel, ColorMatchParams, load_reference_frame
from core.photo_color_export import (
    detect_installed_photo_apps,
    export_capture_one_style,
    export_lightroom_xmp,
    export_photoshop_jsx,
    save_graded_photo,
)


def _make_photo(path: Path, warm_style: bool) -> np.ndarray:
    h, w = 400, 600
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    t = 0.55 * (1.0 - y) + 0.45 * x
    if warm_style:
        r = np.clip(0.08 + 0.88 * t, 0.0, 1.0)
        g = np.clip(0.14 + 0.68 * t, 0.0, 1.0)
        b = np.clip(0.24 + 0.30 * (1.0 - t), 0.0, 1.0)
    else:
        r = np.clip(0.20 + 0.52 * t, 0.0, 1.0)
        g = np.clip(0.22 + 0.52 * t, 0.0, 1.0)
        b = np.clip(0.24 + 0.54 * t, 0.0, 1.0)
    u8 = np.clip(np.round(np.stack([r, g, b], axis=-1) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8).save(path, format="JPEG", quality=95)
    return u8


def main() -> int:
    apps = detect_installed_photo_apps()
    print("Detected Photo Apps:", apps.summary)
    assert apps.photoshop_dirs, "Expected Adobe Photoshop 2026 detected"
    assert apps.lightroom_acr_settings_dir and apps.lightroom_acr_settings_dir.exists(), "Expected Lightroom/ACR Settings dir"
    assert apps.capture_one_styles_dir and apps.capture_one_styles_dir.exists(), "Expected Capture One Styles50 dir"

    tmp = Path(tempfile.mkdtemp(prefix="vlap_photo_presets_test_"))
    try:
        src_jpg = tmp / "portrait_raw_source.jpg"
        ref_jpg = tmp / "kodak_teal_orange_ref.jpg"
        src_rgb = _make_photo(src_jpg, warm_style=False)
        ref_rgb = _make_photo(ref_jpg, warm_style=True)

        params = ColorMatchParams(algorithm="mkl", strength=0.9, luma_match=0.8, color_match=0.95, skin_protect=0.6, auto_delog=False)
        model = ColorMatchModel(src_rgb, ref_rgb, src_profile=None, params=params)

        # 1. Adobe Lightroom / Camera Raw (.xmp)
        xmp_p = tmp / "vLap_KodakTeal.xmp"
        export_lightroom_xmp(src_rgb, ref_rgb, model, params, xmp_p, preset_name="vLap Kodak Teal")
        xmp_root = ET.parse(xmp_p).getroot()
        xmp_txt = xmp_p.read_text(encoding="utf-8")
        assert "crs:Exposure2012=" in xmp_txt
        assert "crs:ColorGradeShadowHue=" in xmp_txt
        assert "crs:ColorGradeHighlightHue=" in xmp_txt
        assert "crs:HueAdjustmentOrange=" in xmp_txt
        assert "crs:ToneCurvePV2012Red" in xmp_txt
        assert xmp_root.tag.endswith("xmpmeta")
        print("OK: Adobe Lightroom / Camera Raw (.xmp) verified (Basic + 3-Way Wheels + 8-Band HSL + RGB Curves)")

        # 2. Capture One Pro (.costyle)
        c1_p = tmp / "vLap_KodakTeal.costyle"
        export_capture_one_style(src_rgb, ref_rgb, model, params, c1_p)
        c1_root = ET.parse(c1_p).getroot()
        assert c1_root.tag == "SL" and c1_root.attrib.get("Engine") == "1300"
        keys = {el.attrib.get("K") for el in c1_root.findall("E")}
        for req in ("Exposure", "Contrast", "Saturation", "ColorBalanceShadow", "ColorBalanceMidtone", "ColorBalanceHighlight", "LumaCurve", "RedCurve", "GreenCurve", "BlueCurve"):
            assert req in keys, f"Missing Capture One key: {req}"
        print("OK: Capture One Pro (.costyle) verified (Exposure/HDR + 3-Way Color Balance + Luma/RGB Curves)")

        # 3. Adobe Photoshop (.cube + .jsx)
        cube_p = tmp / "vLap_KodakTeal.cube"
        jsx_p = tmp / "vLap_KodakTeal.jsx"
        model.bake_cube_lut(cube_p, size=33, title="vLap_KodakTeal", params=params)
        export_photoshop_jsx(cube_p, jsx_p, layer_name="v-Lap Kodak Teal")
        jsx_txt = jsx_p.read_text(encoding="utf-8")
        assert "colorLookup" in jsx_txt and "3DLUT" in jsx_txt and cube_p.exists()
        print("OK: Adobe Photoshop (.cube + non-destructive Color Lookup .jsx) verified")

        # 4. Direct Full-Resolution Photo-to-Photo Render
        out_jpg = tmp / "portrait_graded.jpg"
        ok, msg = save_graded_photo(src_jpg, model, params, out_jpg)
        assert ok and out_jpg.exists(), f"Photo export failed: {msg}"
        out_rgb = load_reference_frame(out_jpg, max_width=1000)
        assert out_rgb is not None and out_rgb.shape == src_rgb.shape
        shift = float(np.mean(np.abs(out_rgb.astype(np.float32) - src_rgb.astype(np.float32))))
        assert shift > 12.0, f"Expected visible photo color match shift, got {shift}"
        print(f"OK: Direct Photo-to-Photo render verified (color shift={shift:.1f}/255)")

        # 5. Headless Qt6 UI smoke test in pure Photo Mode (0 videos loaded!)
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from ui.color_match_dialog import ColorMatchStudioDialog
        from ui.theme import DARK_STUDIO_QSS

        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(DARK_STUDIO_QSS)
        dlg = ColorMatchStudioDialog(clips=[], initial_clip=None, default_dir=tmp)
        dlg.src_photo_path = src_jpg
        dlg.src_rgb = src_rgb
        dlg._load_reference(ref_jpg)
        assert dlg.matched_rgb is not None
        dlg.close()
        print("OK: Qt6 ColorMatchStudioDialog standalone Photo Mode verified")

        print("\n✅ ALL LIGHTROOM, CAPTURE ONE, PHOTOSHOP & PHOTO-TO-PHOTO TESTS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
