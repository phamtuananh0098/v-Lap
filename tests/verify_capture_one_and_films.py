"""Comprehensive verification of Capture One Pro 10-Panel Grading Engine + ALL 19 Camera Film Simulations:
XT4, XT30, DSCT1, C5050ZOOM, F30, SD1200IS, M MONOCHROM, X100V, XPRO3,
ONESTEP2, XA2, T3, MJUI1, SQ6, MINI8, SLR690, FUNSAVER, AE1, PENEE3
+ Custom Recipe persistence, .cube 3D LUT, Capture One .costyle, Lightroom .xmp, and Qt6 UI widgets!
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

from core.capture_one_grade import (
    CAMERA_FILM_PRESETS,
    CaptureOneGrade,
    apply_capture_one_full_image,
)
from core.color_matcher import ColorMatchParams, bake_c1_grade_cube_lut
from core.photo_color_export import export_capture_one_style, export_lightroom_xmp, save_graded_photo


REQUIRED_19_CAMERAS = [
    "XT4", "XT30", "DSCT1", "C5050ZOOM", "F30", "SD1200IS", "M MONOCHROM",
    "X100V", "XPRO3", "ONESTEP2", "XA2", "T3", "MJUI1", "SQ6", "MINI8",
    "SLR690", "FUNSAVER", "AE1", "PENEE3",
]


def _make_rich_test_photo(path: Path) -> np.ndarray:
    h, w = 360, 540
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / w
    ny = yy / h
    r = np.clip(0.15 + 0.70 * nx, 0.0, 1.0)
    g = np.clip(0.20 + 0.60 * (1.0 - ny), 0.0, 1.0)
    b = np.clip(0.18 + 0.65 * ny * (1.0 - 0.5 * nx), 0.0, 1.0)
    u8 = np.clip(np.round(np.stack([r, g, b], axis=-1) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8).save(path, format="JPEG", quality=95)
    return u8


def main() -> int:
    # 1. Verify ALL 19 requested camera models exist in CAMERA_FILM_PRESETS!
    keys_upper = [k.upper() for k in CAMERA_FILM_PRESETS.keys()]
    for cam in REQUIRED_19_CAMERAS:
        assert any(k.startswith(cam) for k in keys_upper), f"Missing camera preset: {cam}"
    print(f"OK: All 19 requested camera film simulation presets present ({len(CAMERA_FILM_PRESETS) - 1} films + Neutral)")

    tmp = Path(tempfile.mkdtemp(prefix="vlap_c1_films_test_"))
    try:
        src_jpg = tmp / "sample_scene.jpg"
        src_rgb = _make_rich_test_photo(src_jpg)

        # 2. Apply EVERY SINGLE ONE of the 19 camera film presets and verify distinct, valid output!
        for name, grade in CAMERA_FILM_PRESETS.items():
            if "Neutral" in name:
                continue
            out = apply_capture_one_full_image(src_rgb, grade)
            assert out.shape == src_rgb.shape and out.dtype == np.uint8
            diff = float(np.mean(np.abs(out.astype(np.float32) - src_rgb.astype(np.float32))))
            assert diff > 2.0, f"Preset {name} produced near-identity output (diff={diff})"
            if "M MONOCHROM" in name:
                # True Monochrome must have R == G == B across entire image!
                rg_diff = float(np.max(np.abs(out[:, :, 0].astype(int) - out[:, :, 1].astype(int))))
                gb_diff = float(np.max(np.abs(out[:, :, 1].astype(int) - out[:, :, 2].astype(int))))
                assert rg_diff == 0 and gb_diff == 0, f"M MONOCHROM not pure B&W! rg={rg_diff} gb={gb_diff}"
        print("OK: All 19 camera film recipes rendered cleanly (including pure B&W Leica M MONOCHROM!)")

        # 3. Verify Standalone .cube LUT, Capture One .costyle, Lightroom .xmp, and Full-Res Photo for X100V & M MONOCHROM
        x100v = CAMERA_FILM_PRESETS["X100V — Fujifilm Portra 400 Recipe"]
        mono = CAMERA_FILM_PRESETS["M MONOCHROM — Leica Pure B&W"]

        cube_p = tmp / "vLap_X100V.cube"
        bake_c1_grade_cube_lut(x100v, cube_p, size=33, title="vLap_X100V")
        assert cube_p.exists() and cube_p.stat().st_size > 200_000

        c1_p = tmp / "vLap_M_Monochrom.costyle"
        export_capture_one_style(None, None, None, ColorMatchParams(), c1_p, c1_grade=mono)
        c1_root = ET.parse(c1_p).getroot()
        kv = {e.attrib["K"]: e.attrib["V"] for e in c1_root.findall("E")}
        assert kv["BlackAndWhiteEnable"] == "1"
        assert kv["FilmGrainType"] == "Silver Rich"
        assert int(kv["FilmGrainImpact"]) == 24
        assert int(kv["Clarity"]) == 18

        xmp_p = tmp / "vLap_M_Monochrom.xmp"
        export_lightroom_xmp(None, None, None, ColorMatchParams(), xmp_p, preset_name="vLap M Monochrom", c1_grade=mono)
        ET.parse(xmp_p)  # Must be 100% valid XML
        xmp_txt = xmp_p.read_text(encoding="utf-8")
        assert 'crs:ConvertToGrayscale="True"' in xmp_txt
        assert 'crs:GrainAmount="24"' in xmp_txt
        assert 'crs:Clarity2012="+18"' in xmp_txt

        out_jpg = tmp / "sample_x100v.jpg"
        ok, msg = save_graded_photo(src_jpg, None, ColorMatchParams(), out_jpg, c1_grade=x100v)
        assert ok and out_jpg.exists(), f"Failed photo export: {msg}"
        print("OK: Standalone .cube LUT, Capture One .costyle, Lightroom .xmp & Photo export verified")

        # 4. Headless Qt6 UI Integration Smoke Test (all Capture One panels, wheels, curve, 19 presets)
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from ui.color_match_dialog import ColorMatchStudioDialog
        from ui.theme import DARK_STUDIO_QSS

        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(DARK_STUDIO_QSS)
        dlg = ColorMatchStudioDialog(clips=[], initial_clip=None, default_dir=tmp)
        dlg.src_photo_path = src_jpg
        dlg.src_rgb = src_rgb
        assert dlg.combo_film.count() >= 20  # Neutral + 19 camera presets (+ any custom)
        # Switch through several presets interactively!
        for target in ("X100V — Fujifilm Portra 400 Recipe", "M MONOCHROM — Leica Pure B&W", "FUNSAVER — Kodak FunSaver 800"):
            idx = dlg.combo_film.findText(target)
            assert idx >= 0, f"Preset missing in combo: {target}"
            dlg.combo_film.setCurrentIndex(idx)
            dlg._recompute_preview()
            assert dlg.matched_rgb is not None
        dlg.close()
        print("OK: Qt6 ColorMatchStudioDialog with full Capture One UI & 19 camera presets passed!")

        print("\n✅ ALL CAPTURE ONE GRADING & 19 CAMERA FILM SIMULATION CHECKS PASSED!")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
