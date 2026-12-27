"""End-to-end verification for v-Lap V1.1 Personal Preset & LUT Collection Manager:
- Folder creation, multi-file import (.xmp, .cube, .costyle), nested directory import
- Fast trilinear 3D .cube LUT loading & rendering + stacking with Capture One grade
- Round-trip parsing of Lightroom .xmp and Capture One .costyle into CaptureOneGrade
- Headless Qt6 PresetLibraryPanel & ColorMatchStudioDialog integration!
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.capture_one_grade import CAMERA_FILM_PRESETS, CaptureOneGrade
from core.color_matcher import ColorMatchParams, bake_c1_grade_cube_lut
from core.photo_color_export import export_capture_one_style, export_lightroom_xmp
from core.preset_library import (
    PresetEntry,
    apply_loaded_lut_float,
    create_library_folder,
    delete_library_folder,
    import_preset_directory,
    import_preset_files,
    load_grade_from_entry,
    load_lut_file,
    parse_capture_one_style_to_grade,
    parse_lightroom_xmp_to_grade,
    scan_user_library,
)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="vlap_lib_test_"))
    created_folders = []
    try:
        # 1. Create authentic sample .cube, .xmp, and .costyle files to import into personal library
        x100v = CAMERA_FILM_PRESETS["X100V — Fujifilm Portra 400 Recipe"]
        mono = CAMERA_FILM_PRESETS["M MONOCHROM — Leica Pure B&W"]

        sample_cube = tmp / "My_Kodak2383_Look.cube"
        bake_c1_grade_cube_lut(x100v, sample_cube, size=17, title="My_Kodak2383")

        sample_xmp = tmp / "My_Lightroom_Portra.xmp"
        export_lightroom_xmp(None, None, None, ColorMatchParams(), sample_xmp, preset_name="My Lightroom Portra", c1_grade=x100v)

        sample_c1 = tmp / "My_CaptureOne_Mono.costyle"
        export_capture_one_style(None, None, None, ColorMatchParams(), sample_c1, c1_grade=mono)

        # Nested directory structure to test directory import
        pack_dir = tmp / "TestPack_vLap"
        (pack_dir / "Sony_SLog3").mkdir(parents=True)
        (pack_dir / "Wedding_XMP").mkdir(parents=True)
        shutil.copy2(sample_cube, pack_dir / "Sony_SLog3" / "SLog3_Warm.cube")
        shutil.copy2(sample_xmp, pack_dir / "Wedding_XMP" / "Bride_Creamy.xmp")

        # 2. Create custom folder & import individual files
        custom_folder = "_Test_Personal_Wedding"
        created_folders.append(custom_folder)
        create_library_folder(custom_folder)
        added, errs = import_preset_files([sample_cube, sample_xmp, sample_c1], target_folder=custom_folder)
        assert added == 3 and not errs, f"Import failed: added={added}, errs={errs}"

        # Import nested pack preserving subfolder names
        added_d, errs_d = import_preset_directory(pack_dir, base_folder_name="_Test_Pack")
        created_folders.extend(["_Test_Pack - Sony_SLog3", "_Test_Pack - Wedding_XMP"])
        assert added_d == 2 and not errs_d

        # 3. Verify folder organization in scan_user_library()
        lib = scan_user_library()
        assert custom_folder in lib and len(lib[custom_folder]) == 3
        assert "_Test_Pack - Sony_SLog3" in lib and len(lib["_Test_Pack - Sony_SLog3"]) == 1
        assert "_Test_Pack - Wedding_XMP" in lib and len(lib["_Test_Pack - Wedding_XMP"]) == 1
        print("OK: Folder-organized import (.cube, .xmp, .costyle & nested directory) verified")

        # 4. Verify fast trilinear 3D .cube LUT engine & stacking!
        lut = load_lut_file(sample_cube)
        assert lut.is_3d and lut.size == 17
        test_img = np.linspace(0.05, 0.95, 480 * 840 * 3, dtype=np.float32).reshape(480, 840, 3)
        t0 = time.monotonic()
        graded_full = apply_loaded_lut_float(test_img, lut, strength=1.0)
        dt_ms = (time.monotonic() - t0) * 1000.0
        graded_half = apply_loaded_lut_float(test_img, lut, strength=0.5)
        diff_full = float(np.mean(np.abs(graded_full - test_img)))
        diff_half = float(np.mean(np.abs(graded_half - test_img)))
        assert diff_full > 0.01 and abs(diff_half - diff_full * 0.5) < 0.005
        print(f"OK: Fast trilinear 3D .cube LUT engine verified ({dt_ms:.1f} ms @ 840x480, 50% opacity linear exact)")

        # Bake stacked .cube (Personal .cube LUT + Capture One contrast boost)
        stacked_cube = tmp / "stacked_out.cube"
        boost = CaptureOneGrade(contrast=15, wb_kelvin=6000)
        bake_c1_grade_cube_lut(boost, stacked_cube, size=33, custom_lut=lut, custom_lut_strength=0.8)
        assert stacked_cube.exists() and stacked_cube.stat().st_size > 200_000
        print("OK: Stacked .cube LUT baking (Personal .cube + Capture One tweaks) verified")

        # 5. Verify XMP & Capture One .costyle round-trip parsing back into CaptureOneGrade!
        parsed_xmp = parse_lightroom_xmp_to_grade(sample_xmp)
        assert parsed_xmp.wb_kelvin > 5600, f"Expected warm WB parsed from XMP, got {parsed_xmp.wb_kelvin}"
        assert parsed_xmp.grain_impact == 18.0
        assert parsed_xmp.cb_high_sat > 0

        parsed_c1 = parse_capture_one_style_to_grade(sample_c1)
        assert parsed_c1.bw_enabled is True
        assert parsed_c1.clarity == 18.0
        assert parsed_c1.grain_type == "Silver Rich"
        assert parsed_c1.bw_red == 24.0
        print("OK: Personal .xmp (Lightroom) and .costyle (Capture One) parsers verified")

        # 6. Headless Qt6 UI smoke test of PresetLibraryPanel inside ColorMatchStudioDialog
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from ui.color_match_dialog import ColorMatchStudioDialog
        from ui.theme import DARK_STUDIO_QSS

        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(DARK_STUDIO_QSS)
        dlg = ColorMatchStudioDialog(clips=[], initial_clip=None, default_dir=tmp)
        dlg.src_rgb = np.clip(np.round(test_img * 255.0), 0, 255).astype(np.uint8)
        # Verify custom folder appears in tree
        top_labels = [dlg.preset_library.tree.topLevelItem(i).text(0) for i in range(dlg.preset_library.tree.topLevelItemCount())]
        assert any(custom_folder in lbl for lbl in top_labels), f"Folder missing in tree: {top_labels}"
        # Trigger selecting personal .cube LUT and personal .xmp preset
        dlg._on_library_lut_selected(lut, 0.85)
        dlg._on_library_grade_selected(parsed_xmp, "[XMP] My_Lightroom_Portra")
        dlg._recompute_preview()
        assert dlg.matched_rgb is not None
        dlg.close()
        print("OK: Qt6 PresetLibraryPanel folder tree & live preview stacking verified")

        print("\n✅ ALL PERSONAL PRESET & LUT COLLECTION CHECKS PASSED!")
        return 0
    finally:
        for fn in created_folders:
            delete_library_folder(fn)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
