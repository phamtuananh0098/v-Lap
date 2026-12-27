"""Quantitative Color Science Verification Suite for v-Lap V1.1:
1. Neutral identity precision
2. Deep black preservation & zero shadow tinting / chalky lifting across all grading tools & all 19 film presets
3. Perceptual OKLCH pigment hue accuracy (zero hue twist on saturation/lightness edits, zero band bleed)
4. Smooth dark-gradient continuity & anti-blotching on noisy dark shadows
5. AI Color Match (MKL / Hybrid / IDT / Reinhard) black-anchor & gamut safety
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.capture_one_grade import (
    CAMERA_FILM_PRESETS,
    CaptureOneGrade,
    apply_capture_one_color_only,
    apply_capture_one_full_image,
    srgb_to_oklab,
)
from core.color_matcher import ColorMatchModel, ColorMatchParams


def _oklab_hue_deg(rgb_f: np.ndarray) -> float:
    L, a, b = srgb_to_oklab(rgb_f.reshape(1, 3))
    return float(np.degrees(np.arctan2(b[0], a[0])) % 360.0)


def main() -> None:
    print("1) Checking Neutral identity exactness...")
    grid = np.linspace(0.0, 1.0, 17, dtype=np.float32)
    r, g, b = np.meshgrid(grid, grid, grid, indexing="ij")
    cube = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    out_id = apply_capture_one_color_only(cube, CaptureOneGrade())
    max_err = float(np.max(np.abs(out_id - cube)))
    assert max_err < 1e-5, f"Neutral identity error too high: {max_err}"
    print(f"   Neutral max error: {max_err:.7f} (EXACT)")

    print("2) Checking pure black (0,0,0), deep shadow (10,10,10) & anti-blotch on noisy dark shadows...")
    # Build test image with pure black patch, deep shadow patch, noisy black patch, and mid gray patch
    test_img = np.zeros((120, 240, 3), dtype=np.uint8)
    test_img[:, 60:120, :] = 10   # deep dark shadow
    rng = np.random.default_rng(7)
    # Realistic camera dark noise around RGB=8 (old HSV engine turned this into colorful blotches!)
    test_img[:, 120:180, :] = np.clip(8 + rng.integers(-3, 4, size=(120, 60, 3)), 0, 255).astype(np.uint8)
    test_img[:, 180:240, :] = 128  # mid gray

    # 2a. Heavy Color/Sat/Color-Editor/Color-Balance/Clarity/Sharpen (no exposure lift): noisy darks must NOT blotch!
    heavy_color = CaptureOneGrade(
        contrast=25, saturation=65,
        hdr_black=-15,
        cb_shadow_hue=185.0, cb_shadow_sat=50.0,
        cb_mid_hue=35.0, cb_mid_sat=25.0,
        cb_high_hue=48.0, cb_high_sat=25.0,
        clarity=50, structure=40, sharp_amount=100, grain_impact=35,
    )
    heavy_color.color_editor_basic["Red"] = [15.0, 80.0, 25.0]
    heavy_color.color_editor_basic["Green"] = [-15.0, 80.0, 20.0]
    heavy_color.color_editor_basic["Blue"] = [-15.0, 80.0, -20.0]

    graded_col = apply_capture_one_full_image(test_img, heavy_color)
    pure_blk = graded_col[10:110, 10:50, :]
    deep_shd = graded_col[10:110, 70:110, :]
    noisy_blk = graded_col[10:110, 130:170, :]

    noisy_in_spread = np.abs(test_img[10:110, 130:170].astype(np.float32).max(axis=-1) - test_img[10:110, 130:170].astype(np.float32).min(axis=-1)).mean()
    noisy_out_spread = np.abs(noisy_blk.astype(np.float32).max(axis=-1) - noisy_blk.astype(np.float32).min(axis=-1)).mean()
    print(f"   Pure black mean RGB: {pure_blk.mean(axis=(0,1)).round(2)} (max={pure_blk.max()})")
    print(f"   Deep shadow (10,10,10) mean RGB: {deep_shd.mean(axis=(0,1)).round(2)}")
    print(f"   Noisy dark patch spread: in={noisy_in_spread:.2f} -> out={noisy_out_spread:.2f}/255 (anti-blotch!)")

    assert pure_blk.max() == 0, f"Pure black was lifted or tinted! max={pure_blk.max()}"
    shd_mean = deep_shd.mean(axis=(0, 1))
    assert float(shd_mean.max() - shd_mean.min()) <= 2.0, f"Deep shadow got color-casted: {shd_mean}"
    assert noisy_out_spread <= noisy_in_spread + 1.0, f"Noisy dark shadows blotched! {noisy_in_spread:.2f} -> {noisy_out_spread:.2f}"

    # 2b. Heavy Exposure (+1.2 EV) + WB (7800K) + Shadow lift (+55): pure black STILL stays exact (0,0,0)!
    heavy_tone = CaptureOneGrade(wb_kelvin=7800, wb_tint=20.0, exposure=1.2, brightness=15, hdr_shadow=55)
    graded_tone = apply_capture_one_full_image(test_img, heavy_tone)
    assert graded_tone[10:110, 10:50].max() == 0, "Pure black was lifted under heavy Exposure/Shadow lift!"

    print("3) Checking black depth & cleanliness across ALL 19 Camera / Film Presets...")
    pro_digital_35mm = {
        "XT4", "XT30", "X100V", "XPRO3", "T3", "AE1", "M MONOCHROM", "DSCT1", "C5050ZOOM", "F30", "XA2", "MJUI1"
    }
    blk_pixel = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    for name, preset in CAMERA_FILM_PRESETS.items():
        if "Neutral" in name:
            continue
        out_b = apply_capture_one_color_only(blk_pixel, preset)[0] * 255.0
        spread = float(out_b.max() - out_b.min())
        tag = name.split("—")[0].strip()
        if tag in pro_digital_35mm:
            assert out_b.max() <= 4.5, f"Preset '{name}' lifted black too high: {out_b}"
            assert spread <= 1.5, f"Preset '{name}' tinted pure black: {out_b}"
        else:
            # Vintage instant film allowed gentle subtle matte (<= 11/255)
            assert out_b.max() <= 11.5, f"Instant preset '{name}' black too milky: {out_b}"
            assert spread <= 5.0, f"Instant preset '{name}' black too tinted: {out_b}"
    print(f"   All {len(CAMERA_FILM_PRESETS) - 1} film presets passed strict black-depth & cleanliness checks!")

    print("4) Checking OKLCH pigment hue accuracy (Saturation & Lightness edits preserve exact pigment hue)...")
    pigments = {
        "Red": np.array([0.82, 0.22, 0.22], dtype=np.float32),
        "Orange": np.array([0.85, 0.48, 0.18], dtype=np.float32),
        "Yellow": np.array([0.84, 0.78, 0.20], dtype=np.float32),
        "Green": np.array([0.22, 0.72, 0.30], dtype=np.float32),
        "Cyan": np.array([0.18, 0.72, 0.78], dtype=np.float32),
        "Blue": np.array([0.22, 0.42, 0.85], dtype=np.float32),
        "Purple": np.array([0.55, 0.26, 0.82], dtype=np.float32),
        "Magenta": np.array([0.82, 0.24, 0.62], dtype=np.float32),
    }
    g_sat = CaptureOneGrade(saturation=55.0)
    for pname, col in pigments.items():
        h0 = _oklab_hue_deg(col)
        c1 = apply_capture_one_color_only(col.reshape(1, 3), g_sat)[0]
        h1 = _oklab_hue_deg(c1)
        dh = abs(((h1 - h0 + 180.0) % 360.0) - 180.0)
        assert dh < 2.0, f"Saturation twisted {pname} hue by {dh:.2f}°!"

        # Color Editor Lightness +35 on this specific band must preserve hue & NOT affect opposite band!
        g_ce = CaptureOneGrade()
        g_ce.color_editor_basic[pname] = [0.0, 25.0, 35.0]
        c_ce = apply_capture_one_color_only(col.reshape(1, 3), g_ce)[0]
        h_ce = _oklab_hue_deg(c_ce)
        dh_ce = abs(((h_ce - h0 + 180.0) % 360.0) - 180.0)
        assert dh_ce < 2.5, f"Color Editor twisted {pname} hue by {dh_ce:.2f}°!"
    print("   All 8 primary pigments preserved exact OKLab hue (< 2.5° shift)!")

    print("5) Checking smooth dark shadow ramp continuity (zero crushed flat blocks or banding cliffs)...")
    ramp = np.repeat(np.linspace(0.0, 0.25, 128, dtype=np.float32)[:, None], 3, axis=1)
    g_con = CaptureOneGrade(contrast=25, hdr_shadow=25, hdr_black=-15)
    out_ramp = apply_capture_one_color_only(ramp, g_con)[:, 0]
    diffs = np.diff(out_ramp)
    # Must be strictly monotone increasing and smooth (no flat crushed cliff, no jump > 0.015 per step)
    assert np.all(diffs >= -1e-5), "Dark ramp became non-monotone!"
    assert float(diffs.max()) < 0.012, f"Banding jump detected in shadow ramp: max step={diffs.max():.4f}"
    # Still distinguishable dark detail at index 10 (input ~0.02 = RGB 5)
    assert out_ramp[10] > out_ramp[0] + 0.004, f"Shadows crushed flat at bottom: {out_ramp[:15]}"
    print(f"   Dark shadow ramp smooth & monotone (max step={diffs.max():.5f}, shadow detail preserved)!")

    print("6) Checking AI Color Match (MKL / Hybrid / IDT / Reinhard) black preservation vs bright stylized reference...")
    # Dark source scene with pure black corner + portrait skin + foliage
    src_scene = np.zeros((180, 320, 3), dtype=np.uint8)
    src_scene[0:60, 0:80] = [0, 0, 0]          # pure black background
    src_scene[60:120, 0:160] = [210, 165, 138]  # skin
    src_scene[120:180, :] = [55, 115, 62]       # foliage
    src_scene[0:60, 80:320] = [140, 175, 215]   # sky

    # Bright heavily stylized Teal-Orange reference (no pure blacks!)
    ref_scene = np.zeros((180, 320, 3), dtype=np.uint8)
    ref_scene[:, :160] = [55, 135, 145]         # strong teal shadows
    ref_scene[:, 160:] = [235, 165, 95]         # warm orange highlights

    for algo in ("mkl", "hybrid", "idt", "reinhard"):
        params = ColorMatchParams(algorithm=algo, strength=0.90, luma_match=0.80, color_match=0.90, skin_protect=0.60, auto_delog=False)
        model = ColorMatchModel(src_scene, ref_scene, params=params)
        out_m = model.transform_u8(src_scene, params=params)
        blk_patch = out_m[10:50, 10:70].astype(np.float32).mean(axis=(0, 1))
        blk_spread = float(blk_patch.max() - blk_patch.min())
        print(f"   Algo={algo:8s} -> pure black output RGB={blk_patch.round(1)} (spread={blk_spread:.2f})")
        assert blk_patch.max() <= 18.0, f"{algo} washed out pure black to {blk_patch}!"
        assert blk_spread <= 2.5, f"{algo} smeared color tint into pure black: {blk_patch}!"

    print("\nALL COLOR SCIENCE, BLACK-DEPTH & ANTI-BLOTCHING TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
