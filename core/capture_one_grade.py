"""Full Capture One Pro-Style Color Grading Engine + 19 Iconic Camera / Film Simulation Presets for v-Lap V1.1.

Scientifically accurate photographic color pipeline:
- IEC 61966-2-1 Linear Light processing for White Balance (luminance-preserving Kelvin/Tint)
  & Exposure (true optical EV stops + filmic highlight shoulder roll-off)
- Filmic S-Curve Contrast anchored strictly at pure black (0) and pure white (1) — zero crushed black blobs
- Luminance-Scaled, Black-Anchored HDR (Black / Shadow / Highlight / White) — lifts shadow detail cleanly
  without turning pure black into muddy gray fog
- Perceptual OKLab / OKLCH Color Space for Color Editor (8 pigment-accurate bands + Skin Tone),
  Global Saturation, and Luminance-Neutral 3-Way Color Balance with Black-Anchor Toe Protection
- Smooth Perceptual Gamut Mapping back to sRGB (constant perceptual Lightness & Hue, zero neon blotches)
- Luminance-only Spatial Filters (Clarity, Structure, Dehaze, Sharpening) to prevent color fringing & shadow blotching
- Continuous float32 pipeline (`apply_capture_one_full_image_float`) to prevent double 8-bit shadow banding

Includes 19 authentic Camera / Film Simulation presets:
XT4, XT30, DSCT1, C5050ZOOM, F30, SD1200IS, M MONOCHROM, X100V, XPRO3,
ONESTEP2, XA2, T3, MJUI1, SQ6, MINI8, SLR690, FUNSAVER, AE1, PENEE3
+ Custom user recipe save/load (~/.vlap/film_recipes/*.json).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.paths import get_app_data_dir

# (Name, Vietnamese label, perceptual OKLab hue center in degrees, swatch hex)
BASIC_COLOR_BANDS: List[Tuple[str, str, float, str]] = [
    ("Red", "Đỏ", 29.0, "#EF4444"),
    ("Orange", "Cam", 61.0, "#F97316"),
    ("Yellow", "Vàng", 109.0, "#EAB308"),
    ("Green", "Xanh lá", 143.0, "#22C55E"),
    ("Cyan", "Cyan", 195.0, "#06B6D4"),
    ("Blue", "Xanh dương", 258.0, "#3B82F6"),
    ("Purple", "Tím", 301.0, "#A855F7"),
    ("Magenta", "Hồng tím", 332.0, "#EC4899"),
]

# Perceptual hue bandwidth (sigma in degrees) per band for smooth C2 Gaussian transitions
_BAND_SIGMA: Dict[str, float] = {
    "Red": 24.0,
    "Orange": 22.0,
    "Yellow": 26.0,
    "Green": 28.0,
    "Cyan": 28.0,
    "Blue": 28.0,
    "Purple": 24.0,
    "Magenta": 24.0,
}

GRAIN_TYPES = [
    "Fine Grain",
    "Silver Rich",
    "Soft Grain",
    "Cubic Grain",
    "Tabular Grain",
    "Harsh Grain",
]


def _default_hsl_bands() -> Dict[str, List[float]]:
    return {name: [0.0, 0.0, 0.0] for name, _, _, _ in BASIC_COLOR_BANDS}


def _default_curves() -> Dict[str, List[List[float]]]:
    return {
        "RGB": [[0.0, 0.0], [1.0, 1.0]],
        "Luma": [[0.0, 0.0], [1.0, 1.0]],
        "Red": [[0.0, 0.0], [1.0, 1.0]],
        "Green": [[0.0, 0.0], [1.0, 1.0]],
        "Blue": [[0.0, 0.0], [1.0, 1.0]],
    }


def _default_levels() -> Dict[str, List[float]]:
    # [black_in 0..255, midtone -1..1, white_in 0..255, black_out 0..255, white_out 0..255]
    return {
        "RGB": [0.0, 0.0, 255.0, 0.0, 255.0],
        "Red": [0.0, 0.0, 255.0, 0.0, 255.0],
        "Green": [0.0, 0.0, 255.0, 0.0, 255.0],
        "Blue": [0.0, 0.0, 255.0, 0.0, 255.0],
    }


@dataclass
class CaptureOneGrade:
    """Complete Capture One Pro parameter state (serializable to JSON, .costyle, .xmp, and .cube)."""

    recipe_name: str = "Mặc định (Neutral)"

    # 1. White Balance (Kelvin baseline = 5500 neutral)
    wb_kelvin: int = 5500          # 2000 .. 12000
    wb_tint: float = 0.0           # -50 .. +50

    # 2. Exposure
    exposure: float = 0.0          # -4.0 .. +4.0 EV
    contrast: float = 0.0          # -50 .. +50
    brightness: float = 0.0        # -50 .. +50
    saturation: float = 0.0        # -100 .. +100

    # 3. High Dynamic Range (HDR)
    hdr_highlight: float = 0.0     # -100 .. +100
    hdr_shadow: float = 0.0        # -100 .. +100
    hdr_white: float = 0.0         # -100 .. +100
    hdr_black: float = 0.0         # -100 .. +100

    # 4. Levels (RGB, Red, Green, Blue)
    levels: Dict[str, List[float]] = field(default_factory=_default_levels)

    # 5. Curves (RGB, Luma, Red, Green, Blue) — list of [x, y] in [0..1]
    curves: Dict[str, List[List[float]]] = field(default_factory=_default_curves)

    # 6. Color Editor — Basic 8 Swatches {Band: [hue -30..30, sat -100..100, light -100..100]}
    color_editor_basic: Dict[str, List[float]] = field(default_factory=_default_hsl_bands)

    # 6b. Color Editor — Skin Tone (Amount + Uniformity!)
    skin_smoothness: float = 25.0         # 0..100
    skin_hue: float = 0.0                 # -30..+30
    skin_sat: float = 0.0                 # -100..+100
    skin_lightness: float = 0.0           # -100..+100
    skin_uniform_hue: float = 0.0         # 0..100
    skin_uniform_sat: float = 0.0         # 0..100
    skin_uniform_light: float = 0.0       # 0..100

    # 7. Color Balance — 3-Way Wheels (hue 0..360, sat 0..100, lightness -100..100)
    cb_shadow_hue: float = 0.0
    cb_shadow_sat: float = 0.0
    cb_shadow_lum: float = 0.0
    cb_mid_hue: float = 0.0
    cb_mid_sat: float = 0.0
    cb_mid_lum: float = 0.0
    cb_high_hue: float = 0.0
    cb_high_sat: float = 0.0
    cb_high_lum: float = 0.0

    # 8. Black & White + 6-Channel Color Sensitivity
    bw_enabled: bool = False
    bw_red: float = 0.0            # -100..+100
    bw_yellow: float = 0.0
    bw_green: float = 0.0
    bw_cyan: float = 0.0
    bw_blue: float = 0.0
    bw_magenta: float = 0.0

    # 9. Clarity, Dehaze & Vignetting
    clarity_method: str = "Natural"   # Natural | Punch | Neutral | Classic
    clarity: float = 0.0              # -100..+100
    structure: float = 0.0            # -100..+100
    dehaze: float = 0.0               # -100..+100
    vignetting: float = 0.0           # -100..+100

    # 10. Refine: Sharpening, Noise Reduction & Film Grain
    sharp_amount: float = 0.0         # 0..200
    sharp_radius: float = 0.8         # 0.4..3.0
    nr_luminance: float = 0.0         # 0..100
    nr_color: float = 0.0             # 0..100
    grain_type: str = "Fine Grain"
    grain_impact: float = 0.0         # 0..100
    grain_granularity: float = 35.0   # 0..100

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CaptureOneGrade":
        g = cls()
        for k, v in d.items():
            if hasattr(g, k):
                setattr(g, k, v)
        for k, def_v in _default_levels().items():
            g.levels.setdefault(k, list(def_v))
        for k, def_v in _default_curves().items():
            g.curves.setdefault(k, [list(p) for p in def_v])
        for k, def_v in _default_hsl_bands().items():
            g.color_editor_basic.setdefault(k, list(def_v))
        return g


# ==================== COLOR SCIENCE PRIMITIVES (LINEAR sRGB & PERCEPTUAL OKLAB) ====================

def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB [0..1] -> Linear Light [0..1]."""
    x = np.clip(srgb, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 Linear Light [0..1] -> sRGB [0..1]."""
    x = np.clip(lin, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055).astype(np.float32)


def linear_rgb_to_oklab(lin_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Björn Ottosson Linear sRGB (N, 3) -> Perceptual OKLab (L, a, b)."""
    r, g, b = lin_rgb[:, 0], lin_rgb[:, 1], lin_rgb[:, 2]
    l = np.maximum(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = np.maximum(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = np.maximum(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    l_ = np.cbrt(l)
    m_ = np.cbrt(m)
    s_ = np.cbrt(s)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_o = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return L.astype(np.float32), a.astype(np.float32), b_o.astype(np.float32)


def _oklab_to_linear_raw(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_o = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return np.stack([r, g, b_o], axis=-1).astype(np.float32)


def oklab_to_linear_gamut_safe(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Convert OKLab (L, a, b) -> Linear sRGB with hue- & lightness-preserving soft gamut compression!
    Eliminates hard RGB channel clipping that causes hue twists, neon highlights, and dark blotches.
    """
    L_c = np.clip(L, 0.0, 1.0)
    # Pure black & pure white have zero chroma in sRGB gamut (OKLab L=0.10 corresponds to sRGB ~4/255)
    chroma_env = _smoothstep(0.0, 0.10, L_c) * (1.0 - _smoothstep(0.97, 1.0, L_c))
    a_c = a * chroma_env
    b_c = b * chroma_env

    lin = _oklab_to_linear_raw(L_c, a_c, b_c)
    oog = (lin[:, 0] < -1e-5) | (lin[:, 1] < -1e-5) | (lin[:, 2] < -1e-5) | (lin[:, 0] > 1.00001) | (lin[:, 1] > 1.00001) | (lin[:, 2] > 1.00001)

    if np.any(oog):
        # Fast vectorized bisection on chroma scale t in [0..1] ONLY for out-of-gamut pixels
        idx = np.nonzero(oog)[0]
        L_sub = L_c[idx]
        a_sub = a_c[idx]
        b_sub = b_c[idx]
        lo = np.zeros_like(L_sub)
        hi = np.ones_like(L_sub)
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            test = _oklab_to_linear_raw(L_sub, a_sub * mid, b_sub * mid)
            inside = (
                (test[:, 0] >= 0.0) & (test[:, 1] >= 0.0) & (test[:, 2] >= 0.0)
                & (test[:, 0] <= 1.0) & (test[:, 1] <= 1.0) & (test[:, 2] <= 1.0)
            )
            lo = np.where(inside, mid, lo)
            hi = np.where(inside, hi, mid)
        lin[idx] = _oklab_to_linear_raw(L_sub, a_sub * lo, b_sub * lo)

    return np.clip(lin, 0.0, 1.0)


def srgb_to_oklab(srgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return linear_rgb_to_oklab(srgb_to_linear(srgb))


def oklab_to_srgb_gamut_safe(L: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return linear_to_srgb(oklab_to_linear_gamut_safe(L, a, b))


def _soft_highlight_rolloff_linear(lin: np.ndarray, knee: float = 0.82) -> np.ndarray:
    """
    Filmic linear-light highlight shoulder: smoothly compresses pixels with any channel > knee
    toward 1.0 while gently desaturating specular highlights to clean white (prevents yellow/magenta clipping!).
    """
    cmax = np.max(lin, axis=1)
    over = cmax > knee
    if not np.any(over):
        return np.clip(lin, 0.0, 1.0)
    out = lin.copy()
    sub = out[over]
    mx = cmax[over]
    # Smooth C1 rational/tanh shoulder mapping [knee, +inf) -> [knee, 1.0)
    span = 1.0 - knee
    mx_comp = knee + span * np.tanh((mx - knee) / max(1e-4, span * 1.15))
    # Preserve color ratio with gentle specular desaturation as highlights approach 1.0
    scale = (mx_comp / np.maximum(mx, 1e-5))[:, None]
    sub_scaled = sub * scale
    desat = np.clip((mx - 1.0) / 1.8, 0.0, 0.72)[:, None]
    y_sub = (0.2126 * sub_scaled[:, 0] + 0.7152 * sub_scaled[:, 1] + 0.0722 * sub_scaled[:, 2])[:, None]
    sub_clean = sub_scaled * (1.0 - desat) + np.maximum(y_sub, mx_comp[:, None] * 0.94) * desat
    out[over] = sub_clean
    return np.clip(out, 0.0, 1.0)


def _eval_curve_1d(vals: np.ndarray, pts: List[List[float]]) -> np.ndarray:
    """Evaluate smooth monotone piecewise/cubic curve on float32 array in [0..1]."""
    if not pts or len(pts) < 2:
        return vals
    ordered = sorted(pts, key=lambda p: p[0])
    if (
        len(ordered) == 2
        and abs(ordered[0][0]) < 1e-4
        and abs(ordered[0][1]) < 1e-4
        and abs(ordered[1][0] - 1.0) < 1e-4
        and abs(ordered[1][1] - 1.0) < 1e-4
    ):
        return vals
    xs = np.array([p[0] for p in ordered], dtype=np.float32)
    ys = np.array([p[1] for p in ordered], dtype=np.float32)
    xs = np.maximum.accumulate(xs + np.linspace(0.0, 1e-5, len(xs), dtype=np.float32))
    try:
        from scipy.interpolate import PchipInterpolator

        interp = PchipInterpolator(xs, ys, extrapolate=True)
        return np.clip(interp(vals), 0.0, 1.0).astype(np.float32)
    except Exception:
        return np.clip(np.interp(vals, xs, ys), 0.0, 1.0).astype(np.float32)


def _apply_levels_1d(vals: np.ndarray, lv: List[float]) -> np.ndarray:
    b_in, mid, w_in, b_out, w_out = lv
    if abs(b_in) < 0.5 and abs(mid) < 1e-3 and abs(w_in - 255.0) < 0.5 and abs(b_out) < 0.5 and abs(w_out - 255.0) < 0.5:
        return vals
    lo = b_in / 255.0
    hi = max(lo + 0.01, w_in / 255.0)
    y = np.clip((vals - lo) / (hi - lo), 0.0, 1.0)
    if abs(mid) > 1e-3:
        gamma = float(np.exp(-mid * 0.85))
        y = np.power(np.maximum(y, 0.0), gamma)
    o_lo = b_out / 255.0
    o_hi = w_out / 255.0
    return np.clip(o_lo + y * (o_hi - o_lo), 0.0, 1.0).astype(np.float32)


def _srgb_hue_to_oklab_hue(srgb_hue_deg: float) -> float:
    """Convert standard UI color-wheel hue (0=Red, 120=Green, 240=Blue) to accurate OKLab hue degrees."""
    h = srgb_hue_deg % 360.0
    # Anchor points mapping standard HSL wheel angles -> exact OKLab pigment angles
    xs = np.array([0.0, 30.0, 60.0, 120.0, 180.0, 225.0, 240.0, 275.0, 315.0, 360.0], dtype=np.float32)
    ys = np.array([29.0, 61.0, 109.0, 143.0, 195.0, 252.0, 264.0, 301.0, 332.0, 389.0], dtype=np.float32)
    return float(np.interp(h, xs, ys)) % 360.0


def _wheel_oklab_ab(hue_deg: float, sat_pct: float, strength: float = 0.048) -> Tuple[float, float]:
    """Convert Capture One Color Balance wheel (hue 0..360, sat 0..100) into luminance-neutral OKLab (da, db)."""
    if sat_pct <= 0.1:
        return 0.0, 0.0
    ok_h = math.radians(_srgb_hue_to_oklab_hue(hue_deg))
    mag = (sat_pct / 100.0) * strength
    return mag * math.cos(ok_h), mag * math.sin(ok_h)


def _apply_filmic_contrast(pts: np.ndarray, contrast_slider: float) -> np.ndarray:
    """
    Smooth Filmic S-Curve Contrast anchored strictly at (0, 0) and (1, 1).
    Gives deep, velvety blacks & clean highlights WITHOUT crushing shadows to flat blobs
    or oversaturating skin tones!
    """
    c = float(np.clip(contrast_slider / 50.0, -1.0, 1.0))
    if abs(c) < 1e-3:
        return pts
    # Pivot at perceptual middle gray (0.46 in sRGB)
    pivot = 0.46
    power = float(np.exp(c * 0.58))

    def _scurve(v: np.ndarray) -> np.ndarray:
        return np.where(
            v < pivot,
            pivot * np.power(np.clip(v / pivot, 0.0, 1.0), power),
            1.0 - (1.0 - pivot) * np.power(np.clip((1.0 - v) / (1.0 - pivot), 0.0, 1.0), power),
        )

    # Blend 55% luminance-preserving S-curve + 45% per-channel RGB S-curve (authentic Capture One color richness!)
    rgb_c = _scurve(pts)
    y0 = 0.2126 * pts[:, 0] + 0.7152 * pts[:, 1] + 0.0722 * pts[:, 2]
    y1 = _scurve(y0)
    scale = (y1 / np.maximum(y0, 1e-4))[:, None]
    luma_c = np.clip(pts * np.clip(scale, 0.0, 3.0), 0.0, 1.0)
    return np.clip(0.55 * luma_c + 0.45 * rgb_c, 0.0, 1.0).astype(np.float32)


def apply_capture_one_color_only(rgb_f: np.ndarray, g: CaptureOneGrade) -> np.ndarray:
    """
    Apply all point-wise Capture One color grading operations on float32 [0..1] RGB of ANY shape (..., 3).
    Used BOTH for live preview AND 33x33x33 .cube 3D LUT baking!

    Key color-science guarantees:
    - Pure black (0, 0, 0) remains deep & clean (never turned into chalky gray or tinted cyan fog)
    - Linear-light White Balance & Exposure with filmic highlight roll-off (no yellow/magenta clipped highlights)
    - Perceptual OKLab/OKLCH Color Editor, Saturation, & Color Balance with smooth gamut mapping (zero blotching)
    """
    orig_shape = rgb_f.shape
    pts = np.clip(rgb_f.reshape(-1, 3).astype(np.float32), 0.0, 1.0)

    # 1 & 2a. Linear-Light White Balance (luminance-preserving) + Optical Exposure (with filmic highlight shoulder)
    k_shift = (g.wb_kelvin - 5500.0) / 4500.0
    t_shift = g.wb_tint / 50.0
    has_wb = abs(k_shift) > 1e-4 or abs(t_shift) > 1e-4
    has_exp = abs(g.exposure) > 1e-3

    if has_wb or has_exp:
        lin = srgb_to_linear(pts)
        if has_wb:
            # Exponential Kelvin & Tint gains in linear light, normalized to preserve exact luminance!
            r_g = float(np.exp(k_shift * 0.42 + t_shift * 0.14))
            g_g = float(np.exp(-t_shift * 0.22))
            b_g = float(np.exp(-k_shift * 0.46 + t_shift * 0.14))
            lum_norm = 0.2126 * r_g + 0.7152 * g_g + 0.0722 * b_g
            lin[:, 0] *= r_g / lum_norm
            lin[:, 1] *= g_g / lum_norm
            lin[:, 2] *= b_g / lum_norm
        if has_exp:
            # True optical stops (2^EV) in linear light
            lin *= float(2.0 ** (g.exposure * 0.90))
        lin = _soft_highlight_rolloff_linear(lin, knee=0.84)
        pts = linear_to_srgb(lin)

    # 2b. Brightness (midtone perceptual curve — preserves pure black 0 and pure white 1!)
    if abs(g.brightness) > 0.2:
        br = g.brightness / 50.0
        gamma_b = float(np.exp(-br * 0.42))
        y0 = 0.2126 * pts[:, 0] + 0.7152 * pts[:, 1] + 0.0722 * pts[:, 2]
        y1 = np.power(np.maximum(y0, 0.0), gamma_b)
        scale = np.where(y0 > 1e-4, y1 / np.maximum(y0, 1e-4), 0.0)[:, None]
        # Blend 70% luma-preserving + 30% direct power to maintain natural saturation
        pts = np.clip(0.70 * (pts * np.clip(scale, 0.0, 2.5)) + 0.30 * np.power(np.maximum(pts, 0.0), gamma_b), 0.0, 1.0)

    # 2c. Filmic S-Curve Contrast (anchored at 0 and 1 — rich deep blacks, zero crushed blobs!)
    if abs(g.contrast) > 0.2:
        pts = _apply_filmic_contrast(pts, g.contrast)

    # 3. High Dynamic Range (Black, Shadow, Highlight, White) — Luminance-Scaled & Black-Anchored!
    if any(abs(v) > 0.2 for v in (g.hdr_highlight, g.hdr_shadow, g.hdr_white, g.hdr_black)):
        y = 0.2126 * pts[:, 0] + 0.7152 * pts[:, 1] + 0.0722 * pts[:, 2]

        # Smooth zone weights: ALL roll cleanly to 0 at y = 0 so pure black NEVER turns milky gray!
        w_blk = _smoothstep(0.0, 0.025, y) * (1.0 - _smoothstep(0.06, 0.28, y))
        w_shd = _smoothstep(0.0, 0.065, y) * (1.0 - _smoothstep(0.18, 0.56, y))
        w_hig = _smoothstep(0.42, 0.78, y) * (1.0 - _smoothstep(0.95, 1.0, y))
        w_wht = _smoothstep(0.68, 0.96, y)

        delta_y = (
            (w_blk * (g.hdr_black / 100.0) * 0.08 if g.hdr_black > 0 else 0.0)
            + w_shd * (g.hdr_shadow / 100.0) * 0.18
            + w_hig * (g.hdr_highlight / 100.0) * 0.20
            + w_wht * (g.hdr_white / 100.0) * 0.14
        )
        y_new = np.clip(y + delta_y, 0.0, 1.0)

        # Deepening hdr_black < 0 uses ONLY a smooth toe power curve (rich velvety blacks, zero hard crushing!)
        if g.hdr_black < -0.5:
            toe_p = 1.0 + (-g.hdr_black / 100.0) * 0.35
            toe_mask = 1.0 - _smoothstep(0.08, 0.32, y_new)
            y_toe = np.power(np.maximum(y_new, 0.0), toe_p)
            y_new = y_new * (1.0 - toe_mask) + y_toe * toe_mask

        # Multiplicative luminance scaling preserves true color ratios (no gray chalk in lifted shadows!)
        ratio = np.where(y > 1e-4, y_new / np.maximum(y, 1e-4), 0.0)
        ratio = np.clip(ratio, 0.0, 2.4)[:, None]
        pts_scaled = pts * ratio

        # Gentle chroma protection when strongly lifting deep shadows (prevents amplified shadow color noise)
        if g.hdr_shadow > 5.0:
            damp = (w_shd * (g.hdr_shadow / 100.0) * 0.18)[:, None]
            pts_scaled = y_new[:, None] + (pts_scaled - y_new[:, None]) * (1.0 - damp)

        # Soft highlight roll-off if white/highlight pushed above 1.0
        if np.any(pts_scaled > 1.0):
            pts = linear_to_srgb(_soft_highlight_rolloff_linear(srgb_to_linear(np.clip(pts_scaled, 0.0, 2.0)), knee=0.86))
        else:
            pts = np.clip(pts_scaled, 0.0, 1.0)

    # 4. Levels (RGB master + per-channel R, G, B)
    pts = _apply_levels_1d(pts, g.levels["RGB"])
    for ch_idx, ch_name in enumerate(("Red", "Green", "Blue")):
        pts[:, ch_idx] = _apply_levels_1d(pts[:, ch_idx], g.levels[ch_name])

    # 5. Curves (RGB master, Luma, Red, Green, Blue)
    pts = _eval_curve_1d(pts, g.curves["RGB"])
    luma_pts = g.curves["Luma"]
    if len(luma_pts) > 2 or abs(luma_pts[0][1]) > 1e-4 or abs(luma_pts[-1][1] - 1.0) > 1e-4:
        y0 = 0.2126 * pts[:, 0] + 0.7152 * pts[:, 1] + 0.0722 * pts[:, 2]
        y1 = _eval_curve_1d(y0, luma_pts)
        # Multiplicative ratio for shadows/midtones prevents desaturated gray fog
        scale = np.where(y0 > 1e-3, y1 / np.maximum(y0, 1e-3), 1.0)
        pts = np.clip(pts * np.clip(scale, 0.0, 2.5)[:, None] + np.where(y0 <= 1e-3, y1 - y0, 0.0)[:, None], 0.0, 1.0)
    for ch_idx, ch_name in enumerate(("Red", "Green", "Blue")):
        pts[:, ch_idx] = _eval_curve_1d(pts[:, ch_idx], g.curves[ch_name])

    # 6 & 7 & Global Saturation — ALL IN PERCEPTUAL OKLAB / OKLCH (Accurate Pigments, Zero Blotching, Deep Blacks!)
    has_basic = any(any(abs(v) > 0.2 for v in vals) for vals in g.color_editor_basic.values())
    has_skin = any(
        abs(v) > 0.2
        for v in (
            g.skin_hue, g.skin_sat, g.skin_lightness,
            g.skin_uniform_hue, g.skin_uniform_sat, g.skin_uniform_light,
        )
    )
    has_cb = any(
        abs(v) > 0.2
        for v in (g.cb_shadow_sat, g.cb_shadow_lum, g.cb_mid_sat, g.cb_mid_lum, g.cb_high_sat, g.cb_high_lum)
    )
    has_sat = abs(g.saturation) > 0.2 and not g.bw_enabled

    if has_basic or has_skin or has_cb or has_sat:
        L, a, b_o = srgb_to_oklab(pts)
        C = np.sqrt(a * a + b_o * b_o)
        H_deg = np.mod(np.degrees(np.arctan2(b_o, a)), 360.0)

        # 6. Color Editor (Basic 8 Pigments + Skin Tone) in OKLCH
        if has_basic or has_skin:
            dh = np.zeros_like(H_deg)
            c_mult_log = np.zeros_like(C)     # Multiplicative chroma factor exp(c_mult_log) -> zero blotching!
            l_delta = np.zeros_like(L)

            # Smooth chroma & OKLab dark-luma gates (OKLab L=0.16 is sRGB ~12/255; L=0.34 is sRGB ~60/255):
            # Neutral grays and noisy dark shadows NEVER get amplified into colorful blotches!
            chroma_gate = _smoothstep(0.018, 0.060, C)
            dark_gate = _smoothstep(0.16, 0.34, L)
            hi_gate = 1.0 - _smoothstep(0.93, 0.995, L)
            base_gate = chroma_gate * dark_gate * hi_gate

            if has_basic:
                for name, _vi, center_h, _hex in BASIC_COLOR_BANDS:
                    h_adj, s_adj, l_adj = g.color_editor_basic[name]
                    if abs(h_adj) < 0.2 and abs(s_adj) < 0.2 and abs(l_adj) < 0.2:
                        continue
                    sigma = _BAND_SIGMA.get(name, 26.0)
                    dist = ((H_deg - center_h + 180.0) % 360.0) - 180.0
                    # Smooth C2 Gaussian hue kernel -> ZERO banded seams across gradients!
                    w = np.exp(-0.5 * (dist / sigma) ** 2) * base_gate
                    dh += w * (h_adj * 0.95)
                    c_mult_log += w * (s_adj / 100.0) * 0.65
                    # Lightness scales smoothly with L*(1-L) so blacks stay black & whites stay white
                    l_delta += w * (l_adj / 100.0) * 0.26 * (L * (1.0 - L) * 3.2)

            if has_skin:
                # Perceptual human skin-tone locus in OKLab: Hue ~ 54 deg, Chroma 0.03..0.14, L 0.28..0.88
                smooth_sigma = 13.0 + (g.skin_smoothness / 100.0) * 20.0
                dist_sk = ((H_deg - 54.0 + 180.0) % 360.0) - 180.0
                w_sk = (
                    np.exp(-0.5 * (dist_sk / smooth_sigma) ** 2)
                    * _smoothstep(0.022, 0.052, C)
                    * (1.0 - _smoothstep(0.13, 0.21, C))
                    * _smoothstep(0.24, 0.38, L)
                    * (1.0 - _smoothstep(0.86, 0.96, L))
                )
                dh += w_sk * (g.skin_hue * 0.85)
                c_mult_log += w_sk * (g.skin_sat / 100.0) * 0.50
                l_delta += w_sk * (g.skin_lightness / 100.0) * 0.18 * (L * (1.0 - L) * 3.2)
                if g.skin_uniform_hue > 0.2:
                    dh += w_sk * (g.skin_uniform_hue / 100.0) * (-dist_sk) * 0.50
                if g.skin_uniform_sat > 0.2:
                    target_c = 0.068
                    c_ratio = np.log(np.clip(target_c / np.maximum(C, 0.015), 0.5, 2.0))
                    c_mult_log += w_sk * (g.skin_uniform_sat / 100.0) * c_ratio * 0.45
                if g.skin_uniform_light > 0.2:
                    l_delta += w_sk * (g.skin_uniform_light / 100.0) * (0.68 - L) * 0.22

            H_new = np.radians(H_deg + dh)
            C_new = np.clip(C * np.exp(np.clip(c_mult_log, -1.5, 1.1)), 0.0, 0.38)
            L = np.clip(L + l_delta, 0.0, 1.0)
            a = C_new * np.cos(H_new)
            b_o = C_new * np.sin(H_new)

        # 7. Color Balance (3-Way Wheels) — Luminance-Neutral with Strict OKLab Black-Anchor Toe Guard!
        if has_cb:
            # OKLab L is cube-root of linear light: L<=0.14 is sRGB 0..10 (pure/deep blacks -> 0 tint!)
            w_sh = _smoothstep(0.14, 0.32, L) * (1.0 - _smoothstep(0.38, 0.62, L))
            w_hi = _smoothstep(0.62, 0.88, L) * (1.0 - _smoothstep(0.96, 1.0, L))
            w_md = _smoothstep(0.26, 0.48, L) * (1.0 - _smoothstep(0.68, 0.90, L))

            da_sh, db_sh = _wheel_oklab_ab(g.cb_shadow_hue, g.cb_shadow_sat, strength=0.042)
            da_md, db_md = _wheel_oklab_ab(g.cb_mid_hue, g.cb_mid_sat, strength=0.046)
            da_hi, db_hi = _wheel_oklab_ab(g.cb_high_hue, g.cb_high_sat, strength=0.044)

            a = a + w_sh * da_sh + w_md * da_md + w_hi * da_hi
            b_o = b_o + w_sh * db_sh + w_md * db_md + w_hi * db_hi

            # Optional wheel lightness sliders (also anchored at 0 and 1!)
            dL_cb = (
                w_sh * (g.cb_shadow_lum / 100.0) * 0.10
                + w_md * (g.cb_mid_lum / 100.0) * 0.12
                + w_hi * (g.cb_high_lum / 100.0) * 0.10
            )
            L = np.clip(L + dL_cb, 0.0, 1.0)

        # Global Saturation in OKLab (preserves exact perceptual hue & protects noisy dark shadows from blotching!)
        if has_sat:
            sat_scale = max(0.0, 1.0 + (g.saturation / 100.0) * 0.85)
            if sat_scale > 1.0:
                C_cur = np.sqrt(a * a + b_o * b_o)
                vivid_damp = 1.0 - _smoothstep(0.12, 0.28, C_cur) * 0.55
                # Roll off saturation boost in deep dark shadows (L < 0.28 = sRGB < 40) to prevent chroma-noise blotches
                sh_guard = _smoothstep(0.14, 0.30, L)
                eff_scale = 1.0 + (sat_scale - 1.0) * vivid_damp * sh_guard
            else:
                eff_scale = sat_scale
            a = a * eff_scale
            b_o = b_o * eff_scale

        pts = oklab_to_srgb_gamut_safe(L, a, b_o)

    # 8. Black & White + 6-Channel Perceptual Color Sensitivity Mixer (Leica M Monochrom & B&W Films!)
    if g.bw_enabled:
        L_bw, a_bw, b_bw = srgb_to_oklab(pts)
        C_bw = np.sqrt(a_bw * a_bw + b_bw * b_bw)
        H_bw = np.mod(np.degrees(np.arctan2(b_bw, a_bw)), 360.0)
        c_gate = _smoothstep(0.015, 0.06, C_bw) * _smoothstep(0.06, 0.18, L_bw)

        # Exact OKLab centers for the 6 B&W optical filter bands
        bw_bands = [
            (29.0, g.bw_red),
            (109.0, g.bw_yellow),
            (143.0, g.bw_green),
            (195.0, g.bw_cyan),
            (258.0, g.bw_blue),
            (332.0, g.bw_magenta),
        ]
        delta_bw = np.zeros_like(L_bw)
        for center_h, adj in bw_bands:
            if abs(adj) > 0.2:
                dist = ((H_bw - center_h + 180.0) % 360.0) - 180.0
                w = np.exp(-0.5 * (dist / 34.0) ** 2) * c_gate
                delta_bw += w * (adj / 100.0) * 0.28 * (L_bw * (1.0 - L_bw) * 3.0)
        L_final = np.clip(L_bw + delta_bw, 0.0, 1.0)
        # Convert OKLab neutral L back to exact sRGB gray
        mono = linear_to_srgb(np.clip(L_final ** 3, 0.0, 1.0))
        pts = np.stack([mono, mono, mono], axis=-1)

    return np.clip(pts, 0.0, 1.0).reshape(orig_shape).astype(np.float32)


def _apply_luma_detail_scale(img_f: np.ndarray, delta_y: np.ndarray) -> np.ndarray:
    """Apply a spatial luminance adjustment cleanly to RGB while keeping hue/chroma artifact-free & blacks deep!"""
    y = 0.2126 * img_f[:, :, 0] + 0.7152 * img_f[:, :, 1] + 0.0722 * img_f[:, :, 2]
    # Protect deep blacks & specular highlights from halo/noise amplification
    guard = _smoothstep(0.025, 0.14, y) * (1.0 - _smoothstep(0.88, 0.99, y))
    y_new = np.clip(y + delta_y * guard, 0.0, 1.0)
    ratio = np.where(y > 1e-4, y_new / np.maximum(y, 1e-4), 1.0)
    ratio = np.clip(ratio, 0.35, 2.2)
    return np.clip(img_f * ratio[:, :, None], 0.0, 1.0)


def apply_capture_one_full_image_float(rgb_f_in: np.ndarray, g: CaptureOneGrade, seed: int = 42) -> np.ndarray:
    """
    Continuous float32 Capture One pipeline (point-wise color + luminance-only spatial Clarity,
    Structure, Dehaze, Vignetting, Sharpening, Noise Reduction, and Silver-Halide Film Grain).
    Eliminates double 8-bit quantization banding when chained after Color Match or 3D LUT!
    """
    img_f = apply_capture_one_color_only(rgb_f_in, g)
    h, w = img_f.shape[:2]

    # 9a. Dehaze (atmospheric clarity + clean black anchor — never turns shadows into gray soup!)
    if abs(g.dehaze) > 0.5:
        dh = g.dehaze / 100.0
        y = 0.2126 * img_f[:, :, 0] + 0.7152 * img_f[:, :, 1] + 0.0722 * img_f[:, :, 2]
        blur_y = cv2.GaussianBlur(y, (0, 0), max(5.0, min(h, w) * 0.04))
        if dh > 0:
            delta = dh * 0.28 * (y - blur_y) - dh * 0.045 * (1.0 - y)
            img_f = _apply_luma_detail_scale(img_f, delta)
            # Subtle perceptual saturation recovery when dehazing
            y2 = (0.2126 * img_f[:, :, 0] + 0.7152 * img_f[:, :, 1] + 0.0722 * img_f[:, :, 2])[:, :, None]
            img_f = np.clip(y2 + (img_f - y2) * (1.0 + dh * 0.14), 0.0, 1.0)
        else:
            img_f = _apply_luma_detail_scale(img_f, dh * 0.22 * (y - blur_y) + (-dh * 0.08) * (0.75 - y))

    # 9b. Clarity (broad midtone local contrast) & Structure (fine micro-texture) — LUMINANCE ONLY (zero color halos!)
    if abs(g.clarity) > 0.5:
        y = 0.2126 * img_f[:, :, 0] + 0.7152 * img_f[:, :, 1] + 0.0722 * img_f[:, :, 2]
        sigma_c = max(6.0, min(h, w) * 0.025)
        low_c = cv2.GaussianBlur(y, (0, 0), sigma_c)
        cl_mult = 0.48 if g.clarity_method == "Punch" else 0.34
        img_f = _apply_luma_detail_scale(img_f, (g.clarity / 100.0) * cl_mult * (y - low_c))

    if abs(g.structure) > 0.5:
        y = 0.2126 * img_f[:, :, 0] + 0.7152 * img_f[:, :, 1] + 0.0722 * img_f[:, :, 2]
        low_s = cv2.GaussianBlur(y, (0, 0), 2.0)
        img_f = _apply_luma_detail_scale(img_f, (g.structure / 100.0) * 0.38 * (y - low_s))

    # 10a. Noise Reduction (Luminance & Color in YCrCb — preserves clean edges)
    if g.nr_luminance > 1.0 or g.nr_color > 1.0:
        u8_tmp = np.clip(np.round(img_f * 255.0), 0, 255).astype(np.uint8)
        ycrcb = cv2.cvtColor(u8_tmp, cv2.COLOR_RGB2YCrCb)
        if g.nr_luminance > 1.0:
            sig = 8.0 + (g.nr_luminance / 100.0) * 48.0
            ycrcb[:, :, 0] = cv2.bilateralFilter(ycrcb[:, :, 0], 5, sig, sig)
        if g.nr_color > 1.0:
            k = int(3 + round((g.nr_color / 100.0) * 8)) | 1
            ycrcb[:, :, 1] = cv2.GaussianBlur(ycrcb[:, :, 1], (k, k), 0)
            ycrcb[:, :, 2] = cv2.GaussianBlur(ycrcb[:, :, 2], (k, k), 0)
        img_f = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0

    # 10b. Sharpening (Luminance-only unsharp mask — crisp edges with ZERO colored halos!)
    if g.sharp_amount > 1.0:
        y = 0.2126 * img_f[:, :, 0] + 0.7152 * img_f[:, :, 1] + 0.0722 * img_f[:, :, 2]
        rad = max(0.4, float(g.sharp_radius))
        blurred_y = cv2.GaussianBlur(y, (0, 0), rad)
        amt = (g.sharp_amount / 100.0) * 0.70
        img_f = _apply_luma_detail_scale(img_f, amt * (y - blurred_y))

    # 9c. Vignetting (-100 dark vintage edges .. +100 bright edges)
    if abs(g.vignetting) > 0.5:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / max(1.0, w * 0.5)
        ny = (yy - h * 0.5) / max(1.0, h * 0.5)
        r2 = np.clip(nx * nx + ny * ny, 0.0, 2.0)
        vig_mask = np.clip((r2 - 0.35) / 1.35, 0.0, 1.0) ** 1.6
        if g.vignetting < 0:
            img_f = np.clip(img_f * (1.0 + (g.vignetting / 100.0) * 0.65 * vig_mask[:, :, None]), 0.0, 1.0)
        else:
            img_f = np.clip(img_f + (g.vignetting / 100.0) * 0.35 * vig_mask[:, :, None], 0.0, 1.0)

    # 10c. Authentic Procedural Film Grain (strictly 0 in pure black & pure white like real silver halide!)
    if g.grain_impact > 0.5:
        rng = np.random.default_rng(seed)
        scale_factor = 1.0 + (g.grain_granularity / 100.0) * 1.5
        if g.grain_type == "Harsh Grain":
            scale_factor *= 1.30
        elif g.grain_type == "Soft Grain":
            scale_factor *= 1.20
        elif g.grain_type == "Fine Grain":
            scale_factor *= 0.85

        gh = max(16, int(round(h / scale_factor)))
        gw = max(16, int(round(w / scale_factor)))
        noise = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        if gh != h or gw != w:
            noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
        if g.grain_type == "Soft Grain":
            noise = cv2.GaussianBlur(noise, (3, 3), 0.7)

        y = 0.2126 * img_f[:, :, 0] + 0.7152 * img_f[:, :, 1] + 0.0722 * img_f[:, :, 2]
        # Pure black (y=0) has 0 grain so blacks stay clean & velvety!
        mid_weight = _smoothstep(0.015, 0.14, y) * (1.0 - _smoothstep(0.86, 0.99, y)) * (0.35 + 2.6 * y * (1.0 - y))
        amp = (g.grain_impact / 100.0) * (0.095 if g.grain_type in ("Harsh Grain", "Silver Rich") else 0.062)
        img_f = np.clip(img_f + (noise * mid_weight * amp)[:, :, None], 0.0, 1.0)

    return np.clip(img_f, 0.0, 1.0).astype(np.float32)


def apply_capture_one_full_image(rgb_u8: np.ndarray, g: CaptureOneGrade, seed: int = 42) -> np.ndarray:
    """Apply FULL Capture One pipeline to an 8-bit RGB image and return clean uint8 RGB."""
    out_f = apply_capture_one_full_image_float(rgb_u8.astype(np.float32) / 255.0, g, seed=seed)
    return np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)


# ==================== 19 ICONIC CAMERA & FILM SIMULATION PRESETS (CALIBRATED FOR DEEP BLACKS & ACCURATE PIGMENTS) ====================

def _make_preset(
    name: str,
    wb_kelvin: int = 5500,
    wb_tint: float = 0.0,
    exposure: float = 0.0,
    contrast: float = 0.0,
    brightness: float = 0.0,
    saturation: float = 0.0,
    hdr_highlight: float = 0.0,
    hdr_shadow: float = 0.0,
    hdr_white: float = 0.0,
    hdr_black: float = 0.0,
    rgb_curve: Optional[List[List[float]]] = None,
    red_curve: Optional[List[List[float]]] = None,
    green_curve: Optional[List[List[float]]] = None,
    blue_curve: Optional[List[List[float]]] = None,
    hsl: Optional[Dict[str, List[float]]] = None,
    skin_sat: float = 0.0,
    skin_lightness: float = 0.0,
    skin_uniform_hue: float = 0.0,
    skin_uniform_sat: float = 0.0,
    cb_sh: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    cb_md: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    cb_hi: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    bw_enabled: bool = False,
    bw_mix: Tuple[float, float, float, float, float, float] = (0, 0, 0, 0, 0, 0),
    clarity: float = 0.0,
    structure: float = 0.0,
    dehaze: float = 0.0,
    vignetting: float = 0.0,
    sharp_amount: float = 0.0,
    grain_type: str = "Fine Grain",
    grain_impact: float = 0.0,
    grain_granularity: float = 35.0,
) -> CaptureOneGrade:
    g = CaptureOneGrade(
        recipe_name=name,
        wb_kelvin=wb_kelvin,
        wb_tint=wb_tint,
        exposure=exposure,
        contrast=contrast,
        brightness=brightness,
        saturation=saturation,
        hdr_highlight=hdr_highlight,
        hdr_shadow=hdr_shadow,
        hdr_white=hdr_white,
        hdr_black=hdr_black,
        skin_sat=skin_sat,
        skin_lightness=skin_lightness,
        skin_uniform_hue=skin_uniform_hue,
        skin_uniform_sat=skin_uniform_sat,
        cb_shadow_hue=cb_sh[0], cb_shadow_sat=cb_sh[1], cb_shadow_lum=cb_sh[2],
        cb_mid_hue=cb_md[0], cb_mid_sat=cb_md[1], cb_mid_lum=cb_md[2],
        cb_high_hue=cb_hi[0], cb_high_sat=cb_hi[1], cb_high_lum=cb_hi[2],
        bw_enabled=bw_enabled,
        bw_red=bw_mix[0], bw_yellow=bw_mix[1], bw_green=bw_mix[2],
        bw_cyan=bw_mix[3], bw_blue=bw_mix[4], bw_magenta=bw_mix[5],
        clarity=clarity,
        structure=structure,
        dehaze=dehaze,
        vignetting=vignetting,
        sharp_amount=sharp_amount,
        grain_type=grain_type,
        grain_impact=grain_impact,
        grain_granularity=grain_granularity,
    )
    if rgb_curve:
        g.curves["RGB"] = rgb_curve
    if red_curve:
        g.curves["Red"] = red_curve
    if green_curve:
        g.curves["Green"] = green_curve
    if blue_curve:
        g.curves["Blue"] = blue_curve
    if hsl:
        for k, v in hsl.items():
            g.color_editor_basic[k] = list(v)
    return g


CAMERA_FILM_PRESETS: Dict[str, CaptureOneGrade] = {
    "Neutral (Mặc định)": CaptureOneGrade(recipe_name="Neutral (Mặc định)"),

    # 1. Fujifilm X-T4 — Classic Negative (rich deep blacks, olive greens, warm copper highlights)
    "XT4 — Fujifilm Classic Neg": _make_preset(
        "XT4 — Fujifilm Classic Neg",
        wb_kelvin=5800, wb_tint=-2.0, contrast=14, saturation=-5,
        hdr_highlight=-16, hdr_shadow=8, hdr_black=-8,
        rgb_curve=[[0.0, 0.0], [0.22, 0.20], [0.76, 0.78], [1.0, 0.99]],
        hsl={"Red": [-5, 10, -4], "Green": [12, -20, -6], "Cyan": [8, -12, -4], "Blue": [-6, -14, -5]},
        skin_sat=3, skin_uniform_hue=14,
        cb_sh=(182, 14, -1), cb_md=(36, 7, 0), cb_hi=(42, 12, 1),
        clarity=6, grain_type="Fine Grain", grain_impact=14, grain_granularity=30,
    ),

    # 2. Fujifilm X-T30 — Classic Chrome Street Documentary (crisp deep blacks, muted editorial palette)
    "XT30 — Fujifilm Classic Chrome": _make_preset(
        "XT30 — Fujifilm Classic Chrome",
        wb_kelvin=5700, wb_tint=-1.5, contrast=12, saturation=-12,
        hdr_highlight=-14, hdr_shadow=6, hdr_black=-6,
        rgb_curve=[[0.0, 0.0], [0.24, 0.22], [0.76, 0.78], [1.0, 0.98]],
        hsl={"Red": [3, -10, -2], "Orange": [2, -5, 3], "Green": [10, -24, -6], "Blue": [-10, -16, -6]},
        cb_sh=(200, 10, -1), cb_hi=(44, 10, 0),
        clarity=10, structure=7, grain_type="Fine Grain", grain_impact=12, grain_granularity=28,
    ),

    # 3. Sony Cyber-shot DSC-T1 — Early 2004 Sony CCD Compact
    "DSCT1 — Sony Cyber-shot CCD": _make_preset(
        "DSCT1 — Sony Cyber-shot CCD",
        wb_kelvin=5350, wb_tint=2.5, exposure=0.08, contrast=14, saturation=12,
        hdr_highlight=10, hdr_shadow=-6, hdr_white=10, hdr_black=-6,
        hsl={"Cyan": [6, 18, 4], "Blue": [-5, 18, -4], "Green": [-5, 10, 2], "Orange": [2, 6, 4]},
        cb_sh=(215, 12, -1), cb_hi=(48, 10, 2),
        clarity=-6, sharp_amount=20, vignetting=-12, grain_type="Cubic Grain", grain_impact=20, grain_granularity=40,
    ),

    # 4. Olympus C-5050 Zoom — Classic "Olympus Blue" CCD
    "C5050ZOOM — Olympus Classic CCD": _make_preset(
        "C5050ZOOM — Olympus Classic CCD",
        wb_kelvin=5650, wb_tint=-1.0, contrast=14, brightness=3, saturation=9,
        hdr_highlight=-8, hdr_shadow=6, hdr_black=-4,
        hsl={"Blue": [-4, 22, -8], "Cyan": [6, 14, -4], "Yellow": [-4, 10, 3], "Green": [4, 8, -4]},
        skin_sat=5, skin_uniform_hue=12,
        cb_sh=(210, 9, -1), cb_md=(38, 8, 0), cb_hi=(46, 9, 1),
        clarity=6, vignetting=-10, grain_type="Fine Grain", grain_impact=16, grain_granularity=34,
    ),

    # 5. Fujifilm FinePix F30 — Super CCD HR Low-Light Magic
    "F30 — Fujifilm FinePix Super CCD": _make_preset(
        "F30 — Fujifilm FinePix Super CCD",
        wb_kelvin=5600, wb_tint=-3.0, exposure=0.10, contrast=8, saturation=4,
        hdr_highlight=-10, hdr_shadow=12, hdr_black=-2,
        hsl={"Green": [7, 5, 3], "Orange": [2, 5, 5], "Blue": [-4, 8, -4]},
        skin_sat=4, skin_uniform_sat=16,
        cb_sh=(168, 10, 0), cb_hi=(44, 9, 1),
        clarity=-4, grain_type="Soft Grain", grain_impact=18, grain_granularity=36,
    ),

    # 6. Canon PowerShot SD1200 IS — Digic 4 Pastel Y2K CCD
    "SD1200IS — Canon IXUS Pastel CCD": _make_preset(
        "SD1200IS — Canon IXUS Pastel CCD",
        wb_kelvin=5300, wb_tint=4.5, exposure=0.16, contrast=-4, brightness=6, saturation=-4,
        hdr_highlight=-12, hdr_shadow=16, hdr_white=8, hdr_black=4,
        rgb_curve=[[0.0, 0.015], [0.25, 0.26], [0.75, 0.78], [1.0, 0.99]],
        hsl={"Red": [4, 5, 5], "Orange": [3, 4, 6], "Cyan": [7, 10, 5], "Blue": [-5, 7, 4]},
        skin_lightness=6, skin_uniform_hue=20, skin_uniform_sat=18,
        cb_sh=(195, 11, 1), cb_md=(345, 7, 1), cb_hi=(38, 9, 2),
        clarity=-12, vignetting=-8, grain_type="Soft Grain", grain_impact=16, grain_granularity=34,
    ),

    # 7. Leica M Monochrom — Pure Silver Halide Monochrome Sensor (deepest ink blacks!)
    "M MONOCHROM — Leica Pure B&W": _make_preset(
        "M MONOCHROM — Leica Pure B&W",
        contrast=22, brightness=2,
        hdr_highlight=-16, hdr_shadow=10, hdr_white=12, hdr_black=-16,
        rgb_curve=[[0.0, 0.0], [0.22, 0.17], [0.52, 0.52], [0.80, 0.85], [1.0, 1.0]],
        bw_enabled=True,
        bw_mix=(24, 18, -6, -16, -28, 10),
        clarity=18, structure=14, dehaze=8, vignetting=-16, sharp_amount=24,
        grain_type="Silver Rich", grain_impact=24, grain_granularity=26,
    ),

    # 8. Fujifilm X100V — Kodak Portra 400 Warm Golden Recipe (clean rich blacks + creamy golden skin)
    "X100V — Fujifilm Portra 400 Recipe": _make_preset(
        "X100V — Fujifilm Portra 400 Recipe",
        wb_kelvin=6050, wb_tint=-2.5, exposure=0.12, contrast=6, brightness=3, saturation=5,
        hdr_highlight=-22, hdr_shadow=14, hdr_black=-2,
        rgb_curve=[[0.0, 0.01], [0.25, 0.24], [0.75, 0.77], [1.0, 0.98]],
        hsl={"Orange": [2, 6, 5], "Yellow": [-5, 10, 4], "Green": [10, -14, -4], "Blue": [-8, -8, 3]},
        skin_sat=5, skin_uniform_hue=18, skin_uniform_sat=14,
        cb_sh=(175, 8, 0), cb_md=(38, 10, 1), cb_hi=(45, 14, 1),
        clarity=-8, grain_type="Fine Grain", grain_impact=18, grain_granularity=30,
    ),

    # 9. Fujifilm X-Pro3 — Classic Neg Moody Street Film (punchy deep blacks)
    "XPRO3 — Fujifilm Street Classic Neg": _make_preset(
        "XPRO3 — Fujifilm Street Classic Neg",
        wb_kelvin=5850, wb_tint=-3.5, contrast=18, saturation=-9,
        hdr_highlight=-18, hdr_shadow=6, hdr_black=-12,
        rgb_curve=[[0.0, 0.0], [0.24, 0.20], [0.76, 0.79], [1.0, 0.98]],
        hsl={"Red": [-7, 14, -5], "Yellow": [-6, -8, -2], "Green": [15, -26, -8], "Blue": [-10, -18, -8]},
        cb_sh=(178, 16, -2), cb_md=(32, 9, 0), cb_hi=(42, 14, 1),
        clarity=12, structure=9, vignetting=-18, grain_type="Silver Rich", grain_impact=22, grain_granularity=36,
    ),

    # 10. Polaroid OneStep 2 — i-Type Instant Film (authentic soft instant matte without gray/blue fog!)
    "ONESTEP2 — Polaroid i-Type Instant": _make_preset(
        "ONESTEP2 — Polaroid i-Type Instant",
        wb_kelvin=5700, wb_tint=6.0, exposure=0.08, contrast=-10, brightness=4, saturation=-15,
        hdr_highlight=-16, hdr_shadow=16, hdr_black=6,
        rgb_curve=[[0.0, 0.028], [0.25, 0.26], [0.75, 0.75], [1.0, 0.95]],
        green_curve=[[0.0, 0.0], [0.22, 0.23], [0.5, 0.50], [1.0, 0.97]],
        blue_curve=[[0.0, 0.0], [0.22, 0.24], [0.5, 0.49], [1.0, 0.93]],
        hsl={"Red": [5, -14, 3], "Green": [10, -20, -4], "Blue": [-7, -16, 3]},
        cb_sh=(190, 16, 2), cb_md=(330, 8, 1), cb_hi=(48, 14, 0),
        clarity=-16, vignetting=-24, grain_type="Soft Grain", grain_impact=22, grain_granularity=48,
    ),

    # 11. Olympus XA2 — 1980s 35mm Compact Street Film
    "XA2 — Olympus 35mm Compact Film": _make_preset(
        "XA2 — Olympus 35mm Compact Film",
        wb_kelvin=5900, wb_tint=-4.5, contrast=10, saturation=4,
        hdr_highlight=-14, hdr_shadow=10, hdr_black=-2,
        rgb_curve=[[0.0, 0.012], [0.25, 0.24], [0.75, 0.77], [1.0, 0.97]],
        hsl={"Yellow": [-5, 12, 2], "Green": [7, -8, -4], "Red": [-3, 9, -2]},
        cb_sh=(145, 13, 0), cb_md=(42, 9, 0), cb_hi=(46, 12, 1),
        clarity=4, vignetting=-20, grain_type="Tabular Grain", grain_impact=22, grain_granularity=40,
    ),

    # 12. Contax T3 — Carl Zeiss Sonnar 35mm Luxury Film (razor-crisp micro-contrast & deep blacks)
    "T3 — Contax Zeiss 35mm Film": _make_preset(
        "T3 — Contax Zeiss 35mm Film",
        wb_kelvin=5750, wb_tint=-1.0, contrast=16, brightness=2, saturation=9,
        hdr_highlight=-18, hdr_shadow=10, hdr_white=6, hdr_black=-8,
        rgb_curve=[[0.0, 0.0], [0.25, 0.22], [0.75, 0.79], [1.0, 0.99]],
        hsl={"Red": [-2, 12, -2], "Orange": [2, 7, 3], "Green": [5, -6, -4], "Blue": [-5, 8, -5]},
        skin_sat=5, skin_uniform_hue=16,
        cb_sh=(195, 8, -1), cb_md=(36, 7, 0), cb_hi=(44, 12, 1),
        clarity=12, structure=9, vignetting=-14, sharp_amount=18,
        grain_type="Fine Grain", grain_impact=14, grain_granularity=26,
    ),

    # 13. Olympus mju-II (MJUI1) — Iconic 90s Point & Shoot 35mm
    "MJUI1 — Olympus mju-II 90s 35mm": _make_preset(
        "MJUI1 — Olympus mju-II 90s 35mm",
        wb_kelvin=5950, wb_tint=-2.5, exposure=0.10, contrast=16, saturation=12,
        hdr_highlight=-10, hdr_shadow=8, hdr_white=8, hdr_black=-6,
        rgb_curve=[[0.0, 0.01], [0.24, 0.22], [0.76, 0.80], [1.0, 0.98]],
        hsl={"Red": [-3, 15, -2], "Yellow": [-7, 14, 3], "Green": [5, 7, -4], "Blue": [-5, 10, -4]},
        cb_sh=(160, 11, 0), cb_md=(38, 12, 1), cb_hi=(45, 14, 1),
        clarity=6, vignetting=-22, grain_type="Cubic Grain", grain_impact=24, grain_granularity=42,
    ),

    # 14. Fujifilm Instax Square SQ6 — Airy Pastel Square Instant
    "SQ6 — Instax Square Pastel": _make_preset(
        "SQ6 — Instax Square Pastel",
        wb_kelvin=5350, wb_tint=3.5, exposure=0.16, contrast=-7, brightness=6, saturation=-9,
        hdr_highlight=-15, hdr_shadow=16, hdr_black=6,
        rgb_curve=[[0.0, 0.025], [0.25, 0.27], [0.75, 0.78], [1.0, 0.97]],
        hsl={"Cyan": [7, 14, 5], "Green": [8, -9, 5], "Orange": [3, 4, 6]},
        skin_lightness=6, skin_uniform_sat=18,
        cb_sh=(185, 13, 2), cb_hi=(42, 10, 2),
        clarity=-12, vignetting=-14, grain_type="Soft Grain", grain_impact=15, grain_granularity=44,
    ),

    # 15. Fujifilm Instax Mini 8 — High-Key Dreamy Pastel Instant
    "MINI8 — Instax Mini 8 High-Key": _make_preset(
        "MINI8 — Instax Mini 8 High-Key",
        wb_kelvin=5250, wb_tint=5.5, exposure=0.28, contrast=-12, brightness=10, saturation=-12,
        hdr_highlight=-14, hdr_shadow=20, hdr_white=12, hdr_black=8,
        rgb_curve=[[0.0, 0.035], [0.25, 0.29], [0.75, 0.80], [1.0, 0.99]],
        hsl={"Red": [5, -7, 6], "Orange": [3, -3, 8], "Blue": [-4, 8, 6], "Green": [10, -12, 6]},
        skin_lightness=8, skin_uniform_hue=18,
        cb_sh=(205, 12, 2), cb_md=(340, 8, 2), cb_hi=(45, 9, 3),
        clarity=-15, vignetting=-10, grain_type="Soft Grain", grain_impact=13, grain_granularity=46,
    ),

    # 16. Polaroid SLR 690 — Vintage SX-70 / 600 Analog Instant
    "SLR690 — Polaroid SLR 690 Vintage": _make_preset(
        "SLR690 — Polaroid SLR 690 Vintage",
        wb_kelvin=6150, wb_tint=-4.5, contrast=-5, brightness=2, saturation=-10,
        hdr_highlight=-18, hdr_shadow=14, hdr_black=4,
        rgb_curve=[[0.0, 0.025], [0.25, 0.25], [0.75, 0.75], [1.0, 0.94]],
        red_curve=[[0.0, 0.0], [0.22, 0.23], [0.5, 0.52], [1.0, 0.96]],
        blue_curve=[[0.0, 0.0], [0.22, 0.24], [0.5, 0.46], [1.0, 0.90]],
        hsl={"Yellow": [-8, 14, -2], "Green": [14, -18, -6], "Blue": [-10, -20, -5]},
        cb_sh=(162, 16, 1), cb_md=(40, 14, 0), cb_hi=(48, 18, -1),
        clarity=-14, vignetting=-28, grain_type="Soft Grain", grain_impact=26, grain_granularity=52,
    ),

    # 17. Kodak FunSaver 800 — Disposable 35mm Camera
    "FUNSAVER — Kodak FunSaver 800": _make_preset(
        "FUNSAVER — Kodak FunSaver 800",
        wb_kelvin=6250, wb_tint=-7.5, exposure=0.06, contrast=14, saturation=10,
        hdr_highlight=-12, hdr_shadow=12, hdr_black=2,
        rgb_curve=[[0.0, 0.022], [0.25, 0.24], [0.75, 0.77], [1.0, 0.96]],
        hsl={"Yellow": [-7, 20, 3], "Green": [8, 8, -4], "Red": [-3, 12, -2], "Blue": [-10, -12, -4]},
        cb_sh=(125, 16, 1), cb_md=(46, 13, 0), cb_hi=(50, 16, 1),
        clarity=-6, vignetting=-26, grain_type="Harsh Grain", grain_impact=36, grain_granularity=54,
    ),

    # 18. Canon AE-1 — Classic FD Lens + Kodak Gold 200 Film
    "AE1 — Canon AE-1 Kodak Gold 200": _make_preset(
        "AE1 — Canon AE-1 Kodak Gold 200",
        wb_kelvin=6100, wb_tint=-2.5, exposure=0.06, contrast=10, saturation=10,
        hdr_highlight=-18, hdr_shadow=12, hdr_black=-4,
        rgb_curve=[[0.0, 0.008], [0.25, 0.24], [0.75, 0.78], [1.0, 0.98]],
        hsl={"Red": [-3, 12, -2], "Orange": [2, 10, 3], "Yellow": [-7, 16, 4], "Green": [7, -9, -4], "Blue": [-7, -7, -4]},
        skin_sat=5, skin_uniform_hue=14,
        cb_sh=(165, 10, 0), cb_md=(40, 12, 0), cb_hi=(46, 16, 1),
        clarity=2, vignetting=-16, grain_type="Fine Grain", grain_impact=20, grain_granularity=34,
    ),

    # 19. Olympus Pen EE-3 — 1970s Half-Frame 35mm Vintage
    "PENEE3 — Olympus Pen EE-3 Half-Frame": _make_preset(
        "PENEE3 — Olympus Pen EE-3 Half-Frame",
        wb_kelvin=6000, wb_tint=-4.0, contrast=6, brightness=2, saturation=-7,
        hdr_highlight=-15, hdr_shadow=12, hdr_black=3,
        rgb_curve=[[0.0, 0.020], [0.25, 0.25], [0.75, 0.76], [1.0, 0.96]],
        hsl={"Yellow": [-7, 10, 2], "Green": [12, -16, -5], "Red": [-5, 7, -2], "Blue": [-8, -14, -4]},
        cb_sh=(152, 14, 1), cb_md=(42, 10, 0), cb_hi=(48, 14, 0),
        clarity=-8, vignetting=-24, grain_type="Cubic Grain", grain_impact=36, grain_granularity=58,
    ),
}


def get_custom_recipes_dir() -> Path:
    d = get_app_data_dir(create=True) / "film_recipes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_all_recipes() -> Dict[str, CaptureOneGrade]:
    """Return built-in 19 camera/film presets + any user-saved custom recipes."""
    out = {k: CaptureOneGrade.from_dict(v.to_dict()) for k, v in CAMERA_FILM_PRESETS.items()}
    for jf in sorted(get_custom_recipes_dir().glob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            g = CaptureOneGrade.from_dict(data)
            name = f"★ {g.recipe_name}" if not g.recipe_name.startswith("★") else g.recipe_name
            out[name] = g
        except Exception:
            pass
    return out


def save_custom_recipe(grade: CaptureOneGrade, name: str) -> Path:
    safe = "".join(c if c.isalnum() or c in " _-." else "_" for c in name).strip() or "Custom_Film"
    g = CaptureOneGrade.from_dict(grade.to_dict())
    g.recipe_name = name.strip()
    out_path = get_custom_recipes_dir() / f"{safe}.json"
    out_path.write_text(json.dumps(g.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
