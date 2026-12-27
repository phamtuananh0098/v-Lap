"""Pro Color DNA Analyzer, Multi-Algorithm Color Matching ('Fake Màu' / Look Transfer),
33x33x33 3D .cube LUT Baker, and FFmpeg Direct Graded Video Renderer for v-Lap V1.1.

Algorithms:
- MKL (Monge-Kantorovich Optimal 3D Linear Transport — exact mathematical foundation of Nuke MatchGrade & Resolve Color Match)
- Hybrid 3-Way Wheels (Shadows/Midtones/Highlights RGB Lift-Gamma-Gain + Split-Tone + Smooth Luma Curve)
- Deep 3D IDT (Iterative Distribution Transfer — clones complex film color grading distributions)
- Reinhard CIELAB Soft Match (perceptual multi-camera A/B-cam matching)

Includes:
- Camera-Profile-Aware Auto De-Log (S-Log3, S-Log2, C-Log3, C-Log2, D-Log, D-Log M, V-Log, N-Log, F-Log, Apple Log, HLG)
- YCrCb + HSV Skin-Tone Protection Guard
- Universal Iridas 3D .cube LUT Export + 1-click install into DaVinci Resolve 19+ / Premiere Pro LUT folders
- Direct FFmpeg `lut3d` Video Rendering (single clip & mixed-camera batch matching!)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from core.capture_one_grade import (
    CaptureOneGrade,
    _smoothstep,
    apply_capture_one_color_only,
    apply_capture_one_full_image_float,
    oklab_to_srgb_gamut_safe,
    srgb_to_oklab,
)
from core.models import CameraProfileInfo, ProfileFamily, VideoAnalysisResult
from core.paths import find_executable
from core.photo_io import ALL_PHOTO_EXTS, load_photo_rgb_u8
from core.preset_library import LoadedCubeLUT, apply_loaded_lut_float

ProgressCB = Callable[[int, int, str], None]

IMAGE_EXTENSIONS = ALL_PHOTO_EXTS


@dataclass
class ColorDNA:
    """Comprehensive color profile extracted from a reference photo or video frame(s)."""

    mean_luma: float = 0.5
    shadow_luma: float = 0.1
    mid_luma: float = 0.5
    highlight_luma: float = 0.9
    contrast_span: float = 0.8
    mean_saturation: float = 0.35
    warmth_b: float = 0.0          # LAB b* shift (-1 cool blue .. +1 warm amber)
    tint_a: float = 0.0            # LAB a* shift (-1 green .. +1 magenta)
    shadow_rgb: Tuple[float, float, float] = (0.1, 0.1, 0.1)
    mid_rgb: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    highlight_rgb: Tuple[float, float, float] = (0.9, 0.9, 0.9)
    palette_hex: List[Tuple[str, float]] = field(default_factory=list)  # [(#RRGGBB, ratio)]
    style_summary: str = "Cân bằng tự nhiên"


@dataclass
class ColorMatchParams:
    algorithm: str = "mkl"         # mkl | hybrid | idt | reinhard
    strength: float = 0.85         # 0..1 overall blend
    luma_match: float = 0.75       # 0..1 luminance & contrast match weight
    color_match: float = 0.90      # 0..1 chroma / split-tone weight
    skin_protect: float = 0.55     # 0..1 skin-tone preservation
    auto_delog: bool = True        # Apply camera-aware de-log to Log/Flat source clips
    exposure: float = 0.0          # -1.5 .. +1.5 stops fine tweak
    contrast: float = 0.0          # -0.5 .. +0.5
    saturation: float = 0.0        # -0.6 .. +0.6
    warmth: float = 0.0            # -0.4 .. +0.4


def _no_window() -> dict:
    return {"creationflags": 0x08000000} if os.name == "nt" else {}


def load_reference_frame(
    path: Path,
    timestamp_sec: float = 0.0,
    max_width: int = 960,
    ffmpeg_path: Optional[str] = None,
    rotation_deg: int = 0,
) -> Optional[np.ndarray]:
    """Load an RGB uint8 frame from ANY photo (JPG/PNG/HEIC/AVIF/Camera RAW) OR reference video at timestamp_sec."""
    if not path.exists():
        return None
    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return load_photo_rgb_u8(path, max_dim=max_width, fast_raw_preview=True, rotation_deg=rotation_deg)

    # Video reference frame via FFmpeg
    ffmpeg = ffmpeg_path or find_executable("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, timestamp_sec):.3f}",
            "-i", str(path),
            "-frames:v", "1",
            "-vf", f"scale='min({max_width},iw)':-2",
            "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "2",
            "pipe:1",
        ]
        try:
            raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=12, **_no_window())
            if raw:
                bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None:
                    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            pass

    # OpenCV fallback
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        if timestamp_sec > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000.0)
        ret, bgr = cap.read()
        cap.release()
        if ret and bgr is not None:
            h, w = bgr.shape[:2]
            if w > max_width:
                bgr = cv2.resize(bgr, (max_width, max(2, int(h * max_width / w))), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return None


# ==================== 1. CAMERA-AWARE ANALYTICAL DE-LOG ====================

def apply_delog_curve(rgb_f: np.ndarray, profile: Optional[CameraProfileInfo]) -> np.ndarray:
    """
    Analytical camera-profile-aware De-Log -> clean Rec.709 working baseline on float32 [0..1] RGB.
    Handles S-Log3, S-Log2, C-Log3, C-Log2, D-Log, D-Log M, V-Log, N-Log, F-Log, Apple Log, HLG, and Flat/Cine!
    """
    if profile is None or (not profile.is_log_or_flat and not profile.is_hdr):
        return rgb_f

    low = profile.profile_name.lower()
    x = np.clip(rgb_f.astype(np.float32), 0.0, 1.0)

    # Profile-specific (black_lift, white_ceil, s_curve_strength, sat_boost)
    if "s-log3" in low or "logc" in low or "v-log" in low or "apple log" in low:
        b_lift, w_ceil, contrast_k, sat_k = 0.095, 0.86, 1.38, 1.48
    elif "s-log2" in low or "c-log2" in low or "f-log2" in low or "n-log" in low or "d-log" in low and "d-log m" not in low:
        b_lift, w_ceil, contrast_k, sat_k = 0.085, 0.88, 1.32, 1.42
    elif "c-log3" in low or "c-log" in low or "d-log m" in low or "f-log" in low or "gp-log" in low:
        b_lift, w_ceil, contrast_k, sat_k = 0.065, 0.92, 1.24, 1.30
    elif profile.profile_family == ProfileFamily.HLG:
        # Gentle HLG -> Rec.709 tone roll-off
        y = np.power(x, 1.18)
        return np.clip(y, 0.0, 1.0)
    elif profile.profile_family == ProfileFamily.PQ_HDR:
        y = np.power(x, 0.88) * 1.08
        return np.clip(y, 0.0, 1.0)
    else:
        # Generic Flat / Cine / Heuristic Log
        b_lift, w_ceil, contrast_k, sat_k = 0.060, 0.93, 1.22, 1.28

    # Stretch lifted shadows & compressed highlights smoothly
    y = np.clip((x - b_lift) / max(0.2, w_ceil - b_lift), 0.0, 1.0)
    # Filmic S-curve around middle gray (0.45)
    pivot = 0.45
    y = np.where(
        y < pivot,
        pivot * np.power(np.clip(y / pivot, 0.0, 1.0), contrast_k),
        1.0 - (1.0 - pivot) * np.power(np.clip((1.0 - y) / (1.0 - pivot), 0.0, 1.0), contrast_k),
    )
    # Restore natural chroma saturation
    luma = 0.2126 * y[..., 0:1] + 0.7152 * y[..., 1:2] + 0.0722 * y[..., 2:3]
    y = luma + (y - luma) * sat_k
    return np.clip(y, 0.0, 1.0)


# ==================== 2. COLOR DNA ANALYZER ====================

def analyze_color_dna(rgb_u8: np.ndarray) -> ColorDNA:
    """Analyze cinema color characteristics: 3-way wheels, warmth/tint, contrast, saturation & 6-color palette."""
    dna = ColorDNA()
    if rgb_u8 is None or rgb_u8.size == 0:
        return dna

    small = cv2.resize(rgb_u8, (320, 180), interpolation=cv2.INTER_AREA)
    rgb_f = small.astype(np.float32) / 255.0
    luma = 0.2126 * rgb_f[:, :, 0] + 0.7152 * rgb_f[:, :, 1] + 0.0722 * rgb_f[:, :, 2]

    p5, p50, p95 = np.percentile(luma, [5, 50, 95])
    dna.mean_luma = round(float(np.mean(luma)), 3)
    dna.shadow_luma = round(float(p5), 3)
    dna.mid_luma = round(float(p50), 3)
    dna.highlight_luma = round(float(p95), 3)
    dna.contrast_span = round(float(max(0.0, p95 - p5)), 3)

    # 3-Way Zone RGB means (Shadows / Midtones / Highlights)
    flat_rgb = rgb_f.reshape(-1, 3)
    flat_y = luma.reshape(-1)
    q33, q66 = np.percentile(flat_y, [28, 72])
    sh_mask = flat_y <= q33
    md_mask = (flat_y > q33) & (flat_y < q66)
    hi_mask = flat_y >= q66
    if np.any(sh_mask):
        dna.shadow_rgb = tuple(round(float(v), 3) for v in flat_rgb[sh_mask].mean(axis=0))
    if np.any(md_mask):
        dna.mid_rgb = tuple(round(float(v), 3) for v in flat_rgb[md_mask].mean(axis=0))
    if np.any(hi_mask):
        dna.highlight_rgb = tuple(round(float(v), 3) for v in flat_rgb[hi_mask].mean(axis=0))

    # Saturation & LAB Temperature / Tint
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    dna.mean_saturation = round(float(np.mean(hsv[:, :, 1]) / 255.0), 3)

    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    dna.tint_a = round(float((np.mean(lab[:, :, 1]) - 128.0) / 40.0), 3)
    dna.warmth_b = round(float((np.mean(lab[:, :, 2]) - 128.0) / 40.0), 3)

    # Dominant 6-Color Cinema Palette via fast K-Means on subsampled pixels
    pts = cv2.resize(small, (96, 54), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    try:
        _, labels, centers = cv2.kmeans(pts, 6, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.ravel(), minlength=6)
        order = np.argsort(-counts)
        total_px = float(len(pts))
        palette: List[Tuple[str, float]] = []
        for idx in order:
            r, g, b = [int(np.clip(round(v), 0, 255)) for v in centers[idx]]
            palette.append((f"#{r:02X}{g:02X}{b:02X}", round(float(counts[idx]) / total_px, 3)))
        dna.palette_hex = palette
    except Exception:
        pass

    # Human-readable cinema color style classification
    tags = []
    # Check Teal-Orange split tone (cool shadows + warm highlights)
    sh_cool = dna.shadow_rgb[2] - dna.shadow_rgb[0]
    hi_warm = dna.highlight_rgb[0] - dna.highlight_rgb[2]
    if sh_cool > 0.025 and hi_warm > 0.025:
        tags.append("Teal & Orange Split-Tone")
    elif dna.warmth_b > 0.14:
        tags.append("Ấm / Golden Film")
    elif dna.warmth_b < -0.14:
        tags.append("Lạnh / Cinematic Cool")
    else:
        tags.append("Cân bằng trung tính")

    if dna.shadow_luma > 0.09 and dna.contrast_span < 0.72:
        tags.append("Matte / Lifted Blacks")
    elif dna.contrast_span > 0.80:
        tags.append("Tương phản cao (Punchy)")

    if dna.mean_saturation < 0.24:
        tags.append("Moody / Desaturated")
    elif dna.mean_saturation > 0.48:
        tags.append("Rực rỡ (Vibrant)")

    dna.style_summary = " · ".join(tags)
    return dna


# ==================== 3. SKIN-TONE PROTECTION & MATCH ENGINE ====================

def _compute_skin_mask(rgb_f: np.ndarray) -> np.ndarray:
    """
    Smooth skin-tone protection weight [0..1] computed in YCrCb + HSV space.
    Works identically on both 2D images (H, W, 3) and 1D LUT point arrays (N, 3)!
    """
    orig_shape = rgb_f.shape[:-1]
    pts = np.clip(rgb_f.reshape(-1, 3), 0.0, 1.0)
    r, g, b = pts[:, 0], pts[:, 1], pts[:, 2]

    # BT.601 YCrCb analytical conversion (exact & works on arbitrary N points for .cube baking!)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 0.5
    cb = (b - y) * 0.564 + 0.5

    # Smooth Gaussian falloff around classic skin-tone Cr/Cb locus (Cr ~ 0.58..0.67, Cb ~ 0.36..0.46)
    d_cr = (cr - 0.615) / 0.055
    d_cb = (cb - 0.415) / 0.055
    # Avoid masking pitch black or blown white
    luma_gate = np.clip((y - 0.12) / 0.15, 0.0, 1.0) * np.clip((0.94 - y) / 0.12, 0.0, 1.0)
    # Skin always has R > G > B slightly
    rgb_gate = np.clip((r - b - 0.03) / 0.08, 0.0, 1.0) * np.clip((r - g + 0.02) / 0.06, 0.0, 1.0)

    mask = np.exp(-0.5 * (d_cr * d_cr + d_cb * d_cb)) * luma_gate * rgb_gate
    return np.clip(mask, 0.0, 1.0).reshape(orig_shape + (1,)).astype(np.float32)


def _matrix_sqrt_spd(mat: np.ndarray, eps: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mat^{1/2}, mat^{-1/2}) for a 3x3 symmetric positive semi-definite covariance matrix."""
    vals, vecs = np.linalg.eigh(0.5 * (mat + mat.T))
    vals = np.maximum(vals, eps)
    sqrt_v = np.sqrt(vals)
    inv_sqrt_v = 1.0 / sqrt_v
    m_sqrt = (vecs * sqrt_v) @ vecs.T
    m_inv_sqrt = (vecs * inv_sqrt_v) @ vecs.T
    return m_sqrt.astype(np.float32), m_inv_sqrt.astype(np.float32)


def _fit_quantile_lut_1d(
    src_vals: np.ndarray,
    ref_vals: np.ndarray,
    n_bins: int = 256,
    clip_range: Optional[Tuple[float, float]] = (0.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Build smooth monotone 1D CDF transfer curve mapping src_vals -> ref_vals."""
    q = np.linspace(0.005, 0.995, n_bins)
    xs = np.percentile(src_vals, q * 100.0)
    ys = np.percentile(ref_vals, q * 100.0)
    # Enforce strict monotonicity in xs for safe np.interp
    xs = np.maximum.accumulate(xs + np.linspace(0.0, 1e-5, n_bins))
    # Smooth ys lightly with moving average to prevent harsh banding
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32)
    ys_pad = np.pad(ys, 2, mode="edge")
    ys_smooth = np.convolve(ys_pad, kernel, mode="valid")
    if clip_range is not None:
        ys_smooth = np.clip(ys_smooth, clip_range[0], clip_range[1])
    return xs.astype(np.float32), ys_smooth.astype(np.float32)


class ColorMatchModel:
    """
    Fitted color transfer model between a Source clip/frame and a Reference photo/video.
    Can transform ANY RGB frame at >60fps AND bake itself into an exact 33x33x33 .cube 3D LUT!
    """

    def __init__(
        self,
        src_rgb_u8: np.ndarray,
        ref_rgb_u8: np.ndarray,
        src_profile: Optional[CameraProfileInfo] = None,
        params: Optional[ColorMatchParams] = None,
    ) -> None:
        self.src_profile = src_profile
        self.params = params or ColorMatchParams()

        # Sample down for fast fitting (< 10ms)
        src_small = cv2.resize(src_rgb_u8, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ref_small = cv2.resize(ref_rgb_u8, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        if self.params.auto_delog and self.src_profile is not None:
            src_work = apply_delog_curve(src_small, self.src_profile)
        else:
            src_work = src_small

        self._src_pts = src_work.reshape(-1, 3)
        self._ref_pts = ref_small.reshape(-1, 3)

        # --- Perceptual OKLab representations (eliminates sRGB hue distortion & blotching!) ---
        sL, sa, sb = srgb_to_oklab(self._src_pts)
        rL, ra, rb = srgb_to_oklab(self._ref_pts)
        self._src_ok = np.stack([sL, sa, sb], axis=-1).astype(np.float32)
        self._ref_ok = np.stack([rL, ra, rb], axis=-1).astype(np.float32)

        # --- Fit 1: MKL 3D Optimal Linear Transport in Perceptual OKLab ---
        self._m_src_ok = self._src_ok.mean(axis=0).astype(np.float32)
        self._m_ref_ok = self._ref_ok.mean(axis=0).astype(np.float32)
        cov_s = np.cov(self._src_ok.T) + np.diag([1e-4, 2e-5, 2e-5])
        cov_r = np.cov(self._ref_ok.T) + np.diag([1e-4, 2e-5, 2e-5])
        s_sqrt, s_inv_sqrt = _matrix_sqrt_spd(cov_s, eps=1e-5)
        inner = s_sqrt @ cov_r @ s_sqrt
        inner_sqrt, _ = _matrix_sqrt_spd(inner, eps=1e-5)
        self._mkl_T_ok = (s_inv_sqrt @ inner_sqrt @ s_inv_sqrt).astype(np.float32)
        # Keep covariance gain bounded so low-saturation sources don't explode noise into blotches
        u_t, s_t, vt_t = np.linalg.svd(self._mkl_T_ok)
        s_t = np.clip(s_t, 0.35, 1.85)
        self._mkl_T_ok = (u_t * s_t) @ vt_t

        # --- Fit 2: Smooth Perceptual Lightness CDF Curve (L in OKLab) ---
        self._luma_xs, self._luma_ys = _fit_quantile_lut_1d(sL, rL, n_bins=128)
        # Anchor pure black gently so bright references don't wash deep shadows into milky gray
        self._ref_black_floor = float(np.clip(np.percentile(rL, 1.5), 0.0, 0.14))

        # --- Fit 3: 3-Way OKLab Pigment Shifts (Shadows / Midtones / Highlights) ---
        self._zone_ab_shifts: List[np.ndarray] = []
        for lo_p, hi_p in ((5, 32), (32, 70), (70, 96)):
            s_lo, s_hi = np.percentile(sL, [lo_p, hi_p])
            r_lo, r_hi = np.percentile(rL, [lo_p, hi_p])
            s_m = (sL >= s_lo) & (sL <= s_hi)
            r_m = (rL >= r_lo) & (rL <= r_hi)
            s_ab = self._src_ok[s_m, 1:3].mean(axis=0) if np.any(s_m) else self._m_src_ok[1:3]
            r_ab = self._ref_ok[r_m, 1:3].mean(axis=0) if np.any(r_m) else self._m_ref_ok[1:3]
            self._zone_ab_shifts.append(np.clip(r_ab - s_ab, -0.09, 0.09).astype(np.float32))

        # --- Fit 4: Rotated OKLab Axes for Deep IDT (zero RGB channel clipping!) ---
        self._idt_rotations: List[Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]] = []
        rot_mats = [
            np.eye(3, dtype=np.float32),
            np.array([[1.0, 0.0, 0.0], [0.0, 0.7071, -0.7071], [0.0, 0.7071, 0.7071]], dtype=np.float32),
            np.array([[0.94, 0.24, 0.24], [-0.24, 0.94, -0.24], [-0.24, 0.24, 0.94]], dtype=np.float32),
        ]
        # Orthogonalize third matrix via QR for clean invertibility
        q_mat, _ = np.linalg.qr(rot_mats[2])
        rot_mats[2] = q_mat.astype(np.float32)

        cur_s = self._src_ok.copy()
        for R in rot_mats:
            ps = cur_s @ R.T
            pr = self._ref_ok @ R.T
            curves = []
            ps_new = np.empty_like(ps)
            for ch in range(3):
                xs, ys = _fit_quantile_lut_1d(ps[:, ch], pr[:, ch], n_bins=96, clip_range=None)
                curves.append((xs, ys))
                ps_new[:, ch] = np.interp(ps[:, ch], xs, ys)
            cur_s = ps_new @ R
            self._idt_rotations.append((R, curves))

        # --- Fit 5: Reinhard Perceptual OKLab Stats ---
        self._ok_s_std = np.maximum(self._src_ok.std(axis=0), [0.04, 0.015, 0.015]).astype(np.float32)
        self._ok_r_std = np.maximum(self._ref_ok.std(axis=0), [0.04, 0.015, 0.015]).astype(np.float32)

    def transform_float_rgb(
        self,
        rgb_f: np.ndarray,
        params: Optional[ColorMatchParams] = None,
        c1_grade: Optional[CaptureOneGrade] = None,
        custom_lut: Optional[LoadedCubeLUT] = None,
        custom_lut_strength: float = 1.0,
    ) -> np.ndarray:
        """
        Apply the fitted perceptual OKLab color match + fine-tune controls to float32 [0..1] RGB of ANY shape (..., 3).
        Protects deep blacks from color bleeding/muddiness and uses smooth gamut mapping to eliminate blotches!
        """
        p = params or self.params
        base = apply_delog_curve(rgb_f, self.src_profile) if (p.auto_delog and self.src_profile is not None) else np.clip(rgb_f.astype(np.float32), 0.0, 1.0)
        orig_shape = base.shape
        pts = base.reshape(-1, 3)

        L_src, a_src, b_src = srgb_to_oklab(pts)
        ok_src = np.stack([L_src, a_src, b_src], axis=-1)

        algo = p.algorithm.lower()
        if algo == "hybrid":
            L_cdf = np.interp(L_src, self._luma_xs, self._luma_ys).astype(np.float32)
            # Black-anchored 3-way pigment shifts in OKLab (rolls cleanly to 0 for deep blacks L<=0.14!)
            w_sh = _smoothstep(0.14, 0.32, L_src) * (1.0 - _smoothstep(0.38, 0.62, L_src))
            w_hi = _smoothstep(0.62, 0.88, L_src) * (1.0 - _smoothstep(0.96, 1.0, L_src))
            w_md = _smoothstep(0.26, 0.48, L_src) * (1.0 - _smoothstep(0.68, 0.90, L_src))
            ab_shift = (
                w_sh[:, None] * self._zone_ab_shifts[0]
                + w_md[:, None] * self._zone_ab_shifts[1]
                + w_hi[:, None] * self._zone_ab_shifts[2]
            )
            mkl_ok = (ok_src - self._m_src_ok) @ self._mkl_T_ok.T + self._m_ref_ok
            ab_mat = 0.55 * (ok_src[:, 1:3] + ab_shift) + 0.45 * mkl_ok[:, 1:3]
            L_mat = 0.65 * L_cdf + 0.35 * mkl_ok[:, 0]
        elif algo == "idt":
            cur = ok_src.copy()
            for R, curves in self._idt_rotations:
                proj = cur @ R.T
                proj_new = np.empty_like(proj)
                for ch in range(3):
                    xs, ys = curves[ch]
                    proj_new[:, ch] = np.interp(proj[:, ch], xs, ys)
                cur = proj_new @ R
            L_mat = cur[:, 0]
            ab_mat = cur[:, 1:3]
        elif algo == "reinhard":
            scale = np.clip(self._ok_r_std / self._ok_s_std, 0.50, 1.80)
            ok_new = (ok_src - self._m_src_ok) * scale + self._m_ref_ok
            L_mat = ok_new[:, 0]
            ab_mat = ok_new[:, 1:3]
        else:
            # Default: MKL 3D Optimal Transport in OKLab + smooth Luma CDF anchor
            mkl_ok = (ok_src - self._m_src_ok) @ self._mkl_T_ok.T + self._m_ref_ok
            L_cdf = np.interp(L_src, self._luma_xs, self._luma_ys).astype(np.float32)
            L_mat = 0.65 * mkl_ok[:, 0] + 0.35 * L_cdf
            ab_mat = mkl_ok[:, 1:3]

        L_mat = np.clip(L_mat, 0.0, 1.0)

        # --- BLACK-ANCHOR & HIGHLIGHT-ANCHOR PROTECTION (calibrated for OKLab cube-root L!) ---
        # 1. Pure black (L_src -> 0) stays deep & clean instead of getting milky gray lift or cyan/brown fog!
        black_luma_guard = _smoothstep(0.08, 0.24, L_src)
        L_mat_safe = L_src * (1.0 - black_luma_guard) + np.maximum(L_mat, 0.0) * black_luma_guard
        # Preserve intentional gentle matte black ONLY if reference itself is lifted, capped smoothly
        if self._ref_black_floor > 0.04:
            L_mat_safe = np.maximum(L_mat_safe, self._ref_black_floor * 0.25 * (1.0 - black_luma_guard))

        # 2. Pure/deep blacks (L<=0.14 = sRGB 0..10) & specular whites never absorb foreign chroma casts!
        chroma_env = _smoothstep(0.14, 0.32, L_src) * (1.0 - _smoothstep(0.95, 1.0, L_src))
        ab_mat_safe = ok_src[:, 1:3] * (1.0 - chroma_env[:, None]) + ab_mat * chroma_env[:, None]

        # Separate Luma Match vs Color/Split-Tone Match weights in perceptual OKLab
        L_comb = L_src * (1.0 - p.luma_match) + L_mat_safe * p.luma_match
        ab_comb = ok_src[:, 1:3] * (1.0 - p.color_match) + ab_mat_safe * p.color_match

        # Skin-Tone Protection Mask (keeps natural skin pigments while preserving exposure match)
        if p.skin_protect > 0.01:
            skin_w = _compute_skin_mask(pts)
            skin_keep = skin_w * float(np.clip(p.skin_protect, 0.0, 1.0)) * 0.78
            ab_comb = ab_comb * (1.0 - skin_keep) + ok_src[:, 1:3] * skin_keep

        # Overall Strength Blend in OKLab
        st = float(np.clip(p.strength, 0.0, 1.0))
        L_out = L_src * (1.0 - st) + L_comb * st
        a_out = a_src * (1.0 - st) + ab_comb[:, 0] * st
        b_out = b_src * (1.0 - st) + ab_comb[:, 1] * st

        # Fine Creative Tweaks (if any non-zero legacy params set)
        if abs(p.warmth) > 1e-3:
            w_env = _smoothstep(0.0, 0.14, L_out) * (1.0 - _smoothstep(0.95, 1.0, L_out))
            b_out = b_out + p.warmth * 0.045 * w_env
        if abs(p.saturation) > 1e-3:
            sc_s = max(0.0, 1.0 + p.saturation)
            a_out = a_out * sc_s
            b_out = b_out * sc_s

        # Smooth Perceptual Gamut Mapping -> sRGB (ZERO harsh channel clipping!)
        out = oklab_to_srgb_gamut_safe(L_out, a_out, b_out)

        if abs(p.exposure) > 1e-3:
            out = np.clip(out * float(2.0 ** (p.exposure * 0.75)), 0.0, 1.0)
        if abs(p.contrast) > 1e-3:
            pivot = 0.46
            pw = float(np.exp(p.contrast * 0.85))
            out = np.where(
                out < pivot,
                pivot * np.power(np.clip(out / pivot, 0.0, 1.0), pw),
                1.0 - (1.0 - pivot) * np.power(np.clip((1.0 - out) / (1.0 - pivot), 0.0, 1.0), pw),
            )

        res = np.clip(out, 0.0, 1.0).reshape(orig_shape).astype(np.float32)
        if custom_lut is not None and custom_lut_strength > 1e-3:
            res = apply_loaded_lut_float(res, custom_lut, strength=custom_lut_strength)
        if c1_grade is not None:
            res = apply_capture_one_color_only(res, c1_grade)
        return res

    def transform_u8(
        self,
        rgb_u8: np.ndarray,
        params: Optional[ColorMatchParams] = None,
        c1_grade: Optional[CaptureOneGrade] = None,
        custom_lut: Optional[LoadedCubeLUT] = None,
        custom_lut_strength: float = 1.0,
    ) -> np.ndarray:
        """Continuous float32 pipeline with single final 8-bit quantization (eliminates double-8bit shadow banding!)."""
        out_f = self.transform_float_rgb(
            rgb_u8.astype(np.float32) / 255.0,
            params=params,
            c1_grade=None,
            custom_lut=custom_lut,
            custom_lut_strength=custom_lut_strength,
        )
        if c1_grade is not None:
            out_f = apply_capture_one_full_image_float(out_f, c1_grade)
        return np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)

    def bake_cube_lut(
        self,
        out_cube_path: Path,
        size: int = 33,
        title: str = "vLap_V1_1_ColorMatch",
        params: Optional[ColorMatchParams] = None,
        c1_grade: Optional[CaptureOneGrade] = None,
        custom_lut: Optional[LoadedCubeLUT] = None,
        custom_lut_strength: float = 1.0,
    ) -> Path:
        """
        Bake the complete color pipeline (Auto De-Log + Color Match + Personal .cube LUT + Capture One Grade / Film Recipe)
        into a universal Iridas 3D .cube LUT (33x33x33) ready for FFmpeg, Premiere Pro 2022+, DaVinci Resolve 19+, and Photoshop!
        """
        grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
        b, g, r = np.meshgrid(grid, grid, grid, indexing="ij")
        lattice = np.stack([r, g, b], axis=-1).reshape(-1, 3)

        transformed = self.transform_float_rgb(
            lattice,
            params=params,
            c1_grade=c1_grade,
            custom_lut=custom_lut,
            custom_lut_strength=custom_lut_strength,
        )

        out_cube_path.parent.mkdir(parents=True, exist_ok=True)
        header = [
            f'TITLE "{title}"',
            "# Generated by v-Lap V1.1 Color Match & Film Studio",
            f"LUT_3D_SIZE {size}",
            "DOMAIN_MIN 0.0 0.0 0.0",
            "DOMAIN_MAX 1.0 1.0 1.0",
            "",
        ]
        lines = [f"{rv:.6f} {gv:.6f} {bv:.6f}" for rv, gv, bv in transformed]
        out_cube_path.write_text("\n".join(header + lines) + "\n", encoding="utf-8")
        return out_cube_path


def bake_c1_grade_cube_lut(
    c1_grade: CaptureOneGrade,
    out_cube_path: Path,
    src_profile: Optional[CameraProfileInfo] = None,
    auto_delog: bool = True,
    size: int = 33,
    title: str = "vLap_V1_1_FilmRecipe",
    custom_lut: Optional[LoadedCubeLUT] = None,
    custom_lut_strength: float = 1.0,
) -> Path:
    """Bake a standalone Personal .cube LUT + Capture One Grade / Camera Film Simulation into a .cube 3D LUT."""
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b, g, r = np.meshgrid(grid, grid, grid, indexing="ij")
    lattice = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    if auto_delog and src_profile is not None:
        lattice = apply_delog_curve(lattice, src_profile)
    if custom_lut is not None and custom_lut_strength > 1e-3:
        lattice = apply_loaded_lut_float(lattice, custom_lut, strength=custom_lut_strength)
    transformed = apply_capture_one_color_only(lattice, c1_grade)
    out_cube_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f'TITLE "{title}"',
        "# Generated by v-Lap V1.1 Film Simulation & Personal LUT Engine",
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]
    lines = [f"{rv:.6f} {gv:.6f} {bv:.6f}" for rv, gv, bv in transformed]
    out_cube_path.write_text("\n".join(header + lines) + "\n", encoding="utf-8")
    return out_cube_path


# ==================== 4. INSTALL LUT INTO RESOLVE 19+ / PREMIERE PRO ====================

def install_lut_to_nles(cube_path: Path) -> List[str]:
    """Copy a generated .cube LUT into DaVinci Resolve 19+ & Adobe Premiere Pro LUT directories."""
    installed: List[str] = []
    if os.name != "nt" or not cube_path.exists():
        return installed

    # 1. DaVinci Resolve 19+ Global LUT Folder
    prog_data = Path(os.environ.get("PROGRAMDATA", "C:/ProgramData"))
    resolve_lut_dir = prog_data / "Blackmagic Design" / "DaVinci Resolve" / "Support" / "LUT" / "v-Lap"
    try:
        resolve_lut_dir.mkdir(parents=True, exist_ok=True)
        dst = resolve_lut_dir / cube_path.name
        shutil.copy2(str(cube_path), str(dst))
        installed.append(f"DaVinci Resolve 19+: {dst}")
    except Exception:
        pass

    # 2. Adobe Premiere Pro Common Creative LUTs Folder
    prem_lut_dir = Path(os.environ.get("APPDATA", "")) / "Adobe" / "Common" / "LUTs" / "Creative"
    try:
        prem_lut_dir.mkdir(parents=True, exist_ok=True)
        dst = prem_lut_dir / cube_path.name
        shutil.copy2(str(cube_path), str(dst))
        installed.append(f"Adobe Premiere Pro 2022+: {dst}")
    except Exception:
        pass

    return installed


# ==================== 5. DIRECT FFMPEG LUT3D VIDEO RENDER (SINGLE & BATCH) ====================

def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape Windows path (e.g. C:/dir/lut.cube -> C\\:/dir/lut.cube) for FFmpeg lut3d filter."""
    p = path.resolve().as_posix()
    return p.replace(":", "\\:").replace("'", "\\'")


def render_graded_video(
    item: VideoAnalysisResult,
    cube_lut_path: Path,
    output_path: Path,
    respect_trim: bool = True,
    ffmpeg_path: Optional[str] = None,
) -> Tuple[bool, str]:
    """Apply a baked 3D .cube LUT directly to a video clip via FFmpeg lut3d and export high-quality MP4."""
    ffmpeg = ffmpeg_path or find_executable("ffmpeg")
    if not ffmpeg:
        return False, "Không tìm thấy FFmpeg."
    if not item.file_path.exists():
        return False, f"Không tìm thấy file video: {item.file_path}"
    if not cube_lut_path.exists():
        return False, f"Không tìm thấy file LUT: {cube_lut_path}"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lut_escaped = _escape_ffmpeg_filter_path(cube_lut_path)

    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    if respect_trim and item.has_trim:
        dur = max(0.1, item.effective_out_sec - item.trim_in_sec)
        cmd += ["-ss", f"{item.trim_in_sec:.3f}", "-i", str(item.file_path), "-t", f"{dur:.3f}"]
    else:
        cmd += ["-i", str(item.file_path)]

    cmd += [
        "-vf", f"lut3d=file='{lut_escaped}':interp=tetrahedral,format=yuv420p",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
    ]
    if item.metadata.has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", str(output_path)]

    try:
        subprocess.run(cmd, check=True, stderr=subprocess.PIPE, timeout=600, **_no_window())
        return True, f"Đã xuất video áp màu: {output_path.name}"
    except subprocess.CalledProcessError as exc:
        return False, exc.stderr.decode("utf-8", errors="ignore") or str(exc)


def batch_match_and_render(
    clips: Sequence[VideoAnalysisResult],
    ref_rgb_u8: Optional[np.ndarray],
    params: ColorMatchParams,
    out_dir: Path,
    export_luts_alongside: bool = True,
    ffmpeg_path: Optional[str] = None,
    progress_cb: Optional[ProgressCB] = None,
    c1_grade: Optional[CaptureOneGrade] = None,
    custom_lut: Optional[LoadedCubeLUT] = None,
    custom_lut_strength: float = 1.0,
) -> Tuple[int, List[str]]:
    """
    Match & render a batch of clips (even mixed cameras like S-Log3 + D-Log M + Rec.709!)
    to a Reference Look, Personal .cube LUT, and/or Camera Film Simulation Recipe!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ok_n = 0
    errs: List[str] = []
    total = len(clips)

    for idx, item in enumerate(clips, start=1):
        if progress_cb:
            progress_cb(idx, total, f"Đang phân tích & áp màu ({idx}/{total}): {item.filename}")

        lut_path = (
            out_dir / f"{item.file_path.stem}_matched.cube"
            if export_luts_alongside
            else Path(tempfile.gettempdir()) / f"vlap_tmp_{idx}.cube"
        )
        if ref_rgb_u8 is not None:
            mid_ts = max(0.0, item.trim_in_sec + item.trimmed_duration_sec * 0.5)
            src_frame = load_reference_frame(item.file_path, timestamp_sec=mid_ts, max_width=640, ffmpeg_path=ffmpeg_path)
            if src_frame is None:
                errs.append(f"{item.filename}: Không trích xuất được khung hình")
                continue
            model = ColorMatchModel(src_frame, ref_rgb_u8, src_profile=item.metadata.camera_profile, params=params)
            model.bake_cube_lut(
                lut_path,
                size=33,
                title=f"vLap_{item.file_path.stem}",
                params=params,
                c1_grade=c1_grade,
                custom_lut=custom_lut,
                custom_lut_strength=custom_lut_strength,
            )
        elif c1_grade is not None or custom_lut is not None:
            bake_c1_grade_cube_lut(
                c1_grade or CaptureOneGrade(),
                lut_path,
                src_profile=item.metadata.camera_profile,
                auto_delog=params.auto_delog,
                size=33,
                title=f"vLap_{item.file_path.stem}",
                custom_lut=custom_lut,
                custom_lut_strength=custom_lut_strength,
            )
        else:
            errs.append(f"{item.filename}: Chưa chọn ảnh mẫu, LUT hoặc công thức màu film")
            continue

        out_mp4 = out_dir / f"{item.file_path.stem}_graded.mp4"
        ok, msg = render_graded_video(item, lut_path, out_mp4, respect_trim=True, ffmpeg_path=ffmpeg_path)
        if not export_luts_alongside and lut_path.exists():
            try:
                lut_path.unlink()
            except Exception:
                pass
        if ok:
            ok_n += 1
        else:
            errs.append(f"{item.filename}: {msg}")

    return ok_n, errs
