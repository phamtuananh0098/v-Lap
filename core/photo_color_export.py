"""Native Photo Grading Preset & Look Exporters for v-Lap V1.1:
- Adobe Lightroom Classic / Lightroom CC / Adobe Camera Raw (.xmp Develop Preset)
  with 3-Way Color Grading Wheels, RGB & Luma Point Tone Curves, 8-Channel HSL Color Mixer,
  Exposure / Contrast / Shadows / Highlights / Whites / Blacks / Vibrance / Saturation / Temp / Tint!
- Capture One Pro (.costyle Style XML)
  with Luma + R/G/B Curves, 3-Way Color Balance (Shadow / Midtone / Highlight), Exposure / Contrast / Saturation / HDR!
- Adobe Photoshop (.cube 3D LUT + Auto-Apply Non-Destructive Color Lookup Adjustment Layer .jsx Script)
- Direct 1-Click Auto-Installer into Lightroom/ACR, Capture One, and Photoshop preset/LUT folders on Windows!
"""

from __future__ import annotations

import colorsys
import os
import shutil
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from PIL import Image

from core.capture_one_grade import (
    CaptureOneGrade,
    apply_capture_one_color_only,
    apply_capture_one_full_image,
    apply_capture_one_full_image_float,
)
from core.color_matcher import ColorDNA, ColorMatchModel, ColorMatchParams, analyze_color_dna
from core.photo_io import load_photo_rgb_u8
from core.preset_library import LoadedCubeLUT, apply_loaded_lut_float


@dataclass
class InstalledPhotoApps:
    photoshop_dirs: List[Path] = field(default_factory=list)
    lightroom_acr_settings_dir: Optional[Path] = None
    capture_one_styles_dir: Optional[Path] = None

    @property
    def summary(self) -> str:
        parts = []
        if self.photoshop_dirs:
            parts.append(f"Photoshop ({self.photoshop_dirs[0].name})")
        if self.lightroom_acr_settings_dir:
            parts.append("Lightroom / Camera Raw")
        if self.capture_one_styles_dir:
            parts.append("Capture One")
        return " · ".join(parts) if parts else "Chưa phát hiện cài đặt sẵn (vẫn xuất file .xmp / .costyle / .cube / .jsx bình thường)"


def detect_installed_photo_apps() -> InstalledPhotoApps:
    info = InstalledPhotoApps()
    if os.name == "nt":
        adobe_root = Path("C:/Program Files/Adobe")
        if adobe_root.exists():
            info.photoshop_dirs = sorted(adobe_root.glob("Adobe Photoshop*"), reverse=True)

        appdata = Path(os.environ.get("APPDATA", ""))
        if appdata.exists():
            acr_dir = appdata / "Adobe" / "CameraRaw" / "Settings"
            info.lightroom_acr_settings_dir = acr_dir

        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        if local_app.exists():
            c1_root = local_app / "CaptureOne"
            if c1_root.exists():
                # Styles50 is standard across Capture One 12..16+ (20/21/22/23/Pro)
                info.capture_one_styles_dir = c1_root / "Styles50"
            elif Path("C:/Program Files/Capture One").exists():
                info.capture_one_styles_dir = c1_root / "Styles50"
    return info


# ==================== EXTRACT PARAMETRIC GRADING PARAMETERS FROM 3D COLOR MODEL ====================

def _rgb_to_wheel_hsl(r_shift: float, g_shift: float, b_shift: float, gain: float = 180.0) -> Tuple[int, int]:
    """Convert a tiny RGB tint shift vector into (hue_deg 0..359, sat_0_100) for 3-Way Color Grading wheels."""
    # Center around 0.5 gray so neutral shift -> sat = 0
    base = np.array([0.5 + r_shift, 0.5 + g_shift, 0.5 + b_shift], dtype=np.float32)
    base = np.clip(base, 0.01, 0.99)
    h, _l, s = colorsys.rgb_to_hls(float(base[0]), float(base[1]), float(base[2]))
    hue_deg = int(round(h * 360.0)) % 360
    sat_pct = int(round(np.clip(s * gain, 0.0, 100.0)))
    return hue_deg, sat_pct


def _sample_channel_curves(model: ColorMatchModel, params: ColorMatchParams, n_pts: int = 7) -> Dict[str, List[Tuple[float, float]]]:
    """
    Sample neutral gray ramp [0..1] through the fitted ColorMatchModel to extract smooth
    Luma, Red, Green, and Blue 1D Tone Curves (for Lightroom PV2012 & Capture One Curves!).
    """
    xs = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    gray_ramp = np.stack([xs, xs, xs], axis=-1)
    # Use neutral non-delogged curve for photo RAW/JPEG presets so presets don't over-crush normal photos
    p_photo = ColorMatchParams(
        algorithm=params.algorithm,
        strength=params.strength,
        luma_match=params.luma_match,
        color_match=params.color_match,
        skin_protect=params.skin_protect,
        auto_delog=False,
        exposure=params.exposure,
        contrast=params.contrast,
        saturation=params.saturation,
        warmth=params.warmth,
    )
    out = model.transform_float_rgb(gray_ramp, params=p_photo)
    luma_out = 0.2126 * out[:, 0] + 0.7152 * out[:, 1] + 0.0722 * out[:, 2]

    def _to_pairs(arr: np.ndarray) -> List[Tuple[float, float]]:
        mono = np.maximum.accumulate(np.clip(arr, 0.0, 1.0))
        return [(round(float(x), 4), round(float(y), 4)) for x, y in zip(xs, mono)]

    return {
        "luma": _to_pairs(luma_out),
        "red": _to_pairs(out[:, 0]),
        "green": _to_pairs(out[:, 1]),
        "blue": _to_pairs(out[:, 2]),
    }


def _sample_hsl_8band(model: ColorMatchModel, params: ColorMatchParams) -> Dict[str, Tuple[int, int, int]]:
    """
    Probe the 3D color transfer model at Lightroom's 8 canonical hue bands
    (Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta) to derive exact HSL Hue/Sat/Lum shifts!
    """
    # Canonical hue centers in degrees
    bands = [
        ("Red", 0.0),
        ("Orange", 30.0),
        ("Yellow", 58.0),
        ("Green", 120.0),
        ("Aqua", 180.0),
        ("Blue", 225.0),
        ("Purple", 275.0),
        ("Magenta", 315.0),
    ]
    p_photo = ColorMatchParams(
        algorithm=params.algorithm,
        strength=params.strength,
        luma_match=params.luma_match,
        color_match=params.color_match,
        skin_protect=params.skin_protect,
        auto_delog=False,
        exposure=0.0,
        contrast=0.0,
        saturation=params.saturation,
        warmth=params.warmth,
    )

    probes = []
    for _name, h_deg in bands:
        r, g, b = colorsys.hls_to_rgb(h_deg / 360.0, 0.50, 0.65)
        probes.append([r, g, b])
    in_arr = np.array(probes, dtype=np.float32)
    out_arr = model.transform_float_rgb(in_arr, params=p_photo)

    result: Dict[str, Tuple[int, int, int]] = {}
    for idx, (name, h_deg) in enumerate(bands):
        h_out, l_out, s_out = colorsys.rgb_to_hls(float(out_arr[idx, 0]), float(out_arr[idx, 1]), float(out_arr[idx, 2]))
        dh = (h_out * 360.0 - h_deg + 180.0) % 360.0 - 180.0
        hue_adj = int(np.clip(round(dh * 1.4), -60, 60))
        sat_adj = int(np.clip(round((s_out - 0.65) * 140.0), -80, 80))
        lum_adj = int(np.clip(round((l_out - 0.50) * 120.0), -60, 60))
        # Extra gentle clamp on Orange (skin tones!) when skin protection is active
        if name == "Orange" and params.skin_protect > 0.3:
            damp = 1.0 - 0.65 * params.skin_protect
            hue_adj = int(round(hue_adj * damp))
            sat_adj = int(round(sat_adj * damp))
        result[name] = (hue_adj, sat_adj, lum_adj)
    return result


def _derive_parametric_grade(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    model: ColorMatchModel,
    params: ColorMatchParams,
) -> dict:
    """Compute unified parametric color adjustments (Exposure, Contrast, 3-Way Wheels, Curves, 8-Band HSL)."""
    src_dna: ColorDNA = analyze_color_dna(src_rgb)
    ref_dna: ColorDNA = analyze_color_dna(ref_rgb)
    strength = float(np.clip(params.strength, 0.0, 1.0))

    # Core tonal deltas
    exp_delta = float(np.clip((ref_dna.mid_luma - src_dna.mid_luma) * 2.2 * params.luma_match * strength + params.exposure, -2.0, 2.0))
    contrast_adj = int(np.clip(round(((ref_dna.contrast_span - src_dna.contrast_span) * 90.0 * params.luma_match + params.contrast * 60.0) * strength), -65, 75))
    shadows_adj = int(np.clip(round((ref_dna.shadow_luma - src_dna.shadow_luma) * 180.0 * params.luma_match * strength), -70, 70))
    highlights_adj = int(np.clip(round((ref_dna.highlight_luma - src_dna.highlight_luma) * 160.0 * params.luma_match * strength), -75, 65))
    blacks_adj = int(np.clip(round((ref_dna.shadow_luma - 0.05) * 140.0 * params.luma_match * strength), -50, 50))
    whites_adj = int(np.clip(round((ref_dna.highlight_luma - 0.90) * 120.0 * params.luma_match * strength), -50, 50))

    # Relative Temperature & Tint shifts
    temp_adj = int(np.clip(round(((ref_dna.warmth_b - src_dna.warmth_b) * 35.0 * params.color_match + params.warmth * 35.0) * strength), -45, 45))
    tint_adj = int(np.clip(round((ref_dna.tint_a - src_dna.tint_a) * 28.0 * params.color_match * strength), -35, 35))

    sat_adj = int(np.clip(round(((ref_dna.mean_saturation - src_dna.mean_saturation) * 110.0 * params.color_match + params.saturation * 70.0) * strength), -70, 70))
    vib_adj = int(np.clip(round(sat_adj * 0.65), -50, 50))

    # 3-Way Color Grading Wheels from Reference vs Source zone shifts
    sh_d = (np.array(ref_dna.shadow_rgb) - np.array(src_dna.shadow_rgb)) * params.color_match * strength
    md_d = (np.array(ref_dna.mid_rgb) - np.array(src_dna.mid_rgb)) * params.color_match * strength
    hi_d = (np.array(ref_dna.highlight_rgb) - np.array(src_dna.highlight_rgb)) * params.color_match * strength
    # Remove luma component from wheel tints so wheels only shift hue/chroma
    sh_d = sh_d - float(np.mean(sh_d))
    md_d = md_d - float(np.mean(md_d))
    hi_d = hi_d - float(np.mean(hi_d))

    sh_h, sh_s = _rgb_to_wheel_hsl(float(sh_d[0]), float(sh_d[1]), float(sh_d[2]))
    md_h, md_s = _rgb_to_wheel_hsl(float(md_d[0]), float(md_d[1]), float(md_d[2]))
    hi_h, hi_s = _rgb_to_wheel_hsl(float(hi_d[0]), float(hi_d[1]), float(hi_d[2]))

    curves = _sample_channel_curves(model, params, n_pts=7)
    hsl8 = _sample_hsl_8band(model, params)

    return {
        "exposure": round(exp_delta, 2),
        "contrast": contrast_adj,
        "highlights": highlights_adj,
        "shadows": shadows_adj,
        "whites": whites_adj,
        "blacks": blacks_adj,
        "temp": temp_adj,
        "tint": tint_adj,
        "saturation": sat_adj,
        "vibrance": vib_adj,
        "wheels": {
            "shadow": (sh_h, sh_s, int(np.clip(shadows_adj // 3, -30, 30))),
            "midtone": (md_h, md_s, 0),
            "highlight": (hi_h, hi_s, int(np.clip(highlights_adj // 3, -30, 30))),
        },
        "curves": curves,
        "hsl": hsl8,
        "style_summary": ref_dna.style_summary,
    }


def _merge_c1_into_grade(g: dict, c1: Optional[CaptureOneGrade]) -> dict:
    """Merge user's Capture One Pro deep adjustments & Film Simulation recipe into the export dictionary."""
    if c1 is None:
        g.setdefault("brightness", 0)
        g.setdefault("clarity", 0)
        g.setdefault("structure", 0)
        g.setdefault("dehaze", 0)
        g.setdefault("vignetting", 0)
        g.setdefault("sharp_amount", 0)
        g.setdefault("sharp_radius", 0.8)
        g.setdefault("nr_luminance", 0)
        g.setdefault("nr_color", 0)
        g.setdefault("grain_type", "Fine Grain")
        g.setdefault("grain_impact", 0)
        g.setdefault("grain_granularity", 35)
        g.setdefault("bw_enabled", False)
        g.setdefault("bw_mix", (0, 0, 0, 0, 0, 0))
        g.setdefault("wb_kelvin", 5500)
        g.setdefault("wb_tint", 0)
        g.setdefault("levels", None)
        return g

    g["exposure"] = round(float(np.clip(g["exposure"] + c1.exposure, -4.0, 4.0)), 2)
    g["contrast"] = int(np.clip(round(g["contrast"] + c1.contrast), -80, 80))
    g["brightness"] = int(np.clip(round(c1.brightness), -50, 50))
    g["saturation"] = int(np.clip(round(g["saturation"] + c1.saturation), -100, 100))
    g["highlights"] = int(np.clip(round(g["highlights"] + c1.hdr_highlight), -100, 100))
    g["shadows"] = int(np.clip(round(g["shadows"] + c1.hdr_shadow), -100, 100))
    g["whites"] = int(np.clip(round(g["whites"] + c1.hdr_white), -100, 100))
    g["blacks"] = int(np.clip(round(g["blacks"] + c1.hdr_black), -100, 100))
    g["temp"] = int(np.clip(round(g["temp"] + (c1.wb_kelvin - 5500) / 80.0), -60, 60))
    g["tint"] = int(np.clip(round(g["tint"] + c1.wb_tint), -50, 50))
    g["wb_kelvin"] = int(c1.wb_kelvin)
    g["wb_tint"] = round(float(c1.wb_tint), 1)

    # Combine 3-Way Color Balance wheels (prefer C1 wheel when non-zero)
    if c1.cb_shadow_sat > 0.5 or abs(c1.cb_shadow_lum) > 0.5:
        g["wheels"]["shadow"] = (int(c1.cb_shadow_hue), int(c1.cb_shadow_sat), int(c1.cb_shadow_lum))
    if c1.cb_mid_sat > 0.5 or abs(c1.cb_mid_lum) > 0.5:
        g["wheels"]["midtone"] = (int(c1.cb_mid_hue), int(c1.cb_mid_sat), int(c1.cb_mid_lum))
    if c1.cb_high_sat > 0.5 or abs(c1.cb_high_lum) > 0.5:
        g["wheels"]["highlight"] = (int(c1.cb_high_hue), int(c1.cb_high_sat), int(c1.cb_high_lum))

    # Add 8-Band HSL adjustments (map Cyan -> Aqua for Lightroom!)
    for band, (h_v, s_v, l_v) in c1.color_editor_basic.items():
        lr_band = "Aqua" if band == "Cyan" else band
        if lr_band in g["hsl"]:
            oh, os_, ol = g["hsl"][lr_band]
            g["hsl"][lr_band] = (
                int(np.clip(round(oh + h_v * 2.0), -100, 100)),
                int(np.clip(round(os_ + s_v), -100, 100)),
                int(np.clip(round(ol + l_v), -100, 100)),
            )

    # Use explicit C1 curves if edited from identity
    for k_c1, k_g in (("Luma", "luma"), ("RGB", "luma"), ("Red", "red"), ("Green", "green"), ("Blue", "blue")):
        pts = c1.curves.get(k_c1, [])
        if len(pts) > 2 or (len(pts) == 2 and (abs(pts[0][1]) > 0.005 or abs(pts[1][1] - 1.0) > 0.005)):
            g["curves"][k_g] = [(round(float(x), 4), round(float(y), 4)) for x, y in pts]

    g["clarity"] = int(round(c1.clarity))
    g["structure"] = int(round(c1.structure))
    g["dehaze"] = int(round(c1.dehaze))
    g["vignetting"] = int(round(c1.vignetting))
    g["sharp_amount"] = int(round(c1.sharp_amount))
    g["sharp_radius"] = round(float(c1.sharp_radius), 1)
    g["nr_luminance"] = int(round(c1.nr_luminance))
    g["nr_color"] = int(round(c1.nr_color))
    g["grain_type"] = c1.grain_type
    g["grain_impact"] = int(round(c1.grain_impact))
    g["grain_granularity"] = int(round(c1.grain_granularity))
    g["bw_enabled"] = bool(c1.bw_enabled)
    g["bw_mix"] = (
        int(round(c1.bw_red)),
        int(round(c1.bw_yellow)),
        int(round(c1.bw_green)),
        int(round(c1.bw_cyan)),
        int(round(c1.bw_blue)),
        int(round(c1.bw_magenta)),
    )
    g["levels"] = c1.levels
    if c1.recipe_name and "Mặc định" not in c1.recipe_name:
        g["style_summary"] = f"{c1.recipe_name} | {g['style_summary']}"
    return g


def _neutral_base_grade(c1: CaptureOneGrade) -> dict:
    """Create a zeroed base grade dict when exporting a pure Camera Film Simulation without a Reference image."""
    base = {
        "exposure": 0.0, "contrast": 0, "highlights": 0, "shadows": 0, "whites": 0, "blacks": 0,
        "temp": 0, "tint": 0, "saturation": 0, "vibrance": 0,
        "wheels": {"shadow": (0, 0, 0), "midtone": (0, 0, 0), "highlight": (0, 0, 0)},
        "curves": {
            "luma": [(0.0, 0.0), (1.0, 1.0)],
            "red": [(0.0, 0.0), (1.0, 1.0)],
            "green": [(0.0, 0.0), (1.0, 1.0)],
            "blue": [(0.0, 0.0), (1.0, 1.0)],
        },
        "hsl": {b: (0, 0, 0) for b in ("Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta")},
        "style_summary": c1.recipe_name,
    }
    return _merge_c1_into_grade(base, c1)


# ==================== 1. ADOBE LIGHTROOM / CAMERA RAW (.XMP PRESET) ====================

def export_lightroom_xmp(
    src_rgb: Optional[np.ndarray],
    ref_rgb: Optional[np.ndarray],
    model: Optional[ColorMatchModel],
    params: ColorMatchParams,
    out_xmp_path: Path,
    preset_name: str = "v-Lap Color Match",
    group_name: str = "v-Lap V1.1",
    c1_grade: Optional[CaptureOneGrade] = None,
) -> Path:
    """
    Export a full native Adobe Lightroom Classic / Lightroom CC / Adobe Camera Raw Develop Preset (.xmp).
    Includes Basic Tone, WB, Clarity/Texture/Dehaze, Vignette, Film Grain, B&W 6-Channel Mixer,
    3-Way Color Grading Wheels, 8-Band HSL, and RGB Point Curves!
    """
    if src_rgb is not None and ref_rgb is not None and model is not None:
        g = _merge_c1_into_grade(_derive_parametric_grade(src_rgb, ref_rgb, model, params), c1_grade)
    elif c1_grade is not None:
        g = _neutral_base_grade(c1_grade)
    else:
        g = _neutral_base_grade(CaptureOneGrade())

    preset_uuid = uuid.uuid4().hex.upper()

    sh_h, sh_s, sh_l = g["wheels"]["shadow"]
    md_h, md_s, md_l = g["wheels"]["midtone"]
    hi_h, hi_s, hi_l = g["wheels"]["highlight"]
    bw_r, bw_y, bw_g, bw_c, bw_b, bw_m = g["bw_mix"]

    def _curve_li(pairs: List[Tuple[float, float]]) -> str:
        items = []
        for x, y in pairs:
            xi = int(round(x * 255))
            yi = int(round(y * 255))
            items.append(f"     <rdf:li>{xi}, {yi}</rdf:li>")
        return "\n".join(items)

    hsl_attrs = []
    for band, (h_v, s_v, l_v) in g["hsl"].items():
        hsl_attrs.append(f'   crs:HueAdjustment{band}="{h_v:+d}"')
        hsl_attrs.append(f'   crs:SaturationAdjustment{band}="{s_v:+d}"')
        hsl_attrs.append(f'   crs:LuminanceAdjustment{band}="{l_v:+d}"')
    hsl_block = "\n".join(hsl_attrs)

    safe_name = xml_escape(preset_name)
    safe_group = xml_escape(group_name)
    safe_style = xml_escape(g["style_summary"])

    xmp_text = f'''<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000 1.000000, 0000/00/00-00:00:00        ">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
   crs:PresetType="Normal"
   crs:Cluster=""
   crs:UUID="{preset_uuid}"
   crs:SupportsAmount2="True"
   crs:SupportsAmount="True"
   crs:SupportsColor="True"
   crs:SupportsMonochrome="True"
   crs:SupportsHighDynamicRange="True"
   crs:SupportsNormalDynamicRange="True"
   crs:SupportsSceneReferred="True"
   crs:SupportsOutputReferred="True"
   crs:RequiresRGBTables="False"
   crs:Version="16.0"
   crs:ProcessVersion="15.4"
   crs:ConvertToGrayscale="{'True' if g['bw_enabled'] else 'False'}"
   crs:IncrementalTemperature="{g['temp']:+d}"
   crs:IncrementalTint="{g['tint']:+d}"
   crs:Exposure2012="{g['exposure']:+.2f}"
   crs:Contrast2012="{g['contrast']:+d}"
   crs:Highlights2012="{g['highlights']:+d}"
   crs:Shadows2012="{g['shadows']:+d}"
   crs:Whites2012="{g['whites']:+d}"
   crs:Blacks2012="{g['blacks']:+d}"
   crs:Texture="{g['structure']:+d}"
   crs:Clarity2012="{g['clarity']:+d}"
   crs:Dehaze="{g['dehaze']:+d}"
   crs:Vibrance="{g['vibrance']:+d}"
   crs:Saturation="{g['saturation']:+d}"
   crs:Sharpness="{min(150, max(0, g['sharp_amount']))}"
   crs:SharpenRadius="{g['sharp_radius']:.1f}"
   crs:LuminanceSmoothing="{g['nr_luminance']}"
   crs:ColorNoiseReduction="{g['nr_color']}"
   crs:PostCropVignetteAmount="{g['vignetting']:+d}"
   crs:GrainAmount="{g['grain_impact']}"
   crs:GrainSize="{g['grain_granularity']}"
   crs:GrainFrequency="50"
   crs:GrayMixerRed="{bw_r:+d}"
   crs:GrayMixerOrange="{int(round((bw_r + bw_y) * 0.5)):+d}"
   crs:GrayMixerYellow="{bw_y:+d}"
   crs:GrayMixerGreen="{bw_g:+d}"
   crs:GrayMixerAqua="{bw_c:+d}"
   crs:GrayMixerBlue="{bw_b:+d}"
   crs:GrayMixerPurple="{int(round((bw_b + bw_m) * 0.5)):+d}"
   crs:GrayMixerMagenta="{bw_m:+d}"
{hsl_block}
   crs:ColorGradeShadowHue="{sh_h}"
   crs:ColorGradeShadowSat="{sh_s}"
   crs:ColorGradeShadowLum="{sh_l:+d}"
   crs:ColorGradeMidtoneHue="{md_h}"
   crs:ColorGradeMidtoneSat="{md_s}"
   crs:ColorGradeMidtoneLum="{md_l:+d}"
   crs:ColorGradeHighlightHue="{hi_h}"
   crs:ColorGradeHighlightSat="{hi_s}"
   crs:ColorGradeHighlightLum="{hi_l:+d}"
   crs:ColorGradeBlending="60"
   crs:ColorGradeGlobalHue="0"
   crs:ColorGradeGlobalSat="0"
   crs:ColorGradeGlobalLum="0"
   crs:ToneCurveName2012="Custom"
   crs:HasSettings="True">
   <crs:Name>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{safe_name}</rdf:li>
    </rdf:Alt>
   </crs:Name>
   <crs:ShortName>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{safe_name}</rdf:li>
    </rdf:Alt>
   </crs:ShortName>
   <crs:SortName>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{safe_name}</rdf:li>
    </rdf:Alt>
   </crs:SortName>
   <crs:Group>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">{safe_group}</rdf:li>
    </rdf:Alt>
   </crs:Group>
   <crs:Description>
    <rdf:Alt>
     <rdf:li xml:lang="x-default">Generated by v-Lap V1.1 Color Match Studio ({safe_style})</rdf:li>
    </rdf:Alt>
   </crs:Description>
   <crs:ToneCurvePV2012>
    <rdf:Seq>
{_curve_li(g['curves']['luma'])}
    </rdf:Seq>
   </crs:ToneCurvePV2012>
   <crs:ToneCurvePV2012Red>
    <rdf:Seq>
{_curve_li(g['curves']['red'])}
    </rdf:Seq>
   </crs:ToneCurvePV2012Red>
   <crs:ToneCurvePV2012Green>
    <rdf:Seq>
{_curve_li(g['curves']['green'])}
    </rdf:Seq>
   </crs:ToneCurvePV2012Green>
   <crs:ToneCurvePV2012Blue>
    <rdf:Seq>
{_curve_li(g['curves']['blue'])}
    </rdf:Seq>
   </crs:ToneCurvePV2012Blue>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
'''
    out_xmp_path.parent.mkdir(parents=True, exist_ok=True)
    out_xmp_path.write_text(xmp_text, encoding="utf-8")
    return out_xmp_path


# ==================== 2. CAPTURE ONE PRO (.COSTYLE STYLE) ====================

def export_capture_one_style(
    src_rgb: Optional[np.ndarray],
    ref_rgb: Optional[np.ndarray],
    model: Optional[ColorMatchModel],
    params: ColorMatchParams,
    out_costyle_path: Path,
    c1_grade: Optional[CaptureOneGrade] = None,
) -> Path:
    """
    Export a complete native Capture One Pro Style (.costyle XML) mapping all Capture One panels:
    White Balance, Exposure, HDR, Levels, Luma/RGB Curves, 3-Way Color Balance,
    Black & White 6-Channel Mixer, Clarity, Structure, Dehaze, Vignetting, Sharpening, NR, and Film Grain!
    """
    if src_rgb is not None and ref_rgb is not None and model is not None:
        g = _merge_c1_into_grade(_derive_parametric_grade(src_rgb, ref_rgb, model, params), c1_grade)
    elif c1_grade is not None:
        g = _neutral_base_grade(c1_grade)
    else:
        g = _neutral_base_grade(CaptureOneGrade())

    sh_h, sh_s, sh_l = g["wheels"]["shadow"]
    md_h, md_s, md_l = g["wheels"]["midtone"]
    hi_h, hi_s, hi_l = g["wheels"]["highlight"]
    bw_r, bw_y, bw_g, bw_c, bw_b, bw_m = g["bw_mix"]

    def _c1_curve(pairs: List[Tuple[float, float]]) -> str:
        return ";".join(f"{x:.4f},{y:.4f}" for x, y in pairs)

    entries = [
        ("WhiteBalanceTemperature", str(g["wb_kelvin"])),
        ("WhiteBalanceTint", f"{g['wb_tint']:.1f}"),
        ("Exposure", f"{g['exposure']:.2f}"),
        ("Contrast", str(int(np.clip(round(g["contrast"]), -50, 50)))),
        ("Brightness", str(int(np.clip(round(g["brightness"]), -50, 50)))),
        ("Saturation", str(int(np.clip(round(g["saturation"]), -100, 100)))),
        ("HighlightRecovery", str(max(0, -g["highlights"]))),
        ("ShadowRecovery", str(max(0, g["shadows"]))),
        ("WhiteRecovery", str(int(np.clip(g["whites"], -100, 100)))),
        ("BlackRecovery", str(int(np.clip(g["blacks"], -100, 100)))),
        ("ColorBalanceShadow", f"{sh_s:.1f};{sh_h:.1f};{sh_l:.1f}"),
        ("ColorBalanceMidtone", f"{md_s:.1f};{md_h:.1f};{md_l:.1f}"),
        ("ColorBalanceHighlight", f"{hi_s:.1f};{hi_h:.1f};{hi_l:.1f}"),
        ("LumaCurve", _c1_curve(g["curves"]["luma"])),
        ("RedCurve", _c1_curve(g["curves"]["red"])),
        ("GreenCurve", _c1_curve(g["curves"]["green"])),
        ("BlueCurve", _c1_curve(g["curves"]["blue"])),
        ("Clarity", str(g["clarity"])),
        ("Structure", str(g["structure"])),
        ("DehazeAmount", str(g["dehaze"])),
        ("Vignetting", str(g["vignetting"])),
        ("SharpeningAmount", str(g["sharp_amount"])),
        ("SharpeningRadius", f"{g['sharp_radius']:.1f}"),
        ("NoiseReductionLuminance", str(g["nr_luminance"])),
        ("NoiseReductionColor", str(g["nr_color"])),
        ("FilmGrainType", g["grain_type"]),
        ("FilmGrainImpact", str(g["grain_impact"])),
        ("FilmGrainGranularity", str(g["grain_granularity"])),
        ("BlackAndWhiteEnable", "1" if g["bw_enabled"] else "0"),
        ("BlackAndWhiteRed", str(bw_r)),
        ("BlackAndWhiteYellow", str(bw_y)),
        ("BlackAndWhiteGreen", str(bw_g)),
        ("BlackAndWhiteCyan", str(bw_c)),
        ("BlackAndWhiteBlue", str(bw_b)),
        ("BlackAndWhiteMagenta", str(bw_m)),
    ]

    sl = ET.Element("SL", Engine="1300")
    for k, v in entries:
        ET.SubElement(sl, "E", K=k, V=v)

    ET.indent(sl, space="  ")
    out_costyle_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(sl).write(str(out_costyle_path), encoding="utf-8", xml_declaration=True)
    return out_costyle_path


# ==================== 3. ADOBE PHOTOSHOP (.JSX AUTO-APPLY 3D LUT LAYER) ====================

def export_photoshop_jsx(
    cube_lut_path: Path,
    out_jsx_path: Path,
    layer_name: str = "v-Lap V1.1 Fake Mau",
    opacity_pct: float = 100.0,
) -> Path:
    """
    Generate an Adobe Photoshop ExtendScript (.jsx) that adds a non-destructive
    Color Lookup Adjustment Layer loaded with our exact .cube 3D LUT on the active Photoshop document!
    """
    escaped_lut = str(cube_lut_path.resolve()).replace("\\", "\\\\")
    op = int(max(1, min(100, round(opacity_pct))))
    jsx = f'''// Auto-generated Adobe Photoshop Color Lookup 3D LUT Script by v-Lap V1.1
// Run in Photoshop: File -> Scripts -> Browse...
(function() {{
    if (!app.documents.length) {{
        alert("v-Lap V1.1: Hay mo mot buc anh trong Adobe Photoshop truoc khi chay script.");
        return;
    }}
    var lutPath = new File("{escaped_lut}");
    if (!lutPath.exists) {{
        alert("Khong tim thay file 3D LUT: " + lutPath.fsName);
        return;
    }}
    var idMk = charIDToTypeID("Mk  ");
    var desc1 = new ActionDescriptor();
    var ref1 = new ActionReference();
    ref1.putClass(stringIDToTypeID("adjustmentLayer"));
    desc1.putReference(charIDToTypeID("null"), ref1);
    var desc2 = new ActionDescriptor();
    var desc3 = new ActionDescriptor();
    desc3.putEnumerated(stringIDToTypeID("lookupType"), stringIDToTypeID("colorLookupType"), stringIDToTypeID("3DLUT"));
    desc3.putString(charIDToTypeID("Nm  "), lutPath.fsName);
    desc3.putPath(stringIDToTypeID("profile"), lutPath);
    desc2.putObject(charIDToTypeID("Type"), stringIDToTypeID("colorLookup"), desc3);
    desc1.putObject(charIDToTypeID("Usng"), stringIDToTypeID("adjustmentLayer"), desc2);
    executeAction(idMk, desc1, DialogModes.NO);

    var lyr = app.activeDocument.activeLayer;
    lyr.name = "{layer_name}";
    lyr.opacity = {op};
    alert("v-Lap V1.1: Da ap thanh cong lop mau 3D LUT len anh trong Photoshop!");
}})();
'''
    out_jsx_path.parent.mkdir(parents=True, exist_ok=True)
    out_jsx_path.write_text(jsx, encoding="utf-8")
    return out_jsx_path


# ==================== 4. DIRECT PHOTO EXPORT & 1-CLICK INSTALL TO PHOTO APPS ====================

def save_graded_photo(
    src_photo_path: Path,
    model: Optional[ColorMatchModel],
    params: ColorMatchParams,
    out_photo_path: Path,
    c1_grade: Optional[CaptureOneGrade] = None,
    custom_lut: Optional[LoadedCubeLUT] = None,
    custom_lut_strength: float = 1.0,
    rotation_deg: int = 0,
) -> Tuple[bool, str]:
    """Apply full-resolution Color Match + Personal .cube LUT + Capture One Grade to ANY photo (incl. Camera RAW & HEIC/AVIF)."""
    try:
        rgb_u8 = load_photo_rgb_u8(src_photo_path, max_dim=None, fast_raw_preview=False, rotation_deg=rotation_deg)
        if rgb_u8 is None:
            return False, f"Không thể giải mã ảnh nguồn: {src_photo_path.name}"
        p_photo = ColorMatchParams(
            algorithm=params.algorithm,
            strength=params.strength,
            luma_match=params.luma_match,
            color_match=params.color_match,
            skin_protect=params.skin_protect,
            auto_delog=False,
            exposure=params.exposure,
            contrast=params.contrast,
            saturation=params.saturation,
            warmth=params.warmth,
        )
        if model is not None:
            graded = model.transform_u8(
                rgb_u8,
                params=p_photo,
                c1_grade=c1_grade,
                custom_lut=custom_lut,
                custom_lut_strength=custom_lut_strength,
            )
        else:
            work_f = rgb_u8.astype(np.float32) / 255.0
            if custom_lut is not None and custom_lut_strength > 1e-3:
                work_f = apply_loaded_lut_float(work_f, custom_lut, strength=custom_lut_strength)
            if c1_grade is not None:
                work_f = apply_capture_one_full_image_float(work_f, c1_grade)
            graded = np.clip(np.round(work_f * 255.0), 0, 255).astype(np.uint8)
        out_photo_path.parent.mkdir(parents=True, exist_ok=True)
        out_im = Image.fromarray(graded)
        ext = out_photo_path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            out_im.save(out_photo_path, format="JPEG", quality=96, subsampling=0)
        elif ext == ".png":
            out_im.save(out_photo_path, format="PNG")
        elif ext in (".tif", ".tiff"):
            out_im.save(out_photo_path, format="TIFF")
        else:
            out_im.save(out_photo_path)
        return True, f"Đã xuất ảnh áp màu full độ phân giải: {out_photo_path.name}"
    except Exception as exc:
        return False, str(exc)


def install_presets_to_photo_apps(
    xmp_path: Optional[Path] = None,
    costyle_path: Optional[Path] = None,
    cube_path: Optional[Path] = None,
) -> List[str]:
    """1-Click install generated presets/LUTs directly into Lightroom/ACR, Capture One, and Photoshop."""
    installed: List[str] = []
    apps = detect_installed_photo_apps()

    # 1. Adobe Lightroom Classic / Lightroom CC / Camera Raw (.xmp)
    if xmp_path and xmp_path.exists() and apps.lightroom_acr_settings_dir:
        try:
            dst_dir = apps.lightroom_acr_settings_dir / "v-Lap"
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / xmp_path.name
            shutil.copy2(str(xmp_path), str(dst))
            installed.append(f"Lightroom / Camera Raw (.xmp): {dst}")
        except Exception:
            pass

    # 2. Capture One Pro (.costyle)
    if costyle_path and costyle_path.exists() and apps.capture_one_styles_dir:
        try:
            dst_dir = apps.capture_one_styles_dir / "v-Lap"
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / costyle_path.name
            shutil.copy2(str(costyle_path), str(dst))
            installed.append(f"Capture One Pro (.costyle): {dst}")
        except Exception:
            pass

    # 3. Adobe Photoshop (3D LUT .cube)
    if cube_path and cube_path.exists():
        appdata_adobe = Path(os.environ.get("APPDATA", "")) / "Adobe"
        ps_user_dirs = list(appdata_adobe.glob("Adobe Photoshop*")) if appdata_adobe.exists() else []
        for ps_user in ps_user_dirs:
            try:
                tdir = ps_user / "Presets" / "3DLUTs"
                tdir.mkdir(parents=True, exist_ok=True)
                dst = tdir / cube_path.name
                shutil.copy2(str(cube_path), str(dst))
                installed.append(f"Photoshop 3DLUTs ({ps_user.name}): {dst}")
            except Exception:
                pass
        for ps_dir in apps.photoshop_dirs[:1]:
            pf_lut = ps_dir / "Presets" / "3DLUTs"
            if pf_lut.exists():
                try:
                    dst = pf_lut / cube_path.name
                    shutil.copy2(str(cube_path), str(dst))
                    installed.append(f"Photoshop System 3DLUTs: {dst}")
                except Exception:
                    pass

    return installed
