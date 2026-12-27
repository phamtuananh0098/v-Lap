"""Personal Color Preset & LUT Collection Manager for v-Lap V1.1.

Supports organizing personal presets into custom folders (`~/.vlap/preset_library/<Folder>/...`)
and natively loading + applying:
- `.cube` (Iridas 3D LUTs & 1D LUTs) — fast vectorized NumPy trilinear interpolation (<15ms!)
- `.3dl` (Autodesk / DaVinci 3D LUTs)
- `.xmp` (Adobe Lightroom Classic / CC / Camera Raw Develop Presets -> full CaptureOneGrade!)
- `.costyle` (Capture One Pro Styles -> full CaptureOneGrade!)
- `.json` (v-Lap custom film recipes -> full CaptureOneGrade!)
"""

from __future__ import annotations

import json
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.capture_one_grade import BASIC_COLOR_BANDS, CaptureOneGrade
from core.paths import get_app_data_dir

SUPPORTED_PRESET_EXTS = {".cube", ".3dl", ".xmp", ".costyle", ".json"}
LUT_EXTS = {".cube", ".3dl"}

DEFAULT_FOLDERS = [
    "LUTs_3D (.cube)",
    "Lightroom_Presets (.xmp)",
    "CaptureOne_Styles (.costyle)",
    "Cong_Thuc_Ca_Nhan",
]


@dataclass
class PresetEntry:
    name: str
    folder: str
    kind: str            # "builtin" | "cube" | "3dl" | "xmp" | "costyle" | "json"
    file_path: Optional[Path] = None

    @property
    def badge(self) -> str:
        return {
            "builtin": "FILM",
            "cube": "CUBE",
            "3dl": "3DL",
            "xmp": "XMP",
            "costyle": "C1",
            "json": "VLAP",
        }.get(self.kind, self.kind.upper())


def get_preset_library_root(create: bool = True) -> Path:
    root = get_app_data_dir(create=create) / "preset_library"
    if create:
        root.mkdir(parents=True, exist_ok=True)
        for dname in DEFAULT_FOLDERS:
            (root / dname).mkdir(parents=True, exist_ok=True)
    return root


def _safe_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip(" .")
    return cleaned or "Custom"


def list_library_folders() -> List[str]:
    root = get_preset_library_root(create=True)
    folders = [p.name for p in sorted(root.iterdir(), key=lambda x: x.name.lower()) if p.is_dir()]
    return folders


def create_library_folder(folder_name: str) -> Path:
    root = get_preset_library_root(create=True)
    target = root / _safe_name(folder_name)
    target.mkdir(parents=True, exist_ok=True)
    return target


def delete_library_folder(folder_name: str) -> bool:
    root = get_preset_library_root(create=True)
    target = (root / folder_name).resolve()
    if target.parent != root.resolve() or not target.exists():
        return False
    shutil.rmtree(target, ignore_errors=True)
    return True


def delete_preset_file(entry: PresetEntry) -> bool:
    if entry.kind == "builtin" or not entry.file_path:
        return False
    root = get_preset_library_root(create=True).resolve()
    fp = entry.file_path.resolve()
    if root in fp.parents and fp.exists():
        fp.unlink(missing_ok=True)
        return True
    return False


def _auto_folder_for_ext(ext: str) -> str:
    e = ext.lower()
    if e in (".cube", ".3dl"):
        return "LUTs_3D (.cube)"
    if e == ".xmp":
        return "Lightroom_Presets (.xmp)"
    if e == ".costyle":
        return "CaptureOne_Styles (.costyle)"
    return "Cong_Thuc_Ca_Nhan"


def import_preset_files(
    file_paths: Sequence[Path],
    target_folder: Optional[str] = None,
) -> Tuple[int, List[str]]:
    """
    Copy personal .xmp / .cube / .3dl / .costyle / .json files into the preset library.
    If target_folder is None or empty, auto-categorizes each file by format!
    """
    root = get_preset_library_root(create=True)
    added = 0
    errors: List[str] = []
    for src in file_paths:
        p = Path(src)
        if not p.exists() or not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in SUPPORTED_PRESET_EXTS:
            errors.append(f"Bỏ qua định dạng chưa hỗ trợ: {p.name}")
            continue
        folder = _safe_name(target_folder) if (target_folder and target_folder.strip()) else _auto_folder_for_ext(ext)
        dest_dir = root / folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / p.name
        if dest.exists():
            idx = 1
            while dest.exists():
                dest = dest_dir / f"{p.stem}_{idx}{p.suffix}"
                idx += 1
        try:
            shutil.copy2(str(p), str(dest))
            added += 1
        except Exception as exc:
            errors.append(f"{p.name}: {exc}")
    return added, errors


def import_preset_directory(
    src_dir: Path,
    base_folder_name: Optional[str] = None,
) -> Tuple[int, List[str]]:
    """Import an entire folder (including subfolders) of .cube/.xmp/.costyle/.json into library folders."""
    root = get_preset_library_root(create=True)
    added = 0
    errors: List[str] = []
    base_prefix = _safe_name(base_folder_name or src_dir.name)

    for p in sorted(src_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_PRESET_EXTS:
            continue
        rel_parent = p.parent.relative_to(src_dir)
        if str(rel_parent) in (".", ""):
            folder_name = base_prefix
        else:
            # Flatten nested subfolder names cleanly (e.g., "MyLUTs - Sony")
            sub_clean = " - ".join(_safe_name(part) for part in rel_parent.parts)
            folder_name = f"{base_prefix} - {sub_clean}"
        dest_dir = root / folder_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / p.name
        try:
            shutil.copy2(str(p), str(dest))
            added += 1
        except Exception as exc:
            errors.append(f"{p.name}: {exc}")
    return added, errors


def save_grade_to_library_folder(grade: CaptureOneGrade, name: str, folder_name: str = "Cong_Thuc_Ca_Nhan") -> Path:
    root = get_preset_library_root(create=True)
    dest_dir = root / _safe_name(folder_name)
    dest_dir.mkdir(parents=True, exist_ok=True)
    g = CaptureOneGrade.from_dict(grade.to_dict())
    g.recipe_name = name.strip()
    out_path = dest_dir / f"{_safe_name(name)}.json"
    out_path.write_text(json.dumps(g.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def scan_user_library() -> Dict[str, List[PresetEntry]]:
    """Return {folder_name: [PresetEntry, ...]} for all user-organized folders in ~/.vlap/preset_library/."""
    root = get_preset_library_root(create=True)
    out: Dict[str, List[PresetEntry]] = {}
    for sub in sorted(root.iterdir(), key=lambda x: x.name.lower()):
        if not sub.is_dir():
            continue
        entries: List[PresetEntry] = []
        for f in sorted(sub.iterdir(), key=lambda x: x.name.lower()):
            if not f.is_file():
                continue
            ext = f.suffix.lower()
            if ext in SUPPORTED_PRESET_EXTS:
                entries.append(
                    PresetEntry(
                        name=f.stem,
                        folder=sub.name,
                        kind=ext.lstrip("."),
                        file_path=f,
                    )
                )
        out[sub.name] = entries
    return out


# ==================== FAST VECTORIZED 3D/1D .CUBE & .3DL LUT ENGINE ====================

@dataclass
class LoadedCubeLUT:
    title: str
    path: Path
    size: int
    is_3d: bool
    table: np.ndarray          # (size, size, size, 3) indexed [b, g, r, rgb] for 3D, or (size, 3) for 1D
    domain_min: np.ndarray
    domain_max: np.ndarray


def load_lut_file(lut_path: Path) -> LoadedCubeLUT:
    """Parse Iridas .cube (3D or 1D) or .3dl LUT file into a fast NumPy tensor."""
    ext = lut_path.suffix.lower()
    if ext == ".3dl":
        return _load_3dl_file(lut_path)
    return _load_cube_file(lut_path)


def _load_cube_file(cube_path: Path) -> LoadedCubeLUT:
    title = cube_path.stem
    size_3d = 0
    size_1d = 0
    dom_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    dom_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    triplets: List[Tuple[float, float, float]] = []

    text = cube_path.read_text(encoding="utf-8", errors="ignore")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("TITLE"):
            m = re.search(r'"([^"]+)"', line)
            title = m.group(1) if m else line.split(None, 1)[-1].strip()
            continue
        if upper.startswith("LUT_3D_SIZE"):
            size_3d = int(line.split()[1])
            continue
        if upper.startswith("LUT_1D_SIZE"):
            size_1d = int(line.split()[1])
            continue
        if upper.startswith("DOMAIN_MIN"):
            parts = line.split()[1:4]
            if len(parts) == 3:
                dom_min = np.array([float(x) for x in parts], dtype=np.float32)
            continue
        if upper.startswith("DOMAIN_MAX"):
            parts = line.split()[1:4]
            if len(parts) == 3:
                dom_max = np.array([float(x) for x in parts], dtype=np.float32)
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                triplets.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                continue

    arr = np.array(triplets, dtype=np.float32)
    if size_3d > 0 and len(arr) >= size_3d ** 3:
        # Standard Iridas .cube order: Red varies fastest, Green middle, Blue slowest -> shape (B, G, R, 3)
        table = arr[: size_3d ** 3].reshape((size_3d, size_3d, size_3d, 3))
        return LoadedCubeLUT(title=title, path=cube_path, size=size_3d, is_3d=True, table=table, domain_min=dom_min, domain_max=dom_max)

    if size_1d > 0 and len(arr) >= size_1d:
        table = arr[:size_1d]
        return LoadedCubeLUT(title=title, path=cube_path, size=size_1d, is_3d=False, table=table, domain_min=dom_min, domain_max=dom_max)

    # Infer cubic size if header omitted
    cube_n = int(round(len(arr) ** (1.0 / 3.0)))
    if cube_n >= 2 and cube_n ** 3 == len(arr):
        table = arr.reshape((cube_n, cube_n, cube_n, 3))
        return LoadedCubeLUT(title=title, path=cube_path, size=cube_n, is_3d=True, table=table, domain_min=dom_min, domain_max=dom_max)

    raise ValueError(f"File .cube không hợp lệ hoặc bị hỏng: {cube_path.name} ({len(arr)} entries)")


def _load_3dl_file(path: Path) -> LoadedCubeLUT:
    triplets: List[Tuple[float, float, float]] = []
    max_val = 4095.0
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.lower().startswith("mesh"):
            continue
        parts = line.split()
        if len(parts) == 3:
            try:
                v = (float(parts[0]), float(parts[1]), float(parts[2]))
                triplets.append(v)
            except ValueError:
                continue
    arr = np.array(triplets, dtype=np.float32)
    if arr.size == 0:
        raise ValueError(f"File .3dl trống: {path.name}")
    peak = float(np.max(arr))
    if peak <= 1.05:
        max_val = 1.0
    elif peak <= 1024.0:
        max_val = 1023.0
    elif peak <= 4096.0:
        max_val = 4095.0
    else:
        max_val = 65535.0
    arr = np.clip(arr / max_val, 0.0, 1.0)
    n = int(round(len(arr) ** (1.0 / 3.0)))
    if n < 2 or n ** 3 != len(arr):
        raise ValueError(f"Không xác định được kích thước 3D của .3dl: {path.name}")
    # .3dl order: Blue varies fastest, Red slowest -> transpose (R, G, B, 3) to (B, G, R, 3)
    table = arr.reshape((n, n, n, 3)).transpose((2, 1, 0, 3)).copy()
    return LoadedCubeLUT(
        title=path.stem,
        path=path,
        size=n,
        is_3d=True,
        table=table,
        domain_min=np.zeros(3, dtype=np.float32),
        domain_max=np.ones(3, dtype=np.float32),
    )


def apply_loaded_lut_float(rgb_f: np.ndarray, lut: LoadedCubeLUT, strength: float = 1.0) -> np.ndarray:
    """Apply a loaded 3D or 1D LUT to float32 [0..1] RGB array of ANY shape (..., 3) via trilinear interpolation."""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return rgb_f

    orig_shape = rgb_f.shape
    pts = np.clip(rgb_f.reshape(-1, 3).astype(np.float32), 0.0, 1.0)
    span = np.maximum(lut.domain_max - lut.domain_min, 1e-5)
    norm = np.clip((pts - lut.domain_min) / span, 0.0, 1.0)

    if not lut.is_3d:
        n = lut.size
        idx_f = norm * (n - 1)
        out = np.empty_like(pts)
        grid_x = np.arange(n, dtype=np.float32)
        for ch in range(3):
            out[:, ch] = np.interp(idx_f[:, ch], grid_x, lut.table[:, ch])
    else:
        n = lut.size
        # Coordinates scaled to [0 .. n-1]
        rf = norm[:, 0] * (n - 1)
        gf = norm[:, 1] * (n - 1)
        bf = norm[:, 2] * (n - 1)

        r0 = np.floor(rf).astype(np.int32)
        g0 = np.floor(gf).astype(np.int32)
        b0 = np.floor(bf).astype(np.int32)
        r1 = np.minimum(r0 + 1, n - 1)
        g1 = np.minimum(g0 + 1, n - 1)
        b1 = np.minimum(b0 + 1, n - 1)

        dr = (rf - r0)[:, None]
        dg = (gf - g0)[:, None]
        db = (bf - b0)[:, None]

        t = lut.table  # shape (B, G, R, 3)
        c000 = t[b0, g0, r0]
        c001 = t[b0, g0, r1]
        c010 = t[b0, g1, r0]
        c011 = t[b0, g1, r1]
        c100 = t[b1, g0, r0]
        c101 = t[b1, g0, r1]
        c110 = t[b1, g1, r0]
        c111 = t[b1, g1, r1]

        c00 = c000 * (1.0 - dr) + c001 * dr
        c01 = c010 * (1.0 - dr) + c011 * dr
        c10 = c100 * (1.0 - dr) + c101 * dr
        c11 = c110 * (1.0 - dr) + c111 * dr

        c0 = c00 * (1.0 - dg) + c01 * dg
        c1 = c10 * (1.0 - dg) + c11 * dg
        out = c0 * (1.0 - db) + c1 * db

    blended = pts * (1.0 - s) + np.clip(out, 0.0, 1.0) * s
    return np.clip(blended, 0.0, 1.0).reshape(orig_shape).astype(np.float32)


# ==================== PARSE PERSONAL .XMP (LIGHTROOM) & .COSTYLE (CAPTURE ONE) ====================

def parse_lightroom_xmp_to_grade(xmp_path: Path) -> CaptureOneGrade:
    """Import a personal Adobe Lightroom / Camera Raw (.xmp) preset into v-Lap's full CaptureOneGrade."""
    g = CaptureOneGrade(recipe_name=xmp_path.stem)
    tree = ET.parse(xmp_path)
    root = tree.getroot()

    # Collect all crs:* attributes across Description nodes
    attrs: Dict[str, str] = {}
    for elem in root.iter():
        for k, v in elem.attrib.items():
            short_k = k.split("}")[-1]
            attrs[short_k] = v

    def _f(key: str, default: float = 0.0) -> float:
        try:
            return float(attrs[key]) if key in attrs else default
        except Exception:
            return default

    # White Balance (absolute Temperature or relative IncrementalTemperature)
    if "Temperature" in attrs:
        g.wb_kelvin = int(np.clip(round(_f("Temperature", 5500)), 2000, 12000))
    elif "IncrementalTemperature" in attrs:
        g.wb_kelvin = int(np.clip(round(5500 + _f("IncrementalTemperature", 0) * 60.0), 2000, 12000))
    if "Tint" in attrs:
        g.wb_tint = float(np.clip(_f("Tint", 0.0), -50.0, 50.0))
    elif "IncrementalTint" in attrs:
        g.wb_tint = float(np.clip(_f("IncrementalTint", 0.0), -50.0, 50.0))

    g.exposure = float(np.clip(_f("Exposure2012", 0.0), -4.0, 4.0))
    g.contrast = float(np.clip(_f("Contrast2012", 0.0) * 0.6, -50.0, 50.0))
    g.saturation = float(np.clip(_f("Saturation", 0.0) + _f("Vibrance", 0.0) * 0.4, -100.0, 100.0))
    g.hdr_highlight = float(np.clip(_f("Highlights2012", 0.0), -100.0, 100.0))
    g.hdr_shadow = float(np.clip(_f("Shadows2012", 0.0), -100.0, 100.0))
    g.hdr_white = float(np.clip(_f("Whites2012", 0.0), -100.0, 100.0))
    g.hdr_black = float(np.clip(_f("Blacks2012", 0.0), -100.0, 100.0))

    g.clarity = float(np.clip(_f("Clarity2012", 0.0), -100.0, 100.0))
    g.structure = float(np.clip(_f("Texture", 0.0), -100.0, 100.0))
    g.dehaze = float(np.clip(_f("Dehaze", 0.0), -100.0, 100.0))
    g.vignetting = float(np.clip(_f("PostCropVignetteAmount", 0.0), -100.0, 100.0))

    g.sharp_amount = float(np.clip(_f("Sharpness", 0.0), 0.0, 200.0))
    g.sharp_radius = float(np.clip(_f("SharpenRadius", 0.8), 0.4, 3.0))
    g.nr_luminance = float(np.clip(_f("LuminanceSmoothing", 0.0), 0.0, 100.0))
    g.nr_color = float(np.clip(_f("ColorNoiseReduction", 0.0), 0.0, 100.0))
    g.grain_impact = float(np.clip(_f("GrainAmount", 0.0), 0.0, 100.0))
    g.grain_granularity = float(np.clip(_f("GrainSize", 35.0), 0.0, 100.0))

    # 3-Way Color Grading Wheels (Lightroom Classic 10+ / ACR 13+)
    g.cb_shadow_hue = _f("ColorGradeShadowHue", _f("SplitToningShadowHue", 0.0))
    g.cb_shadow_sat = _f("ColorGradeShadowSat", _f("SplitToningShadowSaturation", 0.0))
    g.cb_shadow_lum = float(np.clip(_f("ColorGradeShadowLum", 0.0), -50.0, 50.0))
    g.cb_mid_hue = _f("ColorGradeMidtoneHue", 0.0)
    g.cb_mid_sat = _f("ColorGradeMidtoneSat", 0.0)
    g.cb_mid_lum = float(np.clip(_f("ColorGradeMidtoneLum", 0.0), -50.0, 50.0))
    g.cb_high_hue = _f("ColorGradeHighlightHue", _f("SplitToningHighlightHue", 0.0))
    g.cb_high_sat = _f("ColorGradeHighlightSat", _f("SplitToningHighlightSaturation", 0.0))
    g.cb_high_lum = float(np.clip(_f("ColorGradeHighlightLum", 0.0), -50.0, 50.0))

    # Black & White + GrayMixer
    g.bw_enabled = attrs.get("ConvertToGrayscale", "").lower() == "true"
    g.bw_red = _f("GrayMixerRed", 0.0)
    g.bw_yellow = _f("GrayMixerYellow", 0.0)
    g.bw_green = _f("GrayMixerGreen", 0.0)
    g.bw_cyan = _f("GrayMixerAqua", 0.0)
    g.bw_blue = _f("GrayMixerBlue", 0.0)
    g.bw_magenta = _f("GrayMixerMagenta", 0.0)

    # 8-Band HSL (Lightroom Aqua -> Capture One Cyan)
    for band, _, _, _ in BASIC_COLOR_BANDS:
        lr_band = "Aqua" if band == "Cyan" else band
        h_v = float(np.clip(_f(f"HueAdjustment{lr_band}", 0.0) * 0.45, -30.0, 30.0))
        s_v = float(np.clip(_f(f"SaturationAdjustment{lr_band}", 0.0), -100.0, 100.0))
        l_v = float(np.clip(_f(f"LuminanceAdjustment{lr_band}", 0.0), -100.0, 100.0))
        g.color_editor_basic[band] = [h_v, s_v, l_v]

    # Point Tone Curves (ToneCurvePV2012, Red, Green, Blue)
    curve_tags = {
        "ToneCurvePV2012": "RGB",
        "ToneCurvePV2012Red": "Red",
        "ToneCurvePV2012Green": "Green",
        "ToneCurvePV2012Blue": "Blue",
    }
    for elem in root.iter():
        short_tag = elem.tag.split("}")[-1]
        if short_tag in curve_tags:
            pts: List[List[float]] = []
            for li in elem.iter():
                if li.tag.split("}")[-1] == "li" and li.text and "," in li.text:
                    try:
                        xs, ys = li.text.split(",", 1)
                        pts.append([round(float(xs.strip()) / 255.0, 4), round(float(ys.strip()) / 255.0, 4)])
                    except Exception:
                        pass
            if len(pts) >= 2:
                g.curves[curve_tags[short_tag]] = sorted(pts, key=lambda p: p[0])

    return g


def parse_capture_one_style_to_grade(costyle_path: Path) -> CaptureOneGrade:
    """Import a personal Capture One Pro (.costyle) style XML into v-Lap's CaptureOneGrade."""
    g = CaptureOneGrade(recipe_name=costyle_path.stem)
    tree = ET.parse(costyle_path)
    root = tree.getroot()
    kv: Dict[str, str] = {}
    for el in root.iter():
        if el.tag.upper() == "E" and "K" in el.attrib and "V" in el.attrib:
            kv[el.attrib["K"]] = el.attrib["V"]

    def _f(k: str, d: float = 0.0) -> float:
        try:
            return float(kv[k]) if k in kv else d
        except Exception:
            return d

    g.wb_kelvin = int(np.clip(round(_f("WhiteBalanceTemperature", 5500)), 2000, 12000))
    g.wb_tint = float(np.clip(_f("WhiteBalanceTint", 0.0), -50.0, 50.0))
    g.exposure = float(np.clip(_f("Exposure", 0.0), -4.0, 4.0))
    g.contrast = float(np.clip(_f("Contrast", 0.0), -50.0, 50.0))
    g.brightness = float(np.clip(_f("Brightness", 0.0), -50.0, 50.0))
    g.saturation = float(np.clip(_f("Saturation", 0.0), -100.0, 100.0))

    if "HighlightRecovery" in kv:
        g.hdr_highlight = -abs(_f("HighlightRecovery", 0.0))
    if "ShadowRecovery" in kv:
        g.hdr_shadow = _f("ShadowRecovery", 0.0)
    g.hdr_white = _f("WhiteRecovery", 0.0)
    g.hdr_black = _f("BlackRecovery", 0.0)

    def _parse_cb(val: str) -> Tuple[float, float, float]:
        parts = [p.strip() for p in val.split(";")]
        if len(parts) >= 3:
            try:
                return float(parts[1]), float(parts[0]), float(parts[2])  # hue, sat, lum
            except Exception:
                pass
        return 0.0, 0.0, 0.0

    if "ColorBalanceShadow" in kv:
        g.cb_shadow_hue, g.cb_shadow_sat, g.cb_shadow_lum = _parse_cb(kv["ColorBalanceShadow"])
    if "ColorBalanceMidtone" in kv:
        g.cb_mid_hue, g.cb_mid_sat, g.cb_mid_lum = _parse_cb(kv["ColorBalanceMidtone"])
    if "ColorBalanceHighlight" in kv:
        g.cb_high_hue, g.cb_high_sat, g.cb_high_lum = _parse_cb(kv["ColorBalanceHighlight"])

    def _parse_c1_curve(val: str) -> Optional[List[List[float]]]:
        pts: List[List[float]] = []
        for tok in val.split(";"):
            if "," in tok:
                try:
                    x, y = tok.split(",", 1)
                    pts.append([round(float(x), 4), round(float(y), 4)])
                except Exception:
                    pass
        return sorted(pts, key=lambda p: p[0]) if len(pts) >= 2 else None

    for k_c1, ch in (("LumaCurve", "Luma"), ("RGBCurve", "RGB"), ("RedCurve", "Red"), ("GreenCurve", "Green"), ("BlueCurve", "Blue")):
        if k_c1 in kv:
            pts = _parse_c1_curve(kv[k_c1])
            if pts:
                g.curves[ch] = pts

    g.clarity = _f("Clarity", 0.0)
    g.structure = _f("Structure", 0.0)
    g.dehaze = _f("DehazeAmount", 0.0)
    g.vignetting = _f("Vignetting", 0.0)
    g.sharp_amount = _f("SharpeningAmount", 0.0)
    g.sharp_radius = _f("SharpeningRadius", 0.8)
    g.nr_luminance = _f("NoiseReductionLuminance", 0.0)
    g.nr_color = _f("NoiseReductionColor", 0.0)
    if "FilmGrainType" in kv:
        g.grain_type = kv["FilmGrainType"]
    g.grain_impact = _f("FilmGrainImpact", 0.0)
    g.grain_granularity = _f("FilmGrainGranularity", 35.0)
    g.bw_enabled = kv.get("BlackAndWhiteEnable", "0") in ("1", "true", "True")
    g.bw_red = _f("BlackAndWhiteRed", 0.0)
    g.bw_yellow = _f("BlackAndWhiteYellow", 0.0)
    g.bw_green = _f("BlackAndWhiteGreen", 0.0)
    g.bw_cyan = _f("BlackAndWhiteCyan", 0.0)
    g.bw_blue = _f("BlackAndWhiteBlue", 0.0)
    g.bw_magenta = _f("BlackAndWhiteMagenta", 0.0)
    return g


def load_grade_from_entry(entry: PresetEntry) -> Optional[CaptureOneGrade]:
    """Load CaptureOneGrade from a .xmp, .costyle, or .json entry."""
    if not entry.file_path or not entry.file_path.exists():
        return None
    if entry.kind == "xmp":
        return parse_lightroom_xmp_to_grade(entry.file_path)
    if entry.kind == "costyle":
        return parse_capture_one_style_to_grade(entry.file_path)
    if entry.kind == "json":
        return CaptureOneGrade.from_dict(json.loads(entry.file_path.read_text(encoding="utf-8")))
    return None
