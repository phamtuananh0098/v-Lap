"""Universal Camera Color Profile Detector (S-Log, C-Log, D-Log, V-Log, N-Log, F-Log, Apple Log,
ARRI LogC, REDLog3G10, BMD Film, GP-Log, I-Log, L-Log, HLG, PQ/HDR10, Rec.709, Rec.2020, Flat/Cine).

Detection layers (highest to lowest priority):
1. Cinema RAW container extensions (.braw, .r3d, .crm, .nev, .ari)
2. Camera sidecar XML metadata (Sony NonRealTimeMeta *M01.XML, Panasonic P2, etc.)
3. Embedded MP4/MOV/MXF FFprobe format/stream tags + fast header/footer atom scan (XMP, QuickTime, udta, meta)
4. Standard CICP/ITU color transfer & primaries tags (arib-std-b67 -> HLG, smpte2084 -> PQ/HDR10, bt709 -> Rec.709)
5. Optional visual histogram/saturation heuristic when metadata is missing or stripped
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.models import CameraProfileInfo, ProfileFamily


# Pattern rules matched against combined lowercase metadata text (FFprobe tags + sidecar XML + MP4/MOV atoms)
# Ordered from most specific to most general.
_PROFILE_RULES: List[Tuple[str, str, ProfileFamily, str]] = [
    # --- SONY ---
    (r"s[\-\s_]?log3[\.\s_\-]?cine|sgamut3[\.\s_\-]?cine|s[\-\s_]?gamut3[\.\s_\-]?cine", "S-Log3 (S-Gamut3.Cine)", ProfileFamily.LOG, "Sony"),
    (r"s[\-\s_]?log3|slog3", "S-Log3", ProfileFamily.LOG, "Sony"),
    (r"s[\-\s_]?log2|slog2", "S-Log2", ProfileFamily.LOG, "Sony"),
    (r"s[\-\s_]?cinetone|scinetone", "S-Cinetone", ProfileFamily.FLAT_CINE, "Sony"),
    (r"sony[^\n]{0,40}hlg3|capturegammaequation[^\n]{0,30}hlg3", "Sony HLG3", ProfileFamily.HLG, "Sony"),
    (r"sony[^\n]{0,40}hlg2|capturegammaequation[^\n]{0,30}hlg2", "Sony HLG2", ProfileFamily.HLG, "Sony"),
    (r"sony[^\n]{0,40}hlg1|capturegammaequation[^\n]{0,30}hlg1", "Sony HLG1", ProfileFamily.HLG, "Sony"),
    (r"capturegammaequation[^\n]{0,30}cine[1-4]|sony[^\n]{0,30}cine[1-4]", "Sony Cine", ProfileFamily.FLAT_CINE, "Sony"),
    # --- CANON ---
    (r"canon[\-\s_]?log[\-\s_]?3|c[\-\s_]?log[\-\s_]?3|clog3", "C-Log3", ProfileFamily.LOG, "Canon"),
    (r"canon[\-\s_]?log[\-\s_]?2|c[\-\s_]?log[\-\s_]?2|clog2", "C-Log2", ProfileFamily.LOG, "Canon"),
    (r"canon[\-\s_]?log(?![\-\s_]?[23])|c[\-\s_]?log(?![\-\s_]?[23])|clog(?![23])", "C-Log", ProfileFamily.LOG, "Canon"),
    (r"canon[^\n]{0,40}cinema\s*raw\s*light", "Canon RAW Light", ProfileFamily.RAW, "Canon"),
    # --- DJI ---
    (r"d[\-\s_]?log[\-\s_]?m\b|dlog[\-\s_]?m\b", "D-Log M", ProfileFamily.LOG, "DJI"),
    (r"d[\-\s_]?log\b|dlog\b", "D-Log", ProfileFamily.LOG, "DJI"),
    (r"d[\-\s_]?cinelike|dcinelike", "D-Cinelike", ProfileFamily.FLAT_CINE, "DJI"),
    # --- PANASONIC / LUMIX ---
    (r"v[\-\s_]?log[\-\s_]?l\b|vlog[\-\s_]?l\b", "V-Log L", ProfileFamily.LOG, "Panasonic"),
    (r"v[\-\s_]?log\b|vlog\b", "V-Log", ProfileFamily.LOG, "Panasonic"),
    (r"cinelike[\-\s_]?d2?|cine[\-\s_]?d\b", "Cinelike D", ProfileFamily.FLAT_CINE, "Panasonic"),
    (r"cinelike[\-\s_]?v2?|cine[\-\s_]?v\b", "Cinelike V", ProfileFamily.FLAT_CINE, "Panasonic"),
    # --- NIKON ---
    (r"n[\-\s_]?log\b|nlog\b|nklg", "N-Log", ProfileFamily.LOG, "Nikon"),
    (r"n[\-\s_]?raw\b", "Nikon N-RAW", ProfileFamily.RAW, "Nikon"),
    # --- FUJIFILM ---
    (r"f[\-\s_]?log2[\-\s_]?c\b|flog2c\b", "F-Log2 C", ProfileFamily.LOG, "Fujifilm"),
    (r"f[\-\s_]?log2\b|flog2\b", "F-Log2", ProfileFamily.LOG, "Fujifilm"),
    (r"f[\-\s_]?log\b|flog\b", "F-Log", ProfileFamily.LOG, "Fujifilm"),
    (r"eterna\s*bleach|fujifilm[^\n]{0,40}eterna", "Fujifilm Eterna", ProfileFamily.FLAT_CINE, "Fujifilm"),
    # --- APPLE ---
    (r"apple[\-\s_]?log|com\.apple\.proapps\.image\.log|aplg", "Apple Log", ProfileFamily.LOG, "Apple"),
    # --- ARRI ---
    (r"logc4|arri[\-\s_]?logc4|awg4", "ARRI LogC4", ProfileFamily.LOG, "ARRI"),
    (r"logc3|arri[\-\s_]?logc|awg3", "ARRI LogC3", ProfileFamily.LOG, "ARRI"),
    # --- RED ---
    (r"redlog3g10|log3g10|redwidegamutrgb|ipp2", "REDLog3G10", ProfileFamily.LOG, "RED"),
    (r"redgamma[1-4]", "REDGamma", ProfileFamily.FLAT_CINE, "RED"),
    # --- BLACKMAGIC ---
    (r"blackmagic[^\n]{0,40}gen\s*5|bmd[\-\s_]?film[\-\s_]?gen5", "BMD Film Gen5", ProfileFamily.LOG, "Blackmagic"),
    (r"blackmagic[^\n]{0,40}film|bmd[\-\s_]?film", "BMD Film", ProfileFamily.LOG, "Blackmagic"),
    # --- GOPRO / INSTA360 / LEICA / OM / Z CAM ---
    (r"gp[\-\s_]?log|gplog", "GP-Log", ProfileFamily.LOG, "GoPro"),
    (r"protune[^\n]{0,30}flat|gopro[^\n]{0,30}flat", "Protune Flat", ProfileFamily.FLAT_CINE, "GoPro"),
    (r"i[\-\s_]?log\b|ilog\b|insta360[^\n]{0,30}log", "I-Log", ProfileFamily.LOG, "Insta360"),
    (r"l[\-\s_]?log\b|leica[^\n]{0,30}log", "L-Log", ProfileFamily.LOG, "Leica"),
    (r"om[\-\s_]?log400|om[\-\s_]?log", "OM-Log400", ProfileFamily.LOG, "OM System"),
    (r"z[\-\s_]?log2|zlog2", "Z-Log2", ProfileFamily.LOG, "Z CAM"),
]

_CAMERA_MAKES = [
    ("sony", "Sony"),
    ("canon", "Canon"),
    ("dji", "DJI"),
    ("panasonic", "Panasonic"),
    ("lumix", "Panasonic"),
    ("nikon", "Nikon"),
    ("fujifilm", "Fujifilm"),
    ("fuji", "Fujifilm"),
    ("apple", "Apple"),
    ("iphone", "Apple"),
    ("blackmagic", "Blackmagic"),
    ("arri", "ARRI"),
    ("red digital", "RED"),
    ("gopro", "GoPro"),
    ("insta360", "Insta360"),
    ("leica", "Leica"),
    ("sigma", "Sigma"),
    ("z cam", "Z CAM"),
    ("olympus", "OM System"),
    ("om digital", "OM System"),
]


def parse_pix_fmt(pix_fmt: str, bits_per_raw: Optional[str] = None) -> Tuple[int, str]:
    """Infer bit depth and chroma subsampling from FFprobe pix_fmt & bits_per_raw_sample."""
    pf = (pix_fmt or "").lower()
    bit_depth = 8
    if bits_per_raw and str(bits_per_raw).isdigit():
        bit_depth = int(bits_per_raw)
    elif "16" in pf:
        bit_depth = 16
    elif "12" in pf:
        bit_depth = 12
    elif "10" in pf or "p010" in pf:
        bit_depth = 10

    chroma = "4:2:0"
    if "444" in pf or "rgb" in pf or "gbr" in pf or "bgr" in pf:
        chroma = "4:4:4"
    elif "422" in pf or "yuyv" in pf or "uyvy" in pf:
        chroma = "4:2:2"
    elif "420" in pf or "nv12" in pf or "p010" in pf:
        chroma = "4:2:0"
    elif "411" in pf:
        chroma = "4:1:1"
    return bit_depth, chroma


def find_sony_sidecar_xml(video_path: Path) -> Optional[Path]:
    """Locate Sony NonRealTimeMeta sidecar XML (e.g., C0001M01.XML next to C0001.MP4)."""
    stem = video_path.stem
    parent = video_path.parent
    candidates = [
        parent / f"{stem}M01.XML",
        parent / f"{stem}M01.xml",
        parent / f"{stem}.XML",
        parent / f"{stem}.xml",
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def _parse_sidecar_xml(xml_path: Path) -> Dict[str, str]:
    """Extract camera make/model and gamma/primaries from Sony/Panasonic sidecar XML."""
    info: Dict[str, str] = {}
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        raw_parts: List[str] = []
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "Device":
                if elem.attrib.get("manufacturer"):
                    info["make"] = elem.attrib["manufacturer"]
                if elem.attrib.get("modelName"):
                    info["model"] = elem.attrib["modelName"]
            elif tag == "Item":
                name = elem.attrib.get("name", "")
                val = elem.attrib.get("value", "")
                if name and val:
                    info[name] = val
                    raw_parts.append(f"{name}={val}")
            elif tag in ("CaptureGammaEquation", "CaptureColorPrimaries", "ColorPrimaries", "TransferCharacteristics"):
                if elem.text:
                    info[tag] = elem.text.strip()
                    raw_parts.append(f"{tag}={elem.text.strip()}")
        info["_raw"] = " ; ".join(raw_parts)
    except Exception:
        pass
    return info


def _fast_scan_binary_atoms(video_path: Path) -> str:
    """Read only header (256 KB) and footer (512 KB) of MP4/MOV/MXF to extract ASCII metadata atoms."""
    try:
        size = video_path.stat().st_size
        chunks: List[bytes] = []
        with video_path.open("rb") as f:
            chunks.append(f.read(min(size, 262_144)))
            if size > 262_144:
                tail_len = min(size - 262_144, 524_288)
                f.seek(size - tail_len)
                chunks.append(f.read(tail_len))
        blob = b"\n".join(chunks)
        # Extract printable ASCII runs of length >= 4 that likely carry camera/profile metadata
        strings = re.findall(rb"[A-Za-z0-9_\-\.\s:/=]{5,120}", blob)
        keywords = (
            b"log", b"Log", b"LOG", b"cine", b"Cine", b"CINE", b"hlg", b"HLG",
            b"sony", b"Sony", b"SONY", b"canon", b"Canon", b"CANON",
            b"dji", b"DJI", b"panasonic", b"Panasonic", b"lumix", b"LUMIX",
            b"nikon", b"Nikon", b"fuji", b"Fuji", b"FUJI", b"apple", b"Apple",
            b"arri", b"ARRI", b"red", b"RED", b"blackmagic", b"Blackmagic",
            b"gopro", b"GoPro", b"GOPRO", b"insta360", b"Insta360", b"leica", b"Leica",
            b"gamut", b"Gamut", b"gamma", b"Gamma", b"protune", b"Protune", b"eterna", b"Eterna",
            b"rec709", b"709", b"2020", b"prores", b"ProRes", b"dolby", b"Dolby",
        )
        hits: List[str] = []
        for s in strings:
            if any(k in s for k in keywords):
                decoded = s.decode("ascii", errors="ignore").strip()
                if decoded and decoded not in hits:
                    hits.append(decoded)
                    if len(hits) >= 120:
                        break
        return " | ".join(hits)
    except Exception:
        return ""


def _flatten_ffprobe_tags(probe_data: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
    tags: Dict[str, str] = {}
    fmt = probe_data.get("format", {})
    for k, v in (fmt.get("tags") or {}).items():
        tags[f"format.{k}"] = str(v)
    for idx, st in enumerate(probe_data.get("streams") or []):
        for k, v in (st.get("tags") or {}).items():
            tags[f"stream{idx}.{k}"] = str(v)
        for sd in (st.get("side_data_list") or []):
            for k, v in sd.items():
                tags[f"sidedata.{k}"] = str(v)
    combined = " | ".join(f"{k}={v}" for k, v in tags.items())
    return combined, tags


def _extract_make_model(tags: Dict[str, str], sidecar: Dict[str, str], combined_lower: str) -> Tuple[str, str]:
    make = sidecar.get("make", "")
    model = sidecar.get("model", "")

    for k, v in tags.items():
        kl = k.lower()
        if not make and any(x in kl for x in ("make", "manufacturer", "vendor", "com.apple.quicktime.make")):
            make = v.strip()
        if not model and any(x in kl for x in ("model", "com.apple.quicktime.model", "camera_model", "encoder")):
            if "lavf" not in v.lower() and "ffmpeg" not in v.lower():
                model = v.strip()

    if not make:
        for pat, brand in _CAMERA_MAKES:
            if pat in combined_lower:
                make = brand
                break

    # Clean Sony / Canon / DJI / Apple common model signatures from combined text if still empty
    if not model:
        model_patterns = [
            r"\b(FX30|FX3|FX6|FX9|A7S\s*III|ILCE-7SM3|ILCE-7M4|ILCE-7RM5|ILCE-1|ZV-E1|ZV-E10|ILME-FX3|ILME-FX30)\b",
            r"\b(EOS\s*R5\s*C?|EOS\s*R6\s*Mark\s*II|EOS\s*R3|EOS\s*C70|EOS\s*C80|EOS\s*C400|XF605)\b",
            r"\b(DJI\s*Mavic\s*3(?:\s*Pro|\s*Cine)?|DJI\s*Air\s*3S?|DJI\s*Mini\s*[34]\s*Pro|Osmo\s*Pocket\s*3|Osmo\s*Action\s*[45]|Inspire\s*3|Ronin\s*4D)\b",
            r"\b(DC-S5M2X?|DC-GH[67]|DC-S1H|Lumix\s*S5IIX?|GH6|GH7)\b",
            r"\b(Nikon\s*Z[6789]\s*II?|Z8|Z9|ZR)\b",
            r"\b(X-H2S?|X-T5|GFX100\s*II)\b",
            r"\b(iPhone\s*1[34567]\s*Pro(?:\s*Max)?)\b",
            r"\b(HERO1[0123]\s*Black|BMPCC\s*[46]K|Pocket\s*Cinema\s*Camera|Pyxis\s*6K|URSA|ALEXA\s*(?:35|Mini\s*LF)|V-RAPTOR|KOMODO)\b",
        ]
        for mp in model_patterns:
            m = re.search(mp, combined_lower, flags=re.IGNORECASE)
            if m:
                model = m.group(1)
                break

    return make, model


def detect_camera_profile(
    video_path: Path,
    probe_data: Dict[str, Any],
    video_stream: Dict[str, Any],
) -> Tuple[CameraProfileInfo, Optional[Path]]:
    """Detect camera color profile from container, sidecar XML, FFprobe tags, and binary atoms."""
    pix_fmt = str(video_stream.get("pix_fmt") or "")
    bits_raw = video_stream.get("bits_per_raw_sample")
    bit_depth, chroma = parse_pix_fmt(pix_fmt, bits_raw)

    primaries = str(video_stream.get("color_primaries") or "").lower()
    transfer = str(video_stream.get("color_transfer") or "").lower()
    color_space = str(video_stream.get("color_space") or "").lower()

    sidecar_path = find_sony_sidecar_xml(video_path)
    sidecar_info = _parse_sidecar_xml(sidecar_path) if sidecar_path else {}

    tags_text, tags_dict = _flatten_ffprobe_tags(probe_data)
    atom_text = _fast_scan_binary_atoms(video_path)

    # Also check filename hints carefully (many editors/cameras embed e.g. _SLOG3, _DLOGM, _CLOG3, _HLG)
    combined_all = " | ".join(
        part for part in (sidecar_info.get("_raw", ""), tags_text, atom_text, video_path.name) if part
    )
    combined_lower = combined_all.lower()
    make, model = _extract_make_model(tags_dict, sidecar_info, combined_lower)

    info = CameraProfileInfo(
        camera_make=make,
        camera_model=model,
        color_primaries=primaries,
        color_transfer=transfer,
        color_space=color_space,
        pix_fmt=pix_fmt,
        bit_depth=bit_depth,
        chroma_subsampling=chroma,
    )

    # Layer 1: Cinema RAW extensions
    ext = video_path.suffix.lower()
    raw_ext_map = {
        ".braw": ("Blackmagic RAW", "Blackmagic"),
        ".r3d": ("RED RAW (REDLog3G10)", "RED"),
        ".crm": ("Canon Cinema RAW Light", "Canon"),
        ".nev": ("Nikon N-RAW", "Nikon"),
        ".ari": ("ARRIRAW (LogC)", "ARRI"),
    }
    if ext in raw_ext_map:
        pname, brand = raw_ext_map[ext]
        info.profile_name = pname
        info.profile_family = ProfileFamily.RAW
        info.camera_make = info.camera_make or brand
        info.bit_depth = max(info.bit_depth, 12)
        info.detection_method = "Cinema RAW Container"
        info.confidence = 0.99
        return info, sidecar_path

    # Layer 2 & 3: Explicit camera profile patterns from sidecar XML -> FFprobe tags -> binary atoms -> filename
    sources = [
        ("Sidecar XML", sidecar_info.get("_raw", ""), 0.99),
        ("FFprobe Metadata", tags_text, 0.96),
        ("MP4/MOV Atoms", atom_text, 0.90),
        ("Filename Tag", video_path.stem, 0.80),
    ]
    for method, text_blob, conf in sources:
        if not text_blob:
            continue
        low = text_blob.lower()
        for pattern, prof_name, fam, brand_hint in _PROFILE_RULES:
            if re.search(pattern, low, flags=re.IGNORECASE):
                info.profile_name = prof_name
                info.profile_family = fam
                if not info.camera_make and brand_hint:
                    info.camera_make = brand_hint
                info.detection_method = method
                info.confidence = conf
                info.raw_tags_hint = pattern
                return info, sidecar_path

    # Layer 4: Standard ITU / CICP color transfer & primaries (HLG, PQ/HDR10, Dolby Vision, Log100/316, Rec.709/2020)
    is_dolby_vision = "dovi" in combined_lower or "dolby vision" in combined_lower or "dvh" in str(video_stream.get("codec_tag_string", "")).lower()

    if transfer == "arib-std-b67" or "arib-std-b67" in tags_text.lower() or "arib_std_b67" in tags_text.lower():
        if is_dolby_vision:
            info.profile_name = "Dolby Vision HLG"
        elif "2020" in primaries or "2020" in color_space:
            info.profile_name = "HLG (Rec.2020)"
        else:
            info.profile_name = "HLG"
        info.profile_family = ProfileFamily.HLG
        info.detection_method = "Color Transfer (CICP/SEI)"
        info.confidence = 0.97
        return info, sidecar_path

    if transfer == "smpte2084" or "smpte2084" in tags_text.lower():
        info.profile_name = "Dolby Vision PQ" if is_dolby_vision else "PQ / HDR10 (Rec.2020)"
        info.profile_family = ProfileFamily.PQ_HDR
        info.detection_method = "Color Transfer (CICP/SEI)"
        info.confidence = 0.97
        return info, sidecar_path

    if transfer in ("log", "log100", "log316", "log_sqrt"):
        brand_log = {
            "Sony": "S-Log3",
            "Canon": "C-Log3",
            "DJI": "D-Log",
            "Panasonic": "V-Log",
            "Nikon": "N-Log",
            "Fujifilm": "F-Log2",
            "Apple": "Apple Log",
        }.get(info.camera_make, "Camera Log")
        info.profile_name = brand_log
        info.profile_family = ProfileFamily.LOG
        info.detection_method = "Color Transfer (Log)"
        info.confidence = 0.90
        return info, sidecar_path

    if "2020" in primaries or "2020" in color_space:
        info.profile_name = "Rec.2020 SDR"
        info.profile_family = ProfileFamily.REC2020_SDR
        info.detection_method = "Color Primaries (CICP)"
        info.confidence = 0.88
        return info, sidecar_path

    if transfer in ("bt709", "smpte170m", "bt470bg", "iec61966-2-1") or primaries == "bt709" or color_space == "bt709":
        info.profile_name = "Rec.709"
        info.profile_family = ProfileFamily.REC709
        info.detection_method = "Color Tags (Rec.709)"
        info.confidence = 0.90
        return info, sidecar_path

    # Unlabeled metadata — keep default Rec.709 with low confidence so visual heuristic can refine it!
    info.profile_name = "Rec.709 (Unlabeled)"
    info.profile_family = ProfileFamily.REC709
    info.detection_method = "Default (Unlabeled)"
    info.confidence = 0.45
    return info, sidecar_path


def refine_profile_with_frames(profile: CameraProfileInfo, rgb_frames: List[np.ndarray]) -> CameraProfileInfo:
    """
    When container metadata did not explicitly identify a Log/HDR profile (confidence < 0.85),
    inspect luminance & saturation distribution to catch stripped Log / Flat footage!
    """
    if profile.confidence >= 0.85 or not rgb_frames:
        return profile

    import cv2

    p2_vals, p98_vals, sat_vals, std_vals = [], [], [], []
    for rgb in rgb_frames:
        small = cv2.resize(rgb, (240, 135), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        y = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        p2, p98 = np.percentile(y, [2, 98])
        p2_vals.append(float(p2))
        p98_vals.append(float(p98))
        std_vals.append(float(np.std(y)))
        sat_vals.append(float(np.mean(hsv[:, :, 1])))

    mean_p2 = float(np.mean(p2_vals))
    mean_p98 = float(np.mean(p98_vals))
    mean_sat = float(np.mean(sat_vals))
    mean_std = float(np.mean(std_vals))

    # Typical Log footage signature: lifted blacks (p2 >= 18), rolled-off highlights (p98 <= 238),
    # low contrast std (<= 46), and muted chroma saturation (mean_sat <= 62).
    if mean_p2 >= 18.0 and mean_p98 <= 238.0 and mean_std <= 46.0 and mean_sat <= 62.0:
        brand_guess = {
            "Sony": "S-Log (Heuristic)",
            "Canon": "C-Log (Heuristic)",
            "DJI": "D-Log (Heuristic)",
            "Panasonic": "V-Log (Heuristic)",
            "Nikon": "N-Log (Heuristic)",
            "Fujifilm": "F-Log (Heuristic)",
            "Apple": "Apple Log (Heuristic)",
        }.get(profile.camera_make, "Flat / Log (Heuristic)")
        profile.profile_name = brand_guess
        profile.profile_family = ProfileFamily.LOG if profile.bit_depth >= 10 else ProfileFamily.FLAT_CINE
        profile.detection_method = "Visual Histogram Heuristic"
        profile.confidence = 0.72
    elif profile.profile_name == "Rec.709 (Unlabeled)":
        profile.profile_name = "Rec.709"
        profile.profile_family = ProfileFamily.REC709
        profile.detection_method = "Visual + Standard"
        profile.confidence = 0.70

    return profile
