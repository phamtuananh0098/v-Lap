"""Universal High-Speed Photo Loader & EXIF/RAW/HEIC/AVIF Engine for v-Lap V1.1.

Supports all modern phone & camera image formats:
- Standard & Web: .jpg, .jpeg, .png, .webp, .bmp, .tif, .tiff, .gif, .jp2, .psd
- Modern Phone HDR / High-Efficiency: .heic, .heif, .avif (via pillow-heif)
- All Camera RAW formats (via rawpy / LibRaw):
  Sony (.arw, .srf, .sr2), Canon (.cr2, .cr3, .crw), Nikon (.nef, .nrw),
  Fujifilm (.raf), Panasonic (.rw2), Olympus/OM (.orf), Adobe/Apple/DJI/Leica (.dng, .rwl),
  Pentax (.pef), Sigma (.x3f), Samsung (.srw), Hasselblad (.3fr, .fff), Phase One (.iiq),
  Epson/Kodak/Minolta (.erf, .kdc, .dcr, .mrw).

Provides:
- Blazing-fast thumbnail/preview decoding (extracts embedded JPEG from RAW in <5ms!)
- Full-quality RAW demosaicing (camera WB) for Color Matching & Full-Res Export
- Non-destructive 90-degree rotation tracking (0 / 90 / 180 / 270 deg) + batch rotated export!
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from core.paths import get_cache_dir

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HAS_HEIF = True
except Exception:
    HAS_HEIF = False

try:
    import rawpy

    HAS_RAWPY = True
except Exception:
    HAS_RAWPY = False


STANDARD_PHOTO_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".jp2", ".psd",
}

PHONE_HEIF_EXTS = {
    ".heic", ".heif", ".avif", ".hif",
}

CAMERA_RAW_EXTS = {
    ".arw", ".srf", ".sr2",          # Sony
    ".cr2", ".cr3", ".crw",          # Canon
    ".nef", ".nrw",                  # Nikon
    ".raf",                          # Fujifilm
    ".rw2",                          # Panasonic / Lumix
    ".orf",                          # Olympus / OM System
    ".dng", ".rwl",                  # Adobe / Apple ProRAW / Leica / DJI / Ricoh / Xiaomi
    ".pef",                          # Pentax
    ".x3f",                          # Sigma
    ".srw",                          # Samsung
    ".3fr", ".fff",                  # Hasselblad
    ".iiq",                          # Phase One
    ".erf", ".kdc", ".dcr", ".mrw",  # Legacy / Studio RAW
}

ALL_PHOTO_EXTS = STANDARD_PHOTO_EXTS | PHONE_HEIF_EXTS | CAMERA_RAW_EXTS

PHOTO_FILE_DIALOG_FILTER = (
    "Tất cả ảnh (JPG · PNG · HEIC · AVIF · Camera RAW) ("
    + " ".join(f"*{ext}" for ext in sorted(ALL_PHOTO_EXTS))
    + ");;Camera RAW (*.arw *.cr2 *.cr3 *.nef *.raf *.dng *.rw2 *.orf *.pef *.srw *.3fr *.iiq *.rwl);;"
    "Ảnh Điện thoại & Phổ biến (*.jpg *.jpeg *.png *.heic *.heif *.avif *.webp *.tif *.tiff *.bmp)"
)


def is_raw_photo(path: Path) -> bool:
    return path.suffix.lower() in CAMERA_RAW_EXTS


def is_phone_heif(path: Path) -> bool:
    return path.suffix.lower() in PHONE_HEIF_EXTS


def is_supported_photo(path: Path) -> bool:
    return path.suffix.lower() in ALL_PHOTO_EXTS


def photo_format_group(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in CAMERA_RAW_EXTS:
        return "RAW"
    if ext in PHONE_HEIF_EXTS:
        return "HEIC/AVIF"
    return "JPG/PNG/TIF"


@dataclass
class PhotoItem:
    """Metadata & curation state for a single photo in v-Lap Batch Photo Studio."""

    file_path: Path
    width: int = 0
    height: int = 0
    file_size_mb: float = 0.0
    format_ext: str = ""
    format_group: str = "JPG/PNG/TIF"
    camera_info: str = ""
    rotation_deg: int = 0            # User manual rotation: 0, 90, 180, 270 (clockwise)
    picked: bool = False
    rejected: bool = False
    rating: int = 0                  # 0..5 stars
    thumb_path: str = ""

    @property
    def filename(self) -> str:
        return self.file_path.name

    @property
    def effective_size(self) -> Tuple[int, int]:
        if self.rotation_deg % 180 == 90:
            return (self.height, self.width)
        return (self.width, self.height)

    @property
    def orientation(self) -> str:
        w, h = self.effective_size
        if w <= 0 or h <= 0:
            return "Không rõ"
        r = w / float(h)
        if r > 1.05:
            return "Ngang"
        if r < 0.95:
            return "Dọc"
        return "Vuông"


def apply_rotation_np(rgb_u8: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Rotate RGB numpy array clockwise by 0 / 90 / 180 / 270 degrees."""
    deg = int(rotation_deg) % 360
    if deg == 90:
        return np.ascontiguousarray(np.rot90(rgb_u8, k=3))  # 90 CW
    if deg == 180:
        return np.ascontiguousarray(np.rot90(rgb_u8, k=2))
    if deg == 270:
        return np.ascontiguousarray(np.rot90(rgb_u8, k=1))  # 270 CW = 90 CCW
    return rgb_u8


def apply_rotation_pil(img: Image.Image, rotation_deg: int) -> Image.Image:
    """Rotate PIL image clockwise by 0 / 90 / 180 / 270 degrees."""
    deg = int(rotation_deg) % 360
    if deg == 90:
        return img.transpose(Image.Transpose.ROTATE_270)  # PIL rotates CCW
    if deg == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if deg == 270:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def _load_raw_pil(path: Path, fast_preview: bool = True, max_dim: Optional[int] = None) -> Optional[Image.Image]:
    """Decode any Camera RAW file (.arw/.cr3/.nef/.raf/.dng/...) via LibRaw (rawpy)."""
    if not HAS_RAWPY:
        # Fallback: some TIFF-based RAWs (DNG/CR2/NEF) can still be opened by Pillow directly
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                if max_dim and max(im.size) > max_dim:
                    im.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
                return im.copy()
        except Exception:
            return None

    try:
        with rawpy.imread(str(path)) as raw:
            if fast_preview:
                # 1. Ultra-fast embedded JPEG preview (<5ms per RAW!)
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        im = Image.open(io.BytesIO(thumb.data))
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        if max_dim and max(im.size) > max_dim:
                            im.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
                        return im
                    elif thumb.format == rawpy.ThumbFormat.BITMAP:
                        im = Image.fromarray(thumb.data).convert("RGB")
                        if max_dim and max(im.size) > max_dim:
                            im.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
                        return im
                except Exception:
                    pass
                # 2. Fast half-size demosaic fallback
                rgb = raw.postprocess(use_camera_wb=True, half_size=True, no_auto_bright=False, output_bps=8)
                im = Image.fromarray(rgb).convert("RGB")
                if max_dim and max(im.size) > max_dim:
                    im.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
                return im
            else:
                # Full-resolution high-quality RAW demosaic for Color Grading & Final Export!
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    no_auto_bright=False,
                    output_bps=8,
                    demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                )
                im = Image.fromarray(rgb).convert("RGB")
                if max_dim and max(im.size) > max_dim:
                    im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                return im
    except Exception:
        # Final Pillow fallback (handles standard images renamed with raw ext or uncompressed DNG)
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                if max_dim and max(im.size) > max_dim:
                    im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                return im.copy()
        except Exception:
            return None


def load_photo_pil(
    path: Path,
    max_dim: Optional[int] = None,
    fast_raw_preview: bool = True,
    rotation_deg: int = 0,
) -> Optional[Image.Image]:
    """Load ANY supported photo (Phone JPG/HEIC/AVIF, PNG/WebP/TIFF/PSD, or Camera RAW) as RGB PIL Image."""
    if not path.exists():
        return None
    img: Optional[Image.Image] = None
    if is_raw_photo(path):
        img = _load_raw_pil(path, fast_preview=fast_raw_preview, max_dim=max_dim)
    else:
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im)
                if im.mode != "RGB":
                    im = im.convert("RGB")
                if max_dim and max(im.size) > max_dim:
                    im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS if max_dim >= 900 else Image.Resampling.BILINEAR)
                img = im.copy()
        except Exception:
            img = None

    if img is not None and rotation_deg % 360 != 0:
        img = apply_rotation_pil(img, rotation_deg)
    return img


def load_photo_rgb_u8(
    path: Path,
    max_dim: Optional[int] = 1200,
    fast_raw_preview: bool = True,
    rotation_deg: int = 0,
) -> Optional[np.ndarray]:
    """Load ANY supported photo as uint8 RGB NumPy array."""
    im = load_photo_pil(path, max_dim=max_dim, fast_raw_preview=fast_raw_preview, rotation_deg=rotation_deg)
    if im is None:
        return None
    return np.asarray(im, dtype=np.uint8)


def _extract_camera_exif(path: Path) -> str:
    if is_raw_photo(path):
        return f"Camera RAW ({path.suffix.lstrip('.').upper()})"
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if exif:
                make = str(exif.get(271, "") or "").strip()
                model = str(exif.get(272, "") or "").strip()
                if model and make and make.lower() in model.lower():
                    return model
                combined = f"{make} {model}".strip()
                if combined:
                    return combined
    except Exception:
        pass
    return photo_format_group(path)


def build_photo_item(path: Path, thumb_size: int = 380) -> PhotoItem:
    """Create a PhotoItem with disk-cached JPEG thumbnail & dimensions for 60fps browsing."""
    stat = path.stat()
    item = PhotoItem(
        file_path=path,
        file_size_mb=round(stat.st_size / (1024 * 1024), 2),
        format_ext=path.suffix.lstrip(".").upper(),
        format_group=photo_format_group(path),
        camera_info=_extract_camera_exif(path),
    )

    thumb_dir = get_cache_dir(create=True) / "photo_thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(f"{path.resolve()}|{stat.st_mtime}|{stat.st_size}".encode("utf-8", errors="ignore")).hexdigest()[:16]
    tpath = thumb_dir / f"{key}.jpg"

    # Probe native dimensions quickly
    if not is_raw_photo(path):
        try:
            with Image.open(path) as im:
                im_t = ImageOps.exif_transpose(im)
                item.width, item.height = im_t.size
                if not tpath.exists():
                    rgb = im_t.convert("RGB")
                    rgb.thumbnail((thumb_size, thumb_size), Image.Resampling.BILINEAR)
                    rgb.save(tpath, format="JPEG", quality=84)
                item.thumb_path = str(tpath)
                return item
        except Exception:
            pass

    # RAW or fallback path
    im = load_photo_pil(path, max_dim=thumb_size, fast_raw_preview=True)
    if im is not None:
        item.width, item.height = im.size
        if not tpath.exists():
            im.save(tpath, format="JPEG", quality=84)
        item.thumb_path = str(tpath)
        # Try getting native full RAW sensor dimensions if rawpy available
        if is_raw_photo(path) and HAS_RAWPY:
            try:
                with rawpy.imread(str(path)) as raw:
                    sz = raw.sizes
                    if sz.flip in (5, 6):
                        item.width, item.height = int(sz.height), int(sz.width)
                    else:
                        item.width, item.height = int(sz.width), int(sz.height)
            except Exception:
                pass
    return item


def scan_photo_files(folder: Path, recursive: bool = False) -> List[Path]:
    if not folder.exists():
        return []
    it = folder.rglob("*") if recursive else folder.glob("*")
    files = [p for p in it if p.is_file() and is_supported_photo(p) and not p.name.startswith("._")]
    files.sort(key=lambda x: str(x).lower())
    return files


def export_photo_with_rotation(
    item: PhotoItem,
    out_path: Path,
    jpeg_quality: int = 96,
) -> Tuple[bool, str]:
    """Decode full-resolution photo (including Camera RAW / HEIC / AVIF), apply user 90-deg rotation, and save."""
    try:
        im = load_photo_pil(item.file_path, max_dim=None, fast_raw_preview=False, rotation_deg=item.rotation_deg)
        if im is None:
            return False, f"Không thể giải mã ảnh: {item.filename}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ext = out_path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            im.save(out_path, format="JPEG", quality=jpeg_quality, subsampling=0)
        elif ext == ".png":
            im.save(out_path, format="PNG")
        elif ext in (".tif", ".tiff"):
            im.save(out_path, format="TIFF")
        elif ext == ".webp":
            im.save(out_path, format="WEBP", quality=jpeg_quality)
        else:
            im.save(out_path)
        return True, f"Đã xuất: {out_path.name}"
    except Exception as exc:
        return False, str(exc)
