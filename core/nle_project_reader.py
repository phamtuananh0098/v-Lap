"""Direct Project & Proxy Media Reader for Adobe Premiere Pro (.prproj) & DaVinci Resolve (.drp / .dra / .fcpxml / .xml / .edl).

Capabilities:
- Parse Adobe Premiere Pro `.prproj` (gzip-compressed or plain XML):
  extracts ALL referenced source video paths, linked Proxy paths, relative paths, Bin names, and Sequence names.
- Parse DaVinci Resolve `.drp` (ZIP XML archive) and `.dra` (Resolve Project Archive folder):
  extracts ALL Media Pool source paths, ProxyMediaPath / Proxy/ folders, MediaFiles/, Bin names, and Timelines.
- Parse FCP7 `.xml`, Resolve `.fcpxml`, and `.edl` files directly into loadable source + proxy clip lists.
- Smart Proxy detection (`_Proxy`, `Proxy/`, `Proxies/`, `Proxy Media/`, `.LRV`, `OptimizedMedia`) & automatic
  Original <-> Proxy pairing even when original 4K/8K RAW files are offline on another drive!
"""

from __future__ import annotations

import gzip
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from core.models import VideoAnalysisResult

NLE_PROJECT_EXTENSIONS: Set[str] = {".prproj", ".drp", ".xml", ".fcpxml", ".edl"}
NLE_ARCHIVE_DIR_EXTENSIONS: Set[str] = {".dra"}

# All video extensions including camera proxy containers (.lrv)
ALL_VIDEO_AND_PROXY_EXTS: Set[str] = {
    ".mp4", ".mov", ".mkv", ".mxf", ".avi", ".mts", ".m2ts", ".webm",
    ".m4v", ".mpg", ".mpeg", ".ts", ".braw", ".r3d", ".crm", ".insv",
    ".lrv",
}

PROXY_FOLDER_HINTS: Set[str] = {
    "proxy",
    "proxies",
    "proxy media",
    "proxymedia",
    "proxy_media",
    "premiere proxies",
    "adobe premiere pro proxy",
    "optimizedmedia",
    "optimized media",
    "transcoded",
    "lowres",
    "lrv",
}

_PROXY_STEM_RE = re.compile(
    r"(?:[_\-\.\s]+(?:proxy|proxies|prx|lowres|lrv|offline|transcode|transcoded))+$",
    re.IGNORECASE,
)


def is_proxy_video_path(path: Path) -> bool:
    """Return True if a video path is a Premiere, Resolve, or Camera Proxy file."""
    ext = path.suffix.lower()
    if ext == ".lrv":
        return True
    stem_l = path.stem.lower()
    if _PROXY_STEM_RE.search(stem_l) or stem_l.startswith("proxy_") or "proxy" in stem_l.split("_"):
        return True
    for part in path.parts[:-1]:
        pl = part.strip().lower()
        if pl in PROXY_FOLDER_HINTS or "proxy" in pl:
            return True
    return False


def canonical_media_stem(path: Path) -> str:
    """Normalize filename stem so `A001_Proxy.mov`, `A001.LRV`, and `A001.MP4` all match to `a001`."""
    s = path.stem.strip()
    s = _PROXY_STEM_RE.sub("", s)
    # GoPro GL010042.LRV -> GX010042.MP4 / GH010042.MP4 match by numeric suffix
    m_gp = re.match(r"^G[LHX](\d{6})$", s, re.IGNORECASE)
    if m_gp:
        return f"gopro_{m_gp.group(1)}"
    return s.lower()


def _clean_path_string(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if s.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(s)
        p = urllib.parse.unquote(parsed.path or "")
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            p = f"//{parsed.netloc}{p}"
        if os.name == "nt" and re.match(r"^/[A-Za-z]:", p):
            p = p[1:]
        s = p
    # Normalize slashes for Windows
    if os.name == "nt":
        s = s.replace("/", "\\")
        # Strip leading \\?\ extended prefix if present
        if s.startswith("\\\\?\\"):
            s = s[4:]
    return s


def _resolve_candidate_path(
    raw_path: str,
    project_dir: Path,
    search_roots: Sequence[Path] = (),
    rel_hint: str = "",
) -> Optional[Path]:
    """Resolve an absolute or relative NLE media path, trying fallback search roots if moved across drives."""
    cleaned = _clean_path_string(raw_path)
    candidates: List[Path] = []
    if cleaned:
        p = Path(cleaned)
        if p.exists() and p.is_file():
            return p
        candidates.append(p)
        if not p.is_absolute():
            rp = (project_dir / p)
            if rp.exists() and rp.is_file():
                return rp
            candidates.append(rp)

    if rel_hint:
        rc = _clean_path_string(rel_hint)
        if rc:
            rp2 = project_dir / rc
            if rp2.exists() and rp2.is_file():
                return rp2
            candidates.append(rp2)

    # Try matching filename inside search_roots (e.g., .dra MediaFiles/ or user relink folder)
    fname = Path(cleaned).name if cleaned else (Path(_clean_path_string(rel_hint)).name if rel_hint else "")
    if fname:
        fname_l = fname.lower()
        for root in search_roots:
            if not root.exists():
                continue
            direct = root / fname
            if direct.exists() and direct.is_file():
                return direct
            # Quick 2-level search to avoid scanning huge drives
            for sub in ("MediaFiles", "Proxy", "Proxies", "Proxy Media", "Footage", "Video", "Source"):
                cand = root / sub / fname
                if cand.exists() and cand.is_file():
                    return cand
        # Deep index fallback only for explicitly provided search_roots (e.g. .dra or user relink dir)
        for root in search_roots:
            if not root.exists():
                continue
            try:
                for found in root.rglob("*"):
                    if found.is_file() and found.name.lower() == fname_l:
                        return found
            except Exception:
                continue

    return candidates[0] if candidates else None


@dataclass
class NLEMediaEntry:
    """Single source/proxy media reference extracted from a Premiere Pro or DaVinci Resolve project."""

    clip_name: str
    original_path: Optional[Path] = None
    proxy_path: Optional[Path] = None
    bin_name: str = ""
    sequence_names: List[str] = field(default_factory=list)
    nle_app: str = ""
    is_proxy_only: bool = False

    @property
    def exists_original(self) -> bool:
        return self.original_path is not None and self.original_path.exists() and self.original_path.is_file()

    @property
    def exists_proxy(self) -> bool:
        return self.proxy_path is not None and self.proxy_path.exists() and self.proxy_path.is_file()

    @property
    def is_online(self) -> bool:
        return self.exists_original or self.exists_proxy

    @property
    def status_label(self) -> str:
        if self.exists_original and self.exists_proxy:
            return "✅ Gốc + ⚡ Proxy"
        if self.exists_original:
            return "✅ File Gốc"
        if self.exists_proxy:
            return "⚡ Chỉ Proxy (Gốc offline)" if self.original_path else "⚡ File Proxy"
        return "⚠ Offline (Chưa tìm thấy)"


@dataclass
class NLEProjectReadResult:
    """Complete parsed media & proxy inventory of a Premiere Pro or DaVinci Resolve project."""

    nle_app: str                          # "Adobe Premiere Pro" | "DaVinci Resolve" | "NLE XML / EDL"
    project_name: str
    project_path: Path
    entries: List[NLEMediaEntry] = field(default_factory=list)
    sequences: List[str] = field(default_factory=list)
    bins: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def total_entries(self) -> int:
        return len(self.entries)

    @property
    def online_originals(self) -> int:
        return sum(1 for e in self.entries if e.exists_original)

    @property
    def online_proxies(self) -> int:
        return sum(1 for e in self.entries if e.exists_proxy)

    @property
    def proxy_fallback_only(self) -> int:
        return sum(1 for e in self.entries if not e.exists_original and e.exists_proxy)

    @property
    def offline_count(self) -> int:
        return sum(1 for e in self.entries if not e.is_online)


def _discover_nearby_proxies(
    base_dirs: Sequence[Path],
) -> Dict[str, Path]:
    """Scan Proxy/Proxies/Proxy Media folders near project or footage directories to pair proxies automatically."""
    stem_map: Dict[str, Path] = {}
    scanned_dirs: Set[Path] = set()

    for bdir in base_dirs:
        if not bdir or not bdir.exists():
            continue
        candidates = [bdir]
        for sub in ("Proxy", "Proxies", "Proxy Media", "ProxyMedia", "OptimizedMedia", "MediaFiles"):
            sp = bdir / sub
            if sp.exists() and sp.is_dir():
                candidates.append(sp)
        for d in candidates:
            try:
                rd = d.resolve()
            except Exception:
                rd = d
            if rd in scanned_dirs:
                continue
            scanned_dirs.add(rd)
            try:
                iterator = d.rglob("*") if any(h in d.name.lower() for h in ("proxy", "mediafiles", "optimized")) else d.glob("*")
                for fp in iterator:
                    if not fp.is_file():
                        continue
                    if fp.suffix.lower() not in ALL_VIDEO_AND_PROXY_EXTS:
                        continue
                    if is_proxy_video_path(fp):
                        st = canonical_media_stem(fp)
                        if st and st not in stem_map:
                            stem_map[st] = fp
            except Exception:
                continue
    return stem_map


def _merge_raw_media_paths(
    nle_app: str,
    project_name: str,
    project_path: Path,
    raw_items: Sequence[Tuple[Optional[Path], Optional[Path], str, str]],  # (orig, proxy, bin_name, clip_name)
    sequences: Sequence[str],
    extra_scan_dirs: Sequence[Path] = (),
) -> NLEProjectReadResult:
    """Deduplicate, pair Original <-> Proxy by explicit links and canonical stem, and attach nearby Proxy folders."""
    project_dir = project_path if project_path.is_dir() else project_path.parent
    result = NLEProjectReadResult(
        nle_app=nle_app,
        project_name=project_name,
        project_path=project_path,
        sequences=sorted({s for s in sequences if s}),
    )

    by_stem: Dict[str, NLEMediaEntry] = {}
    media_parent_dirs: Set[Path] = {project_dir}
    for d in extra_scan_dirs:
        if d.exists():
            media_parent_dirs.add(d)

    for orig_p, prox_p, bin_name, clip_name in raw_items:
        # Classify if a path placed in orig_p is actually a proxy file
        if orig_p is not None and prox_p is None and is_proxy_video_path(orig_p):
            prox_p = orig_p
            orig_p = None

        ref_p = orig_p or prox_p
        if ref_p is None:
            continue
        if ref_p.suffix.lower() not in ALL_VIDEO_AND_PROXY_EXTS:
            continue

        if orig_p and orig_p.exists():
            media_parent_dirs.add(orig_p.parent)
        if prox_p and prox_p.exists():
            media_parent_dirs.add(prox_p.parent)

        stem = canonical_media_stem(ref_p)
        if not stem:
            continue

        entry = by_stem.get(stem)
        if entry is None:
            entry = NLEMediaEntry(
                clip_name=clip_name or ref_p.name,
                original_path=orig_p,
                proxy_path=prox_p,
                bin_name=bin_name,
                nle_app=nle_app,
                is_proxy_only=(orig_p is None and prox_p is not None),
            )
            by_stem[stem] = entry
        else:
            if orig_p is not None and (entry.original_path is None or (orig_p.exists() and not entry.exists_original)):
                entry.original_path = orig_p
                entry.is_proxy_only = False
            if prox_p is not None and (entry.proxy_path is None or (prox_p.exists() and not entry.exists_proxy)):
                entry.proxy_path = prox_p
            if bin_name and not entry.bin_name:
                entry.bin_name = bin_name
            if clip_name and not entry.clip_name:
                entry.clip_name = clip_name

    # Auto-discover nearby Proxy/Proxies/Proxy Media folders so implicit Premiere/Resolve proxies are ALWAYS found!
    nearby_proxies = _discover_nearby_proxies(list(media_parent_dirs))
    for stem, prox_fp in nearby_proxies.items():
        if stem in by_stem:
            if not by_stem[stem].exists_proxy:
                by_stem[stem].proxy_path = prox_fp
        else:
            # Standalone proxy inside the project's Proxy folder (e.g. mobile proxy-only edit!)
            by_stem[stem] = NLEMediaEntry(
                clip_name=prox_fp.name,
                original_path=None,
                proxy_path=prox_fp,
                bin_name="Proxies",
                nle_app=nle_app,
                is_proxy_only=True,
            )

    entries = sorted(by_stem.values(), key=lambda e: (e.bin_name.lower(), e.clip_name.lower()))
    result.entries = entries
    result.bins = sorted({e.bin_name for e in entries if e.bin_name})
    return result


# ==================== 1. ADOBE PREMIERE PRO (.prproj) READER ====================

def _read_prproj_xml_bytes(prproj_path: Path) -> bytes:
    raw = prproj_path.read_bytes()
    # Premiere Pro saves .prproj as gzip-compressed XML (magic bytes 1f 8b)
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    return raw


def read_premiere_project(
    prproj_path: Path,
    relink_dir: Optional[Path] = None,
) -> NLEProjectReadResult:
    """Parse an Adobe Premiere Pro `.prproj` file (2022–2026+) including ALL source media & linked Proxy files."""
    project_dir = prproj_path.parent
    search_roots = [project_dir]
    if relink_dir and relink_dir.exists():
        search_roots.insert(0, relink_dir)

    xml_bytes = _read_prproj_xml_bytes(prproj_path)
    root = ET.fromstring(xml_bytes)

    # Build quick ObjectID / ObjectUID lookup for Bin names & MediaProxy cross-references
    media_by_uid: Dict[str, Tuple[Optional[Path], bool, str]] = {}  # uid -> (path, is_proxy, title)
    proxy_link_pairs: List[Tuple[str, str]] = []  # (orig_uid, proxy_uid)
    sequences: List[str] = []
    bin_by_media_uid: Dict[str, str] = {}

    # Walk XML elements once
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]

        if tag == "Sequence":
            nm = elem.findtext("Name")
            if nm and nm.strip():
                sequences.append(nm.strip())

        elif tag == "BinProjectItem":
            bname = (elem.findtext("Name") or "").strip()
            if bname:
                for ref in elem.iter():
                    rtag = ref.tag.split("}")[-1]
                    if rtag in ("ObjectURef", "ObjectRef"):
                        uid = ref.attrib.get("ObjectURef") or ref.attrib.get("ObjectRef") or (ref.text or "").strip()
                        if uid:
                            bin_by_media_uid[uid] = bname

        elif tag == "Media":
            uid = elem.attrib.get("ObjectUID") or elem.attrib.get("ObjectID") or ""
            actual_fp = (elem.findtext("ActualMediaFilePath") or "").strip()
            fp = (elem.findtext("FilePath") or "").strip()
            rel_fp = (elem.findtext("RelativePath") or "").strip()
            title = (elem.findtext("Title") or "").strip()
            is_prx_flag = (elem.findtext("IsProxy") or "").strip().lower() in ("true", "1")

            raw_best = actual_fp or fp
            resolved = _resolve_candidate_path(raw_best, project_dir, search_roots=search_roots, rel_hint=rel_fp)
            if resolved is not None and resolved.suffix.lower() in ALL_VIDEO_AND_PROXY_EXTS:
                is_prx = is_prx_flag or is_proxy_video_path(resolved)
                media_by_uid[uid or str(resolved)] = (resolved, is_prx, title or resolved.name)

                # Explicit attached proxy reference inside <Media>
                for child in elem:
                    ctag = child.tag.split("}")[-1]
                    if ctag in ("ProxyMedia", "AttachedProxy", "Proxy"):
                        p_ref = child.attrib.get("ObjectURef") or child.attrib.get("ObjectRef") or ""
                        if p_ref and uid:
                            proxy_link_pairs.append((uid, p_ref))
                        p_path_txt = (child.findtext("ActualMediaFilePath") or child.findtext("FilePath") or child.text or "").strip()
                        if p_path_txt:
                            prx_res = _resolve_candidate_path(p_path_txt, project_dir, search_roots=search_roots)
                            if prx_res and prx_res.suffix.lower() in ALL_VIDEO_AND_PROXY_EXTS:
                                media_by_uid[f"inline_prx_{uid}_{prx_res.name}"] = (prx_res, True, prx_res.name)
                                proxy_link_pairs.append((uid, f"inline_prx_{uid}_{prx_res.name}"))

    # Pair explicitly linked Original <-> Proxy UIDs
    linked_proxies: Dict[str, Path] = {}
    consumed_proxy_uids: Set[str] = set()
    for orig_uid, prx_uid in proxy_link_pairs:
        if prx_uid in media_by_uid and media_by_uid[prx_uid][0] is not None:
            linked_proxies[orig_uid] = media_by_uid[prx_uid][0]
            consumed_proxy_uids.add(prx_uid)

    raw_items: List[Tuple[Optional[Path], Optional[Path], str, str]] = []
    for uid, (path, is_prx, title) in media_by_uid.items():
        if uid in consumed_proxy_uids:
            continue
        bname = bin_by_media_uid.get(uid, "")
        if is_prx:
            raw_items.append((None, path, bname or "Proxies", title))
        else:
            raw_items.append((path, linked_proxies.get(uid), bname, title))

    return _merge_raw_media_paths(
        nle_app="Adobe Premiere Pro",
        project_name=prproj_path.stem,
        project_path=prproj_path,
        raw_items=raw_items,
        sequences=sequences,
        extra_scan_dirs=[d for d in search_roots if d.exists()],
    )


# ==================== 2. DAVINCI RESOLVE (.drp / .dra) READER ====================

def _extract_resolve_xml_media(
    xml_bytes: bytes,
    project_dir: Path,
    search_roots: Sequence[Path],
    raw_items: List[Tuple[Optional[Path], Optional[Path], str, str]],
    sequences: List[str],
    default_bin: str = "",
) -> None:
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]

        if tag in ("Sm2Sequence", "Sequence", "Timeline"):
            nm = (elem.findtext("Name") or elem.attrib.get("Name") or "").strip()
            if nm:
                sequences.append(nm)

        # Resolve Media Pool clips store DirPath + ClipName / FilePath / MediaFilePath / ProxyMediaPath
        fp_txt = (
            elem.findtext("FilePath")
            or elem.findtext("MediaFilePath")
            or elem.findtext("FullPath")
            or ""
        ).strip()
        dir_txt = (elem.findtext("DirPath") or elem.findtext("DirectoryPath") or "").strip()
        clip_txt = (
            elem.findtext("ClipName")
            or elem.findtext("FileName")
            or elem.findtext("Name")
            or ""
        ).strip()
        prx_txt = (
            elem.findtext("ProxyMediaPath")
            or elem.findtext("ProxyFilePath")
            or elem.findtext("ProxyPath")
            or ""
        ).strip()
        bin_txt = (elem.findtext("BinName") or elem.findtext("FolderName") or default_bin).strip()

        if not fp_txt and dir_txt and clip_txt:
            # Resolve often stores DirPath + ClipName without trailing slash
            fp_txt = str(Path(_clean_path_string(dir_txt)) / clip_txt)

        if fp_txt or prx_txt:
            orig_p = _resolve_candidate_path(fp_txt, project_dir, search_roots=search_roots) if fp_txt else None
            prox_p = _resolve_candidate_path(prx_txt, project_dir, search_roots=search_roots) if prx_txt else None
            if (orig_p and orig_p.suffix.lower() in ALL_VIDEO_AND_PROXY_EXTS) or (
                prox_p and prox_p.suffix.lower() in ALL_VIDEO_AND_PROXY_EXTS
            ):
                raw_items.append((orig_p, prox_p, bin_txt, clip_txt or (orig_p or prox_p).name))


def read_resolve_project(
    drp_or_dra_path: Path,
    relink_dir: Optional[Path] = None,
) -> NLEProjectReadResult:
    """Parse a DaVinci Resolve `.drp` archive OR `.dra` project archive folder (including Proxy & MediaFiles)."""
    is_dra = drp_or_dra_path.is_dir()
    project_dir = drp_or_dra_path if is_dra else drp_or_dra_path.parent
    search_roots: List[Path] = [project_dir]
    if is_dra:
        for sub in ("MediaFiles", "Proxy", "Proxies", "CacheClip"):
            sp = drp_or_dra_path / sub
            if sp.exists():
                search_roots.append(sp)
    if relink_dir and relink_dir.exists():
        search_roots.insert(0, relink_dir)

    raw_items: List[Tuple[Optional[Path], Optional[Path], str, str]] = []
    sequences: List[str] = []

    if is_dra:
        # Parse any embedded .drp or XML files inside the .dra archive folder
        for drp_file in drp_or_dra_path.glob("*.drp"):
            sub_res = read_resolve_project(drp_file, relink_dir=relink_dir or drp_or_dra_path)
            for e in sub_res.entries:
                raw_items.append((e.original_path, e.proxy_path, e.bin_name, e.clip_name))
            sequences.extend(sub_res.sequences)
        for xml_file in drp_or_dra_path.rglob("*.xml"):
            if xml_file.name.lower().endswith("m01.xml"):
                continue  # skip Sony camera sidecars
            try:
                bin_hint = xml_file.parent.name if xml_file.parent != drp_or_dra_path else ""
                _extract_resolve_xml_media(
                    xml_file.read_bytes(), project_dir, search_roots, raw_items, sequences, default_bin=bin_hint
                )
            except Exception:
                continue
        # Also sweep MediaFiles/ & Proxy/ inside .dra directly so zero clips are missed
        for sub_name, is_prx_sub in (("MediaFiles", False), ("Proxy", True), ("Proxies", True)):
            sub_dir = drp_or_dra_path / sub_name
            if sub_dir.exists():
                for fp in sub_dir.rglob("*"):
                    if fp.is_file() and fp.suffix.lower() in ALL_VIDEO_AND_PROXY_EXTS:
                        if is_prx_sub or is_proxy_video_path(fp):
                            raw_items.append((None, fp, "Proxies", fp.name))
                        else:
                            raw_items.append((fp, None, sub_name, fp.name))
    else:
        # `.drp` is a standard ZIP archive containing project.xml, MediaPool/*.xml, SeqContainer/*.xml
        if zipfile.is_zipfile(drp_or_dra_path):
            with zipfile.ZipFile(drp_or_dra_path, "r") as zf:
                for member in zf.namelist():
                    if not member.lower().endswith(".xml"):
                        continue
                    try:
                        bin_hint = Path(member).parent.name if "/" in member else ""
                        if bin_hint.lower() in ("mediapool", "master", "seqcontainer", ""):
                            bin_hint = ""
                        _extract_resolve_xml_media(
                            zf.read(member), project_dir, search_roots, raw_items, sequences, default_bin=bin_hint
                        )
                    except Exception:
                        continue
        else:
            # Plain XML fallback
            _extract_resolve_xml_media(
                drp_or_dra_path.read_bytes(), project_dir, search_roots, raw_items, sequences
            )

    return _merge_raw_media_paths(
        nle_app="DaVinci Resolve",
        project_name=drp_or_dra_path.stem,
        project_path=drp_or_dra_path,
        raw_items=raw_items,
        sequences=sequences,
        extra_scan_dirs=search_roots,
    )


# ==================== 3. FCP7 XML / RESOLVE FCPXML / EDL MEDIA READER ====================

def read_xml_or_edl_project(
    path: Path,
    relink_dir: Optional[Path] = None,
) -> NLEProjectReadResult:
    """Read ALL source & proxy media paths from Premiere FCP7 `.xml`, Resolve `.fcpxml`, or `.edl`."""
    project_dir = path.parent
    search_roots = [project_dir]
    if relink_dir and relink_dir.exists():
        search_roots.insert(0, relink_dir)

    raw_items: List[Tuple[Optional[Path], Optional[Path], str, str]] = []
    sequences: List[str] = []
    ext = path.suffix.lower()
    nle_label = "DaVinci Resolve (FCPXML)" if ext == ".fcpxml" else ("NLE EDL" if ext == ".edl" else "Premiere / Resolve XML")

    if ext == ".edl":
        text = path.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            m_t = re.match(r"^TITLE:\s*(.+)$", line.strip(), re.IGNORECASE)
            if m_t:
                sequences.append(m_t.group(1).strip())
            m_c = re.match(r"^\*\s*FROM CLIP NAME:\s*(.+)$", line.strip(), re.IGNORECASE)
            if m_c:
                cname = m_c.group(1).strip()
                resolved = _resolve_candidate_path(cname, project_dir, search_roots=search_roots)
                if resolved and resolved.suffix.lower() in ALL_VIDEO_AND_PROXY_EXTS:
                    raw_items.append((resolved, None, "EDL Timeline", cname))
    else:
        tree = ET.parse(path)
        root = tree.getroot()
        if ext == ".fcpxml" or root.tag.lower() == "fcpxml":
            nle_label = "DaVinci Resolve (FCPXML)"
            for proj in root.findall(".//project"):
                nm = proj.attrib.get("name", "").strip()
                if nm:
                    sequences.append(nm)
            for asset in root.findall(".//asset"):
                cname = asset.attrib.get("name", "").strip()
                orig_p: Optional[Path] = None
                prox_p: Optional[Path] = None
                direct_src = asset.attrib.get("src", "").strip()
                if direct_src:
                    orig_p = _resolve_candidate_path(direct_src, project_dir, search_roots=search_roots)
                for rep in asset.findall("media-rep"):
                    kind = (rep.attrib.get("kind") or "original-media").lower()
                    src = (rep.attrib.get("src") or "").strip()
                    if not src:
                        continue
                    rp = _resolve_candidate_path(src, project_dir, search_roots=search_roots)
                    if "proxy" in kind:
                        prox_p = rp
                    elif orig_p is None:
                        orig_p = rp
                if orig_p or prox_p:
                    raw_items.append((orig_p, prox_p, "Timeline", cname or (orig_p or prox_p).name))
        else:
            # FCP7 xmeml (Premiere Pro & Resolve XML)
            for seq in root.findall(".//sequence"):
                nm = (seq.findtext("name") or "").strip()
                if nm:
                    sequences.append(nm)
            for f_el in root.findall(".//file"):
                pu = (f_el.findtext("pathurl") or "").strip()
                cname = (f_el.findtext("name") or "").strip()
                if pu:
                    rp = _resolve_candidate_path(pu, project_dir, search_roots=search_roots)
                    if rp and rp.suffix.lower() in ALL_VIDEO_AND_PROXY_EXTS:
                        raw_items.append((rp, None, "XML Sequence", cname or rp.name))

    return _merge_raw_media_paths(
        nle_app=nle_label,
        project_name=path.stem,
        project_path=path,
        raw_items=raw_items,
        sequences=sequences,
        extra_scan_dirs=search_roots,
    )


def read_nle_project(
    project_path: Path,
    relink_dir: Optional[Path] = None,
) -> NLEProjectReadResult:
    """Universal dispatcher: reads Premiere `.prproj`, Resolve `.drp`/`.dra`, or NLE `.xml`/`.fcpxml`/`.edl`."""
    p = Path(project_path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy file/thư mục project: {p}")
    ext = p.suffix.lower()
    if p.is_dir():
        if ext == ".dra" or (p / "project.xml").exists() or any(p.glob("*.drp")):
            return read_resolve_project(p, relink_dir=relink_dir)
        # Check if directory contains a .prproj or .drp inside
        prps = sorted(p.glob("*.prproj"))
        if prps:
            return read_premiere_project(prps[0], relink_dir=relink_dir or p)
        drps = sorted(p.glob("*.drp"))
        if drps:
            return read_resolve_project(drps[0], relink_dir=relink_dir or p)
        raise ValueError(f"Thư mục '{p.name}' không chứa file project Premiere (.prproj) hoặc Resolve (.drp/.dra).")
    if ext == ".prproj":
        return read_premiere_project(p, relink_dir=relink_dir)
    if ext == ".drp":
        return read_resolve_project(p, relink_dir=relink_dir)
    if ext in (".xml", ".fcpxml", ".edl"):
        return read_xml_or_edl_project(p, relink_dir=relink_dir)
    raise ValueError(f"Định dạng project chưa hỗ trợ: {ext}")


def select_project_files_to_load(
    project: NLEProjectReadResult,
    mode: str = "all_with_proxies",  # all_with_proxies | prefer_proxy | originals_only | proxies_only
) -> List[Tuple[Path, Dict[str, str]]]:
    """
    Build ordered list of `(file_path_to_analyze, nle_metadata_tags)` based on chosen proxy mode:
    - `all_with_proxies`: Loads ALL online originals AND ALL online proxies (pairs them cleanly!).
    - `prefer_proxy`: Loads Proxy whenever available (ultra-fast laptop culling!), else Original.
    - `originals_only`: Loads ONLY online Originals (falls back to Proxy ONLY if Original is offline? No, strict originals).
    - `proxies_only`: Loads ONLY online Proxy files in the project.
    """
    out: List[Tuple[Path, Dict[str, str]]] = []
    seen: Set[Path] = set()

    def _add(fp: Path, is_prx: bool, orig_ref: str, prx_ref: str, bname: str) -> None:
        try:
            k = fp.resolve()
        except Exception:
            k = fp
        if k in seen or not fp.exists() or not fp.is_file():
            return
        seen.add(k)
        out.append(
            (
                fp,
                {
                    "is_proxy": "1" if is_prx else "0",
                    "original_source_path": orig_ref,
                    "proxy_file_path": prx_ref,
                    "nle_source_app": project.nle_app,
                    "nle_bin_name": bname,
                },
            )
        )

    for e in project.entries:
        orig_s = str(e.original_path) if e.original_path else ""
        prox_s = str(e.proxy_path) if e.proxy_path else ""

        if mode == "prefer_proxy":
            if e.exists_proxy and e.proxy_path:
                _add(e.proxy_path, True, orig_s, prox_s, e.bin_name)
            elif e.exists_original and e.original_path:
                _add(e.original_path, False, orig_s, prox_s, e.bin_name)
        elif mode == "originals_only":
            if e.exists_original and e.original_path:
                _add(e.original_path, False, orig_s, prox_s, e.bin_name)
        elif mode == "proxies_only":
            if e.exists_proxy and e.proxy_path:
                _add(e.proxy_path, True, orig_s, prox_s, e.bin_name)
        else:  # all_with_proxies
            if e.exists_original and e.original_path:
                _add(e.original_path, False, orig_s, prox_s, e.bin_name)
            if e.exists_proxy and e.proxy_path:
                _add(e.proxy_path, True, orig_s, prox_s, e.bin_name)

    return out


def pair_originals_and_proxies(clips: Sequence[VideoAnalysisResult]) -> Tuple[int, int]:
    """
    Fast O(N) pass over any folder/project clip list:
    - Tags `meta.is_proxy` using `is_proxy_video_path()` if not already tagged
    - Cross-links matching Original <-> Proxy pairs by canonical stem (`A001.MP4` <-> `A001_Proxy.mov` / `A001.LRV`)!
    Returns `(proxy_clip_count, paired_count)`.
    """
    originals_by_stem: Dict[str, VideoAnalysisResult] = {}
    proxies_by_stem: Dict[str, List[VideoAnalysisResult]] = defaultdict(list)

    for c in clips:
        if not c.metadata.is_proxy and is_proxy_video_path(c.file_path):
            c.metadata.is_proxy = True
        stem = canonical_media_stem(c.file_path)
        if not stem:
            continue
        if c.metadata.is_proxy:
            proxies_by_stem[stem].append(c)
        else:
            if stem not in originals_by_stem:
                originals_by_stem[stem] = c

    paired = 0
    for stem, plist in proxies_by_stem.items():
        orig = originals_by_stem.get(stem)
        if orig is not None:
            for prx in plist:
                if not prx.metadata.original_source_path:
                    prx.metadata.original_source_path = str(orig.file_path)
                if not orig.metadata.proxy_file_path:
                    orig.metadata.proxy_file_path = str(prx.file_path)
                paired += 1

    proxy_total = sum(1 for c in clips if c.metadata.is_proxy)
    return proxy_total, paired
