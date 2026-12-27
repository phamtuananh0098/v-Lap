"""GitHub Releases Auto-Updater Engine for v-Lap V1.1 (Open-Source Distribution).

Features:
- Checks GitHub Releases API (`https://api.github.com/repos/{owner}/{repo}/releases/latest`)
- Accurate semantic version comparison (handles `v1.2.0`, `V1.2`, `1.2.1-beta`, etc.)
- Supports BOTH single-file Windows installers (`*Setup*.exe`) AND multi-slice Inno Setup
  installers (`*Setup*.exe` + companion `*-1.bin`, `*-2.bin`, ... safely under GitHub's 2GB limit!)
- Streaming download with unified progress callback, Cancel support, and optional SHA-256 checksum verification
- Safe handoff to Inno Setup (`/SP- /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS`) so the running app
  closes cleanly, upgrades in-place, and automatically relaunches the new version!
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from core.version import APP_NAME, APP_VERSION, DEFAULT_GITHUB_REPO

ProgressCB = Callable[[int, int, str], None]  # (downloaded_bytes, total_bytes, status_text)
CancelCheck = Callable[[], bool]


@dataclass
class UpdateAsset:
    name: str
    download_url: str
    size_bytes: int = 0


@dataclass
class UpdateInfo:
    current_version: str = APP_VERSION
    latest_version: str = APP_VERSION
    has_update: bool = False
    release_name: str = ""
    release_notes: str = ""
    published_at: str = ""
    html_url: str = ""
    repo: str = ""
    installer_asset: Optional[UpdateAsset] = None
    companion_assets: List[UpdateAsset] = field(default_factory=list)
    checksum_asset: Optional[UpdateAsset] = None
    error: str = ""

    @property
    def total_download_bytes(self) -> int:
        total = self.installer_asset.size_bytes if self.installer_asset else 0
        for c in self.companion_assets:
            total += c.size_bytes
        return total

    @property
    def all_download_assets(self) -> List[UpdateAsset]:
        out: List[UpdateAsset] = []
        if self.installer_asset:
            out.append(self.installer_asset)
        out.extend(self.companion_assets)
        return out


def normalize_github_repo(raw: str) -> str:
    """Accept 'owner/repo' or 'https://github.com/owner/repo(.git)' and return clean 'owner/repo'."""
    s = (raw or "").strip()
    if not s:
        return ""
    s = re.sub(r"^https?://(www\.)?github\.com/", "", s, flags=re.IGNORECASE)
    s = s.strip("/")
    if s.endswith(".git"):
        s = s[:-4]
    parts = [p for p in s.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return ""


def parse_version(ver: str) -> Tuple[int, ...]:
    """Parse semantic version tags like 'v1.2.0', 'V1.1.3', 'v-Lap-v1.2' into integer tuples."""
    if not ver:
        return (0, 0, 0)
    m = re.search(r"(\d+(?:\.\d+)+)", ver)
    if not m:
        m_single = re.search(r"(\d+)", ver)
        return (int(m_single.group(1)), 0, 0) if m_single else (0, 0, 0)
    nums = [int(x) for x in m.group(1).split(".")]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def is_newer_version(latest: str, current: str = APP_VERSION) -> bool:
    return parse_version(latest) > parse_version(current)


def _select_windows_assets(raw_assets: list) -> Tuple[Optional[UpdateAsset], List[UpdateAsset], Optional[UpdateAsset]]:
    """Select main Windows Setup .exe, any Inno Setup .bin slices, and optional .sha256 file."""
    assets: List[UpdateAsset] = []
    for a in raw_assets or []:
        name = str(a.get("name") or "")
        url = str(a.get("browser_download_url") or "")
        sz = int(a.get("size") or 0)
        if name and url:
            assets.append(UpdateAsset(name=name, download_url=url, size_bytes=sz))

    # Prefer Setup*.exe, fallback to any .exe
    exe_candidates = [a for a in assets if a.name.lower().endswith(".exe")]
    installer: Optional[UpdateAsset] = None
    for a in exe_candidates:
        if "setup" in a.name.lower() or "installer" in a.name.lower():
            installer = a
            break
    if installer is None and exe_candidates:
        installer = exe_candidates[0]

    companions: List[UpdateAsset] = []
    if installer is not None:
        stem = Path(installer.name).stem.lower()
        for a in assets:
            low = a.name.lower()
            if low.endswith(".bin") and low.startswith(stem):
                companions.append(a)
        companions.sort(key=lambda x: x.name.lower())

    checksum: Optional[UpdateAsset] = None
    for a in assets:
        low = a.name.lower()
        if low.endswith(".sha256") or "sha256" in low or "checksum" in low:
            checksum = a
            break

    return installer, companions, checksum


def check_for_updates(
    github_repo: str = "",
    current_version: str = APP_VERSION,
    api_url_override: Optional[str] = None,
    timeout: int = 10,
) -> UpdateInfo:
    """Query GitHub Releases API for the latest published release."""
    repo = normalize_github_repo(github_repo or DEFAULT_GITHUB_REPO)
    info = UpdateInfo(current_version=current_version, latest_version=current_version, repo=repo)

    if api_url_override:
        url = api_url_override
    else:
        if not repo:
            info.error = (
                "Chưa cấu hình kho GitHub (owner/repo) để kiểm tra cập nhật.\n"
                "Hãy nhập đường dẫn GitHub repo của bạn (VD: username/v-Lap) vào ô phía trên."
            )
            return info
        url = f"https://api.github.com/repos/{repo}/releases/latest"

    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"{APP_NAME}/{current_version}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            info.error = f"Không tìm thấy Release nào trên kho GitHub '{repo}' (HTTP 404). Hãy tạo 1 GitHub Release trước."
        elif exc.code == 403:
            info.error = "GitHub API tạm giới hạn lượt gọi (HTTP 403). Vui lòng thử lại sau vài phút."
        else:
            info.error = f"Lỗi GitHub API (HTTP {exc.code}): {exc.reason}"
        return info
    except Exception as exc:
        info.error = f"Không thể kết nối máy chủ cập nhật: {exc}"
        return info

    tag = str(data.get("tag_name") or data.get("name") or "").strip()
    if not tag:
        info.error = "Phản hồi GitHub Release không có số phiên bản (tag_name)."
        return info

    info.latest_version = tag.lstrip("vV").strip() or tag
    info.release_name = str(data.get("name") or tag).strip()
    info.release_notes = str(data.get("body") or "Không có ghi chú phát hành.").strip()
    info.published_at = str(data.get("published_at") or "")[:10]
    info.html_url = str(data.get("html_url") or (f"https://github.com/{repo}/releases" if repo else ""))
    info.installer_asset, info.companion_assets, info.checksum_asset = _select_windows_assets(data.get("assets", []))
    info.has_update = is_newer_version(info.latest_version, current_version)
    return info


def _parse_sha256_manifest(text: str) -> Dict[str, str]:
    """Parse standard `<hex>  <filename>` SHA-256 manifest lines."""
    out: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if m:
            out[Path(m.group(2).strip()).name.lower()] = m.group(1).lower()
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def download_update_bundle(
    info: UpdateInfo,
    dest_dir: Optional[Path] = None,
    progress_cb: Optional[ProgressCB] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> Tuple[bool, str, Optional[Path]]:
    """
    Download installer .exe (+ any companion Inno Setup .bin slices) and verify SHA-256 if present.
    Returns `(ok, message, local_installer_exe_path)`.
    """
    if not info.installer_asset:
        return False, "Bản phát hành trên GitHub chưa đính kèm file cài đặt Windows (.exe).", None

    safe_ver = re.sub(r"[^0-9A-Za-z._-]+", "_", info.latest_version or "latest")
    out_dir = dest_dir or (Path(tempfile.gettempdir()) / "v-Lap_Updates" / f"v{safe_ver}")
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = info.all_download_assets
    total_bytes = sum(max(0, a.size_bytes) for a in assets)
    done_bytes = 0
    downloaded_paths: List[Path] = []

    try:
        for idx, asset in enumerate(assets, start=1):
            target = out_dir / asset.name
            tmp_file = target.with_name(asset.name + ".part")

            # Resume/reuse if already fully downloaded with matching exact size
            if target.exists() and asset.size_bytes > 0 and target.stat().st_size == asset.size_bytes:
                done_bytes += asset.size_bytes
                downloaded_paths.append(target)
                if progress_cb:
                    progress_cb(done_bytes, max(1, total_bytes), f"Đã có sẵn file ({idx}/{len(assets)}): {asset.name}")
                continue

            req = urllib.request.Request(asset.download_url, headers={"User-Agent": f"{APP_NAME}/{APP_VERSION}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp_len = int(resp.headers.get("Content-Length") or asset.size_bytes or 0)
                if asset.size_bytes == 0 and resp_len > 0:
                    total_bytes += resp_len
                with tmp_file.open("wb") as f:
                    while True:
                        if cancel_check and cancel_check():
                            raise InterruptedError("Đã hủy tải bản cập nhật.")
                        chunk = resp.read(512 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done_bytes += len(chunk)
                        if progress_cb:
                            mb_d = done_bytes / (1024 * 1024)
                            mb_t = max(done_bytes, total_bytes) / (1024 * 1024)
                            progress_cb(
                                done_bytes,
                                max(done_bytes, total_bytes, 1),
                                f"Đang tải ({idx}/{len(assets)}) {asset.name}: {mb_d:.1f} / {mb_t:.1f} MB",
                            )
            tmp_file.replace(target)
            downloaded_paths.append(target)

        # Optional SHA-256 verification when checksum asset is published on GitHub Release
        if info.checksum_asset is not None:
            if progress_cb:
                progress_cb(done_bytes, max(done_bytes, total_bytes, 1), "Đang kiểm tra toàn vẹn mã SHA-256...")
            try:
                req_c = urllib.request.Request(
                    info.checksum_asset.download_url, headers={"User-Agent": f"{APP_NAME}/{APP_VERSION}"}
                )
                with urllib.request.urlopen(req_c, timeout=20) as resp_c:
                    manifest = _parse_sha256_manifest(resp_c.read().decode("utf-8", errors="ignore"))
                for p in downloaded_paths:
                    expected = manifest.get(p.name.lower())
                    if expected:
                        actual = _sha256_file(p)
                        if actual != expected:
                            p.unlink(missing_ok=True)
                            return False, f"Sai mã kiểm tra SHA-256 cho file {p.name} (file tải về có thể bị lỗi).", None
            except Exception:
                pass

        installer_local = out_dir / info.installer_asset.name
        if not installer_local.exists():
            return False, "Không tìm thấy file cài đặt sau khi tải xuống.", None
        return True, f"Đã tải xong bản cập nhật v{info.latest_version}!", installer_local
    except InterruptedError as exc:
        for p in out_dir.glob("*.part"):
            p.unlink(missing_ok=True)
        return False, str(exc), None
    except Exception as exc:
        for p in out_dir.glob("*.part"):
            p.unlink(missing_ok=True)
        return False, f"Lỗi khi tải bản cập nhật: {exc}", None


def launch_installer_for_upgrade(installer_exe: Path) -> Tuple[bool, str]:
    """
    Launch downloaded Inno Setup installer cleanly as a detached process so it can upgrade
    the installed app in-place and restart automatically once this process exits.
    """
    if not installer_exe.exists():
        return False, f"Không tìm thấy bộ cài đặt: {installer_exe}"
    try:
        args = [str(installer_exe), "/SP-", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"]
        kwargs = {}
        if os.name == "nt":
            # Detached so installer survives immediately after QApplication.quit()
            kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        subprocess.Popen(args, cwd=str(installer_exe.parent), **kwargs)
        return True, "Đang khởi chạy trình cài đặt bản mới..."
    except Exception as exc:
        return False, f"Không thể mở trình cài đặt: {exc}"
