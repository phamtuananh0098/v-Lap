"""Multi-Cloud Storage Connector, Live Quota Inspector & Project Backup Engine for v-Lap.

Supports:
1. Google Drive (API v3 — OAuth2 PKCE / Access Token + Refresh Token + Resumable Chunked Upload)
2. Dropbox (API v2 — OAuth2 PKCE / Access Token + Refresh Token + Chunked Upload Session)
3. Microsoft OneDrive (Graph API v1.0 — OAuth2 / Access Token + Resumable Upload Session)
4. Cloud Desktop Sync Folder / NAS (Google Drive for Desktop / Dropbox Desktop / OneDrive Folder)

Provides:
- Exact live storage quota readout (Total GB/TB, Used GB + %, Remaining GB + %, Trash breakdown)
- Multi-account management saved locally in `%USERPROFILE%/.vlap/cloud_accounts.json`
- One-click backup of 1 project OR ALL projects (Project Data + Action History + XML/CSV/MD + optional Picked/All Videos)
- Pre-flight remaining-space validation before uploading large video archives!
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import http.server
import json
import os
import re
import secrets
import shutil
import socketserver
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from core.exporter import export_csv_report, export_fcp7_xml, export_feedback_report
from core.models import ClipDecision, VideoAnalysisResult
from core.paths import get_app_data_dir
from core.project_manager import ProjectManager, ProjectSnapshot

ProgressCB = Callable[[int, int, str], None]  # (done_bytes, total_bytes, status_msg)
CancelCheck = Callable[[], bool]

PROVIDER_LABELS: Dict[str, str] = {
    "google_drive": "Google Drive (API / OAuth2)",
    "dropbox": "Dropbox (API / OAuth2)",
    "onedrive": "OneDrive (Microsoft Graph API)",
    "sync_folder": "Kho Đồng bộ Máy tính (Drive / Dropbox / OneDrive Desktop / NAS)",
}


def format_bytes(num_bytes: int) -> str:
    n = max(0, int(num_bytes))
    if n >= 1024 ** 4:
        return f"{n / (1024 ** 4):.2f} TB"
    if n >= 1024 ** 3:
        return f"{n / (1024 ** 3):.2f} GB"
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def _safe_remote_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", (name or "").strip()).strip(" .")
    return cleaned or "vLap_Project"


@dataclass
class CloudQuota:
    provider: str = ""
    account_name: str = ""
    account_email: str = ""
    total_bytes: int = 0
    used_bytes: int = 0
    trash_bytes: int = 0
    free_bytes: int = 0
    used_percent: float = 0.0
    free_percent: float = 100.0
    is_unlimited: bool = False
    fetched_at: str = ""
    error: str = ""

    def finalize_percentages(self) -> None:
        self.fetched_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if self.is_unlimited or self.total_bytes <= 0:
            self.used_percent = 0.0
            self.free_percent = 100.0
            return
        self.used_bytes = max(0, min(self.used_bytes, self.total_bytes))
        self.free_bytes = max(0, self.total_bytes - self.used_bytes)
        self.used_percent = round((self.used_bytes / float(self.total_bytes)) * 100.0, 2)
        self.free_percent = round(max(0.0, 100.0 - self.used_percent), 2)


@dataclass
class CloudAccountConfig:
    account_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    label: str = "Cloud Account"
    provider: str = "google_drive"          # google_drive | dropbox | onedrive | sync_folder
    access_token: str = ""
    refresh_token: str = ""
    client_id: str = ""
    client_secret: str = ""
    remote_root_folder: str = "v-Lap_Projects"
    local_sync_path: str = ""               # Used when provider == "sync_folder"
    account_email: str = ""
    api_base_override: str = ""             # Optional custom/mock base URL for testing

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CloudAccountConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class CloudAccountStore:
    """Persists connected cloud accounts locally in `%USERPROFILE%/.vlap/cloud_accounts.json`."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = path or (get_app_data_dir(create=True) / "cloud_accounts.json")

    def list_accounts(self) -> List[CloudAccountConfig]:
        if not self._path.exists():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            return [CloudAccountConfig.from_dict(x) for x in raw.get("accounts", [])]
        except Exception:
            return []

    def save_accounts(self, accounts: Sequence[CloudAccountConfig]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        payload = {"version": 1, "accounts": [a.to_dict() for a in accounts]}
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path)

    def upsert_account(self, acc: CloudAccountConfig) -> List[CloudAccountConfig]:
        items = self.list_accounts()
        for idx, cur in enumerate(items):
            if cur.account_id == acc.account_id:
                items[idx] = acc
                self.save_accounts(items)
                return items
        items.append(acc)
        self.save_accounts(items)
        return items

    def delete_account(self, account_id: str) -> List[CloudAccountConfig]:
        items = [a for a in self.list_accounts() if a.account_id != account_id]
        self.save_accounts(items)
        return items


def detect_local_cloud_sync_folders() -> List[Tuple[str, Path]]:
    """Auto-detect installed Google Drive for Desktop, Dropbox Desktop, or OneDrive sync folders on Windows."""
    found: List[Tuple[str, Path]] = []
    home = Path.home()
    candidates = [
        ("Dropbox Desktop", home / "Dropbox"),
        ("OneDrive Desktop", home / "OneDrive"),
        ("Google Drive (G:)", Path("G:/My Drive")),
        ("Google Drive (H:)", Path("H:/My Drive")),
        ("Google Drive (I:)", Path("I:/My Drive")),
        ("Google Drive (User)", home / "Google Drive"),
    ]
    for env_k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        val = os.environ.get(env_k)
        if val:
            candidates.append((f"{env_k}", Path(val)))
    seen: set[Path] = set()
    for label, p in candidates:
        try:
            if p.exists() and p.is_dir():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append((label, rp))
        except Exception:
            continue
    return found


# ==================== OAUTH2 PKCE BROWSER LOGIN (GOOGLE DRIVE / DROPBOX / ONEDRIVE) ====================

def run_oauth2_pkce_login(
    provider: str,
    client_id: str,
    client_secret: str = "",
    timeout_sec: int = 120,
) -> Tuple[bool, str, str, str]:
    """
    Launch standard browser OAuth2 PKCE (S256) login via local loopback redirect.
    Returns `(ok, message, access_token, refresh_token)`.
    """
    client_id = client_id.strip()
    if not client_id:
        return False, "Vui lòng nhập Client ID / App Key trước khi đăng nhập bằng trình duyệt.", "", ""

    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    state = secrets.token_urlsafe(24)
    captured: Dict[str, str] = {}

    class _CBHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            return

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "code" in qs:
                captured["code"] = qs["code"][0]
                captured["state"] = qs.get("state", [""])[0]
                html = "<html><body style='font-family:Segoe UI;background:#0F1115;color:#34D399;text-align:center;padding:48px'><h2>Da ket noi thanh cong voi v-Lap!</h2><p>Ban co the dong tab trinh duyet nay va quay lai ung dung.</p></body></html>"
            else:
                captured["error"] = qs.get("error", ["cancelled"])[0]
                html = "<html><body style='font-family:Segoe UI;background:#0F1115;color:#F87171;text-align:center;padding:48px'><h2>Dang nhap bi huy hoac loi</h2><p>Vui long quay lai ung dung v-Lap.</p></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _CBHandler)
    port = httpd.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/callback"

    if provider == "google_drive":
        auth_base = "https://accounts.google.com/o/oauth2/v2/auth"
        token_url = "https://oauth2.googleapis.com/token"
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "https://www.googleapis.com/auth/drive.file https://www.googleapis.com/auth/drive.metadata.readonly",
            "access_type": "offline",
            "prompt": "consent",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
        }
    elif provider == "dropbox":
        auth_base = "https://www.dropbox.com/oauth2/authorize"
        token_url = "https://api.dropboxapi.com/oauth2/token"
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "token_access_type": "offline",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
        }
    elif provider == "onedrive":
        auth_base = "https://login.microsoftonline.com/common/oauth2/v2.0/authorize"
        token_url = "https://login.microsoftonline.com/common/oauth2/v2.0/token"
        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "Files.ReadWrite offline_access User.Read",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
        }
    else:
        httpd.server_close()
        return False, "Nhà cung cấp này không dùng OAuth2 trình duyệt.", "", ""

    auth_url = f"{auth_base}?{urllib.parse.urlencode(params)}"
    httpd.timeout = timeout_sec
    try:
        webbrowser.open(auth_url)
        httpd.handle_request()
    finally:
        httpd.server_close()

    if "code" not in captured:
        return False, f"Chưa hoàn tất đăng nhập trình duyệt ({captured.get('error', 'timeout')}).", "", ""
    if captured.get("state") != state:
        return False, "Sai mã bảo mật OAuth2 state.", "", ""

    token_payload = {
        "grant_type": "authorization_code",
        "code": captured["code"],
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        "code_verifier": verifier,
    }
    if client_secret.strip():
        token_payload["client_secret"] = client_secret.strip()

    req = urllib.request.Request(
        token_url,
        data=urllib.parse.urlencode(token_payload).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            tok = json.loads(resp.read().decode("utf-8"))
        at = str(tok.get("access_token") or "")
        rt = str(tok.get("refresh_token") or "")
        if not at:
            return False, "Máy chủ OAuth2 không trả về access_token.", "", ""
        return True, "Đã kết nối tài khoản thành công!", at, rt
    except Exception as exc:
        return False, f"Lỗi đổi mã OAuth2 token: {exc}", "", ""


def _try_refresh_token(acc: CloudAccountConfig) -> bool:
    """Silently refresh expired OAuth2 access_token when refresh_token + client_id are present."""
    if not acc.refresh_token or not acc.client_id:
        return False
    token_urls = {
        "google_drive": "https://oauth2.googleapis.com/token",
        "dropbox": "https://api.dropboxapi.com/oauth2/token",
        "onedrive": "https://login.microsoftonline.com/common/oauth2/v2.0/token",
    }
    turl = token_urls.get(acc.provider)
    if not turl:
        return False
    payload = {
        "grant_type": "refresh_token",
        "refresh_token": acc.refresh_token,
        "client_id": acc.client_id,
    }
    if acc.client_secret:
        payload["client_secret"] = acc.client_secret
    req = urllib.request.Request(
        turl,
        data=urllib.parse.urlencode(payload).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("access_token"):
            acc.access_token = str(data["access_token"])
            return True
    except Exception:
        pass
    return False


def _http_json(
    url: str,
    acc: CloudAccountConfig,
    method: str = "GET",
    body: Optional[bytes] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    timeout: int = 25,
) -> dict:
    for attempt in range(2):
        headers = {"Authorization": f"Bearer {acc.access_token}", "User-Agent": "v-Lap/1.1"}
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and attempt == 0 and _try_refresh_token(acc):
                continue
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            raise RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}") from exc
    return {}


# ==================== LIVE CLOUD STORAGE QUOTA QUERY ====================

def fetch_cloud_quota(acc: CloudAccountConfig) -> CloudQuota:
    """Fetch exact Total / Used / Remaining storage capacity and percentages for any supported cloud provider."""
    q = CloudQuota(provider=acc.provider, account_name=acc.label, account_email=acc.account_email)

    if acc.provider == "sync_folder":
        p = Path(acc.local_sync_path.strip()) if acc.local_sync_path else Path("")
        if not p or not p.exists() or not p.is_dir():
            q.error = f"Không tìm thấy thư mục đồng bộ Cloud: {acc.local_sync_path or '(chưa chọn)'}"
            return q
        try:
            usage = shutil.disk_usage(str(p))
            q.account_name = acc.label or p.name
            q.account_email = str(p)
            q.total_bytes = int(usage.total)
            q.used_bytes = int(usage.used)
            q.free_bytes = int(usage.free)
            q.finalize_percentages()
            return q
        except Exception as exc:
            q.error = f"Không thể đọc dung lượng ổ đĩa: {exc}"
            return q

    if not acc.access_token.strip():
        q.error = "Chưa có Access Token hoặc chưa đăng nhập OAuth2 cho tài khoản đám mây này."
        return q

    base = acc.api_base_override.rstrip("/") if acc.api_base_override else ""
    try:
        if acc.provider == "google_drive":
            url = (base or "https://www.googleapis.com") + "/drive/v3/about?fields=user,storageQuota"
            data = _http_json(url, acc)
            user = data.get("user") or {}
            sq = data.get("storageQuota") or {}
            q.account_name = str(user.get("displayName") or acc.label)
            q.account_email = str(user.get("emailAddress") or acc.account_email)
            limit = int(sq.get("limit") or 0)
            used = int(sq.get("usage") or 0)
            trash = int(sq.get("usageInDriveTrash") or 0)
            q.total_bytes = limit
            q.used_bytes = used
            q.trash_bytes = trash
            q.is_unlimited = limit <= 0
            q.finalize_percentages()
            return q

        if acc.provider == "dropbox":
            api_base = base or "https://api.dropboxapi.com"
            uinfo = _http_json(
                f"{api_base}/2/users/get_current_account",
                acc,
                method="POST",
                body=b"null",
                extra_headers={"Content-Type": "application/json"},
            )
            space = _http_json(
                f"{api_base}/2/users/get_space_usage",
                acc,
                method="POST",
                body=b"null",
                extra_headers={"Content-Type": "application/json"},
            )
            name_obj = uinfo.get("name") or {}
            q.account_name = str(name_obj.get("display_name") or acc.label)
            q.account_email = str(uinfo.get("email") or acc.account_email)
            used = int(space.get("used") or 0)
            alloc = space.get("allocation") or {}
            total = int(alloc.get("allocated") or 0)
            if alloc.get(".tag") == "team":
                used = int(alloc.get("used") or used)
            q.total_bytes = total
            q.used_bytes = used
            q.is_unlimited = total <= 0
            q.finalize_percentages()
            return q

        if acc.provider == "onedrive":
            api_base = base or "https://graph.microsoft.com"
            drv = _http_json(f"{api_base}/v1.0/me/drive", acc)
            owner = (drv.get("owner") or {}).get("user") or {}
            quota = drv.get("quota") or {}
            q.account_name = str(owner.get("displayName") or acc.label)
            q.account_email = str(owner.get("email") or acc.account_email)
            q.total_bytes = int(quota.get("total") or 0)
            q.used_bytes = int(quota.get("used") or 0)
            q.trash_bytes = int(quota.get("deleted") or 0)
            q.is_unlimited = q.total_bytes <= 0
            q.finalize_percentages()
            return q

        q.error = f"Nhà cung cấp không được hỗ trợ: {acc.provider}"
        return q
    except Exception as exc:
        q.error = f"Lỗi kết nối kho lưu trữ: {exc}"
        return q


# ==================== PROVIDER FILE UPLOADERS (CHUNKED / RESUMABLE) ====================

def _gdrive_ensure_folder(acc: CloudAccountConfig, name: str, parent_id: Optional[str] = None) -> str:
    base = (acc.api_base_override.rstrip("/") if acc.api_base_override else "https://www.googleapis.com")
    safe_q = name.replace("'", "\\'")
    q_parts = [f"name='{safe_q}'", "mimeType='application/vnd.google-apps.folder'", "trashed=false"]
    if parent_id:
        q_parts.append(f"'{parent_id}' in parents")
    query = urllib.parse.quote(" and ".join(q_parts))
    res = _http_json(f"{base}/drive/v3/files?q={query}&fields=files(id,name)", acc)
    files = res.get("files") or []
    if files:
        return str(files[0]["id"])
    meta = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
    if parent_id:
        meta["parents"] = [parent_id]
    created = _http_json(
        f"{base}/drive/v3/files?fields=id",
        acc,
        method="POST",
        body=json.dumps(meta).encode("utf-8"),
        extra_headers={"Content-Type": "application/json"},
    )
    return str(created["id"])


def _upload_file_gdrive(
    acc: CloudAccountConfig,
    local_path: Path,
    parent_folder_id: str,
    on_chunk: Callable[[int], None],
    cancel_check: Optional[CancelCheck] = None,
) -> None:
    base = (acc.api_base_override.rstrip("/") if acc.api_base_override else "https://www.googleapis.com")
    size = local_path.stat().st_size
    meta = json.dumps({"name": local_path.name, "parents": [parent_folder_id]}).encode("utf-8")
    init_req = urllib.request.Request(
        f"{base}/upload/drive/v3/files?uploadType=resumable",
        data=meta,
        headers={
            "Authorization": f"Bearer {acc.access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(size),
        },
        method="POST",
    )
    with urllib.request.urlopen(init_req, timeout=30) as resp:
        upload_url = resp.headers.get("Location") or resp.headers.get("location")
    if not upload_url:
        raise RuntimeError("Google Drive không trả về URL tải lên resumable.")

    chunk_size = 8 * 1024 * 1024  # 8 MB chunks (must be multiple of 256 KB for Google Drive!)
    offset = 0
    with local_path.open("rb") as f:
        while offset < size or (size == 0 and offset == 0):
            if cancel_check and cancel_check():
                raise InterruptedError("Đã hủy đẩy file lên Google Drive.")
            chunk = f.read(chunk_size) if size > 0 else b""
            end = offset + len(chunk) - 1
            hdrs = {"Content-Length": str(len(chunk))}
            if size > 0:
                hdrs["Content-Range"] = f"bytes {offset}-{end}/{size}"
            req = urllib.request.Request(upload_url, data=chunk, headers=hdrs, method="PUT")
            try:
                with urllib.request.urlopen(req, timeout=120) as r2:
                    _ = r2.read()
            except urllib.error.HTTPError as exc:
                if exc.code != 308:  # 308 Resume Incomplete is expected between chunks
                    raise
            offset += len(chunk)
            on_chunk(len(chunk))
            if size == 0:
                break


def _upload_file_dropbox(
    acc: CloudAccountConfig,
    local_path: Path,
    remote_path: str,
    on_chunk: Callable[[int], None],
    cancel_check: Optional[CancelCheck] = None,
) -> None:
    content_base = (acc.api_base_override.rstrip("/") if acc.api_base_override else "https://content.dropboxapi.com")
    size = local_path.stat().st_size
    if not remote_path.startswith("/"):
        remote_path = "/" + remote_path

    if size <= 64 * 1024 * 1024:
        data = local_path.read_bytes()
        if cancel_check and cancel_check():
            raise InterruptedError("Đã hủy đẩy file lên Dropbox.")
        api_arg = json.dumps({"path": remote_path, "mode": "overwrite", "autorename": False, "mute": True})
        req = urllib.request.Request(
            f"{content_base}/2/files/upload",
            data=data,
            headers={
                "Authorization": f"Bearer {acc.access_token}",
                "Dropbox-API-Arg": api_arg,
                "Content-Type": "application/octet-stream",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            _ = resp.read()
        on_chunk(len(data))
        return

    # Chunked upload session for large 4K videos (>64MB)
    chunk_size = 8 * 1024 * 1024
    offset = 0
    session_id = ""
    with local_path.open("rb") as f:
        while offset < size:
            if cancel_check and cancel_check():
                raise InterruptedError("Đã hủy đẩy file lên Dropbox.")
            chunk = f.read(chunk_size)
            is_last = (offset + len(chunk)) >= size
            if offset == 0:
                req = urllib.request.Request(
                    f"{content_base}/2/files/upload_session/start",
                    data=chunk,
                    headers={
                        "Authorization": f"Bearer {acc.access_token}",
                        "Dropbox-API-Arg": json.dumps({"close": False}),
                        "Content-Type": "application/octet-stream",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    session_id = str(json.loads(resp.read().decode("utf-8"))["session_id"])
            elif is_last:
                api_arg = json.dumps({
                    "cursor": {"session_id": session_id, "offset": offset},
                    "commit": {"path": remote_path, "mode": "overwrite", "autorename": False, "mute": True},
                })
                req = urllib.request.Request(
                    f"{content_base}/2/files/upload_session/finish",
                    data=chunk,
                    headers={
                        "Authorization": f"Bearer {acc.access_token}",
                        "Dropbox-API-Arg": api_arg,
                        "Content-Type": "application/octet-stream",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    _ = resp.read()
            else:
                api_arg = json.dumps({"cursor": {"session_id": session_id, "offset": offset}, "close": False})
                req = urllib.request.Request(
                    f"{content_base}/2/files/upload_session/append_v2",
                    data=chunk,
                    headers={
                        "Authorization": f"Bearer {acc.access_token}",
                        "Dropbox-API-Arg": api_arg,
                        "Content-Type": "application/octet-stream",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    _ = resp.read()
            offset += len(chunk)
            on_chunk(len(chunk))


def _upload_file_onedrive(
    acc: CloudAccountConfig,
    local_path: Path,
    remote_rel_path: str,
    on_chunk: Callable[[int], None],
    cancel_check: Optional[CancelCheck] = None,
) -> None:
    base = (acc.api_base_override.rstrip("/") if acc.api_base_override else "https://graph.microsoft.com")
    encoded_path = urllib.parse.quote(remote_rel_path.lstrip("/"), safe="/")
    size = local_path.stat().st_size

    if size <= 4 * 1024 * 1024:
        data = local_path.read_bytes()
        req = urllib.request.Request(
            f"{base}/v1.0/me/drive/root:/{encoded_path}:/content",
            data=data,
            headers={"Authorization": f"Bearer {acc.access_token}", "Content-Type": "application/octet-stream"},
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            _ = resp.read()
        on_chunk(len(data))
        return

    sess = _http_json(
        f"{base}/v1.0/me/drive/root:/{encoded_path}:/createUploadSession",
        acc,
        method="POST",
        body=json.dumps({"item": {"@microsoft.graph.conflictBehavior": "replace"}}).encode("utf-8"),
        extra_headers={"Content-Type": "application/json"},
    )
    upload_url = str(sess["uploadUrl"])
    chunk_size = 8 * 1024 * 1024
    offset = 0
    with local_path.open("rb") as f:
        while offset < size:
            if cancel_check and cancel_check():
                raise InterruptedError("Đã hủy đẩy file lên OneDrive.")
            chunk = f.read(chunk_size)
            end = offset + len(chunk) - 1
            req = urllib.request.Request(
                upload_url,
                data=chunk,
                headers={"Content-Length": str(len(chunk)), "Content-Range": f"bytes {offset}-{end}/{size}"},
                method="PUT",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                _ = resp.read()
            offset += len(chunk)
            on_chunk(len(chunk))


def _copy_file_sync_folder(
    local_path: Path,
    dest_file: Path,
    on_chunk: Callable[[int], None],
    cancel_check: Optional[CancelCheck] = None,
) -> None:
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_file.with_name(dest_file.name + ".part")
    chunk_size = 4 * 1024 * 1024
    try:
        with local_path.open("rb") as src, tmp.open("wb") as dst:
            while True:
                if cancel_check and cancel_check():
                    raise InterruptedError("Đã hủy sao chép lên thư mục đồng bộ.")
                buf = src.read(chunk_size)
                if not buf:
                    break
                dst.write(buf)
                on_chunk(len(buf))
        tmp.replace(dest_file)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


# ==================== HIGH-LEVEL PROJECT & DATA UPLOADER ====================

def estimate_project_upload_bytes(
    snapshots: Sequence[ProjectSnapshot],
    pm: ProjectManager,
    upload_mode: str = "metadata_only",  # metadata_only | picked_and_metadata | full_project
) -> Tuple[int, int]:
    """Return `(estimated_total_bytes, file_count)` for pre-flight quota validation."""
    total_b = 0
    count = 0
    for snap in snapshots:
        pf = pm.project_snapshot_file(snap.summary.project_id)
        total_b += (pf.stat().st_size if pf.exists() else 50_000) + 120_000  # snapshot + XML/CSV/MD/History
        count += 5
        if upload_mode in ("picked_and_metadata", "full_project"):
            clips = pm.restore_clips_from_snapshot(snap)
            seq_set = set(snap.sequence_paths)
            for c in clips:
                if upload_mode == "full_project" or c.decision == ClipDecision.PICKED or str(c.file_path) in seq_set:
                    if c.file_path.exists():
                        total_b += c.file_path.stat().st_size
                        count += 1
    return total_b, count


def upload_projects_to_cloud(
    acc: CloudAccountConfig,
    snapshots: Sequence[ProjectSnapshot],
    pm: ProjectManager,
    upload_mode: str = "metadata_only",  # metadata_only | picked_and_metadata | full_project
    progress_cb: Optional[ProgressCB] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> Tuple[bool, str, int]:
    """
    Upload 1 or ALL v-Lap projects (project snapshot, action history, XML/CSV/Feedback sheets,
    and optionally Picked/All Source Video files) to the configured cloud storage provider!
    Returns `(ok, summary_message, uploaded_file_count)`.
    """
    if not snapshots:
        return False, "Chưa có dự án nào để đẩy lên đám mây.", 0

    root_folder = _safe_remote_name(acc.remote_root_folder or "v-Lap_Projects")
    done_bytes = 0
    uploaded_files = 0
    errors: List[str] = []

    with tempfile.TemporaryDirectory(prefix="vlap_cloud_stage_") as stage_tmp:
        stage_root = Path(stage_tmp)
        upload_plan: List[Tuple[ProjectSnapshot, str, Path, str]] = []  # (snap, proj_folder, local_file, rel_subpath)

        for snap in snapshots:
            proj_folder = _safe_remote_name(f"{snap.summary.name}_{snap.summary.project_id[:6]}")
            p_stage = stage_root / proj_folder
            p_stage.mkdir(parents=True, exist_ok=True)

            # 1. Always include complete Project Data bundle (JSON snapshot + XML + Feedback MD + CSV + Action History CSV)
            snap_file = p_stage / "vLap_Project_Snapshot.json"
            snap_file.write_text(json.dumps(snap.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            upload_plan.append((snap, proj_folder, snap_file, f"Project_Data/{snap_file.name}"))

            hist_csv = p_stage / "Action_History.csv"
            pm.export_action_history_csv(snap.action_history, hist_csv)
            upload_plan.append((snap, proj_folder, hist_csv, f"Project_Data/{hist_csv.name}"))

            clips = pm.restore_clips_from_snapshot(snap)
            if clips:
                rep_csv = p_stage / "Clips_Report.csv"
                export_csv_report(clips, rep_csv)
                upload_plan.append((snap, proj_folder, rep_csv, f"Project_Data/{rep_csv.name}"))

                fb_md = p_stage / "Notes_and_Feedback.md"
                export_feedback_report(clips, fb_md)
                upload_plan.append((snap, proj_folder, fb_md, f"Project_Data/{fb_md.name}"))

                picked = [c for c in clips if c.decision == ClipDecision.PICKED]
                xml_targets = picked if picked else clips
                xml_p = p_stage / "Premiere_Resolve_Selects.xml"
                export_fcp7_xml(xml_targets, xml_p, seq_name=proj_folder)
                upload_plan.append((snap, proj_folder, xml_p, f"Project_Data/{xml_p.name}"))

                # 2. Optional Video Files (Picked/Timeline or Full Source Archive)
                if upload_mode in ("picked_and_metadata", "full_project"):
                    seq_set = set(snap.sequence_paths)
                    for c in clips:
                        if upload_mode == "full_project" or c.decision == ClipDecision.PICKED or str(c.file_path) in seq_set:
                            if c.file_path.exists():
                                sub = "Picked_Videos" if upload_mode == "picked_and_metadata" else "Source_Videos"
                                upload_plan.append((snap, proj_folder, c.file_path, f"{sub}/{c.filename}"))

        total_bytes = sum(lp.stat().st_size for _, _, lp, _ in upload_plan if lp.exists())
        total_files = len(upload_plan)

        # Prepare provider root folder once if Google Drive
        gdrive_folder_cache: Dict[str, str] = {}
        if acc.provider == "google_drive":
            gdrive_folder_cache[""] = _gdrive_ensure_folder(acc, root_folder, None)

        synced_projects: set[str] = set()

        try:
            for idx, (snap, proj_folder, local_file, rel_sub) in enumerate(upload_plan, start=1):
                if cancel_check and cancel_check():
                    raise InterruptedError("Người dùng đã hủy đồng bộ lên đám mây.")

                def _on_chunk(n: int) -> None:
                    nonlocal done_bytes
                    done_bytes += n
                    if progress_cb:
                        progress_cb(
                            done_bytes,
                            max(total_bytes, 1),
                            f"[{idx}/{total_files}] {proj_folder}/{rel_sub} ({format_bytes(done_bytes)} / {format_bytes(total_bytes)})",
                        )

                if progress_cb:
                    progress_cb(done_bytes, max(total_bytes, 1), f"Đang đẩy ({idx}/{total_files}): {local_file.name}...")

                try:
                    if acc.provider == "sync_folder":
                        dest_f = Path(acc.local_sync_path) / root_folder / proj_folder / rel_sub
                        _copy_file_sync_folder(local_file, dest_f, _on_chunk, cancel_check)
                    elif acc.provider == "google_drive":
                        sub_dir = str(Path(rel_sub).parent).replace("\\", "/")
                        folder_key = f"{proj_folder}/{sub_dir}"
                        if folder_key not in gdrive_folder_cache:
                            if proj_folder not in gdrive_folder_cache:
                                gdrive_folder_cache[proj_folder] = _gdrive_ensure_folder(
                                    acc, proj_folder, gdrive_folder_cache[""]
                                )
                            gdrive_folder_cache[folder_key] = _gdrive_ensure_folder(
                                acc, sub_dir, gdrive_folder_cache[proj_folder]
                            )
                        _upload_file_gdrive(acc, local_file, gdrive_folder_cache[folder_key], _on_chunk, cancel_check)
                    elif acc.provider == "dropbox":
                        rpath = f"/{root_folder}/{proj_folder}/{rel_sub}"
                        _upload_file_dropbox(acc, local_file, rpath, _on_chunk, cancel_check)
                    elif acc.provider == "onedrive":
                        rpath = f"{root_folder}/{proj_folder}/{rel_sub}"
                        _upload_file_onedrive(acc, local_file, rpath, _on_chunk, cancel_check)
                    else:
                        raise RuntimeError(f"Nhà cung cấp không hỗ trợ: {acc.provider}")

                    uploaded_files += 1
                    synced_projects.add(snap.summary.project_id)
                except InterruptedError:
                    raise
                except Exception as exc:
                    errors.append(f"{local_file.name}: {exc}")
        except InterruptedError as exc:
            return False, str(exc), uploaded_files

        for pid in synced_projects:
            pm.mark_cloud_synced(pid, acc.label or acc.provider, f"{root_folder}/")

    if errors and uploaded_files == 0:
        return False, "Không thể đẩy file lên kho lưu trữ:\n" + "\n".join(errors[:5]), 0
    msg = (
        f"Đã đẩy thành công {uploaded_files}/{total_files} file ({format_bytes(done_bytes)}) "
        f"của {len(synced_projects)} dự án lên {acc.label} ({PROVIDER_LABELS.get(acc.provider, acc.provider)})!"
    )
    if errors:
        msg += f"\n\nLỗi ({len(errors)}): " + "; ".join(errors[:3])
    return True, msg, uploaded_files
