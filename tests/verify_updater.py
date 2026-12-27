"""End-to-End Verification for GitHub Releases Auto-Updater & UpdateDialog UI.

Spins up a local loopback HTTP server mocking GitHub Releases API + multi-slice Inno Setup
(.exe + -1.bin + .sha256) download to verify:
1. Repo normalization & semantic version comparison
2. Update detection (newer version -> has_update=True; same/older -> has_update=False)
3. Multi-slice bundle download (.exe + companion .bin) with progress callbacks & SHA-256 verification
4. Corrupted SHA-256 rejection (security integrity check!)
5. Headless Qt6 UpdateDialog UI state (update banner, release notes, download button visibility)
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import socketserver
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import VideoCullSettings
from core.updater import (
    check_for_updates,
    download_update_bundle,
    is_newer_version,
    normalize_github_repo,
    parse_version,
)


def main() -> None:
    print("1) Checking repo normalization & semantic version comparison...")
    assert normalize_github_repo("https://github.com/myuser/v-Lap.git") == "myuser/v-Lap"
    assert normalize_github_repo("myuser/v-Lap/") == "myuser/v-Lap"
    assert parse_version("v1.2.0") == (1, 2, 0)
    assert parse_version("V1.10.3") == (1, 10, 3)
    assert is_newer_version("v1.2.0", "1.1.0") is True
    assert is_newer_version("v1.1.0", "1.1.0") is False
    assert is_newer_version("v1.0.9", "1.1.0") is False

    print("2) Spinning up mock GitHub Releases HTTP server with Setup .exe + .bin slice + .sha256...")
    exe_bytes = b"MZ_FAKE_VLAP_SETUP_EXE_PAYLOAD_" + (b"A" * 65536)
    bin_bytes = b"INNO_SLICE_1_DATA_" + (b"B" * 65536)
    sha_exe = hashlib.sha256(exe_bytes).hexdigest()
    sha_bin = hashlib.sha256(bin_bytes).hexdigest()
    manifest_good = f"{sha_exe}  v-Lap_V1.2_Setup_Windows_x64.exe\n{sha_bin}  v-Lap_V1.2_Setup_Windows_x64-1.bin\n".encode("utf-8")
    manifest_bad = f"{'0'*64}  v-Lap_V1.2_Setup_Windows_x64.exe\n".encode("utf-8")

    state = {"corrupt_sha": False}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            return

        def do_GET(self):
            base = f"http://127.0.0.1:{self.server.server_address[1]}"
            if self.path == "/releases/latest":
                body = json.dumps({
                    "tag_name": "v1.2.0",
                    "name": "v-Lap V1.2.0 — Auto-Update Release",
                    "body": "- Tính năng mới A\n- Cải thiện tốc độ GPU CUDA",
                    "published_at": "2026-12-28T10:00:00Z",
                    "html_url": "https://github.com/example/v-Lap/releases/tag/v1.2.0",
                    "assets": [
                        {
                            "name": "v-Lap_V1.2_Setup_Windows_x64.exe",
                            "browser_download_url": f"{base}/dl/setup.exe",
                            "size": len(exe_bytes),
                        },
                        {
                            "name": "v-Lap_V1.2_Setup_Windows_x64-1.bin",
                            "browser_download_url": f"{base}/dl/setup-1.bin",
                            "size": len(bin_bytes),
                        },
                        {
                            "name": "v-Lap_V1.2_Setup_Windows_x64.sha256",
                            "browser_download_url": f"{base}/dl/checksum.sha256",
                            "size": len(manifest_good),
                        },
                    ],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/dl/setup.exe":
                self.send_response(200)
                self.send_header("Content-Length", str(len(exe_bytes)))
                self.end_headers()
                self.wfile.write(exe_bytes)
            elif self.path == "/dl/setup-1.bin":
                self.send_response(200)
                self.send_header("Content-Length", str(len(bin_bytes)))
                self.end_headers()
                self.wfile.write(bin_bytes)
            elif self.path == "/dl/checksum.sha256":
                payload = manifest_bad if state["corrupt_sha"] else manifest_good
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

    httpd = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()

    try:
        api_url = f"http://127.0.0.1:{port}/releases/latest"
        info = check_for_updates("example/v-Lap", current_version="1.1.0", api_url_override=api_url)
        assert not info.error, info.error
        assert info.has_update is True and info.latest_version == "1.2.0"
        assert info.installer_asset is not None and info.installer_asset.name.endswith(".exe")
        assert len(info.companion_assets) == 1 and info.companion_assets[0].name.endswith("-1.bin")
        assert info.checksum_asset is not None

        # Already up-to-date check
        info_same = check_for_updates("example/v-Lap", current_version="1.2.0", api_url_override=api_url)
        assert info_same.has_update is False

        print("3) Testing multi-slice download & SHA-256 verification...")
        with tempfile.TemporaryDirectory(prefix="vlap_upd_test_") as tmp:
            prog_events = []
            ok, msg, local_exe = download_update_bundle(
                info,
                dest_dir=Path(tmp),
                progress_cb=lambda d, t, m: prog_events.append((d, t, m)),
            )
            assert ok and local_exe and local_exe.exists(), msg
            assert (Path(tmp) / "v-Lap_V1.2_Setup_Windows_x64-1.bin").exists()
            assert len(prog_events) >= 2
            print(f"   Downloaded & SHA-256 verified: {local_exe.name} + companion .bin slice!")

        print("4) Testing corrupted SHA-256 rejection...")
        state["corrupt_sha"] = True
        with tempfile.TemporaryDirectory(prefix="vlap_upd_bad_") as tmp_bad:
            ok_b, msg_b, exe_b = download_update_bundle(info, dest_dir=Path(tmp_bad))
            assert ok_b is False and exe_b is None and "SHA-256" in msg_b, f"Expected SHA-256 failure, got: {ok_b} {msg_b}"
            print(f"   Corrupt payload rejected safely: {msg_b}")

        print("5) Headless Qt6 UI test: UpdateDialog with detected v1.2.0 release...")
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from ui.update_dialog import UpdateDialog

        app = QApplication.instance() or QApplication([])
        settings = VideoCullSettings(github_repo="example/v-Lap")
        dlg = UpdateDialog(settings, initial_info=info)
        assert "1.2.0" in dlg.lbl_status.text()
        assert not dlg.btn_download.isHidden()
        assert "2 gói" in dlg.btn_download.text()
        assert "Tính năng mới A" in dlg.txt_notes.toPlainText()
        dlg.close()
        app.processEvents()
    finally:
        httpd.shutdown()
        httpd.server_close()

    print("\nALL GITHUB AUTO-UPDATER & SHA-256 INTEGRITY TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
