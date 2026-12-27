"""Interactive In-App Auto-Update Dialog (GitHub Releases Check, Download & 1-Click Install)."""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from core.models import VideoCullSettings
from core.updater import (
    UpdateInfo,
    check_for_updates,
    download_update_bundle,
    launch_installer_for_upgrade,
    normalize_github_repo,
)
from core.version import APP_SHORT_TITLE, APP_VERSION


class UpdateCheckWorker(QThread):
    finished_check = Signal(object)  # UpdateInfo

    def __init__(self, github_repo: str, api_url_override: Optional[str] = None) -> None:
        super().__init__()
        self.github_repo = github_repo
        self.api_url_override = api_url_override

    def run(self) -> None:
        info = check_for_updates(self.github_repo, current_version=APP_VERSION, api_url_override=self.api_url_override)
        self.finished_check.emit(info)


class UpdateDownloadWorker(QThread):
    progress = Signal(int, int, str)  # (pct_0_100, 100, msg)
    finished_download = Signal(bool, str, object)  # (ok, msg, Optional[Path])

    def __init__(self, info: UpdateInfo) -> None:
        super().__init__()
        self.info = info
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        def _cb(done_b: int, tot_b: int, msg: str) -> None:
            pct = int(min(100, round((done_b / max(1, tot_b)) * 100)))
            self.progress.emit(pct, 100, msg)

        ok, msg, local_exe = download_update_bundle(
            self.info, progress_cb=_cb, cancel_check=lambda: self._cancel
        )
        self.finished_download.emit(ok, msg, local_exe)


class UpdateDialog(QDialog):
    """Shows update status, GitHub release notes, live download progress & 1-click installer launch."""

    def __init__(
        self,
        settings: VideoCullSettings,
        initial_info: Optional[UpdateInfo] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.update_info: Optional[UpdateInfo] = initial_info
        self.downloaded_installer: Optional[Path] = None
        self._check_worker: Optional[UpdateCheckWorker] = None
        self._dl_worker: Optional[UpdateDownloadWorker] = None

        self.setWindowTitle(f"🔄 Kiểm tra & Cập nhật — {APP_SHORT_TITLE}")
        self.setMinimumSize(560, 470)
        self._build_ui()

        if initial_info is not None:
            self._apply_update_info(initial_info)
        elif normalize_github_repo(settings.github_repo):
            self._start_check()
        else:
            self.lbl_status.setText(
                f"Phiên bản hiện tại: v{APP_VERSION}\n"
                "Nhập địa chỉ kho GitHub (VD: username/v-Lap) để kiểm tra & tự động cập nhật khi có bản mới."
            )

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        # Header Status Card
        card = QFrame()
        card.setStyleSheet("background:#11141B; border:1px solid #2B3140; border-radius:8px;")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(4)

        lbl_ver = QLabel(f"🎬 {APP_SHORT_TITLE}  (v{APP_VERSION})")
        lbl_ver.setStyleSheet("font-size:14px; font-weight:700; color:#F9FAFB;")
        c_lay.addWidget(lbl_ver)

        self.lbl_status = QLabel("Sẵn sàng kiểm tra cập nhật từ GitHub Releases...")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color:#93C5FD; font-size:12px;")
        c_lay.addWidget(self.lbl_status)
        lay.addWidget(card)

        # GitHub Repo Config Row
        repo_row = QHBoxLayout()
        repo_row.setSpacing(6)
        lbl_r = QLabel("GitHub Repo:")
        lbl_r.setStyleSheet("color:#D1D5DB; font-weight:600;")
        self.ed_repo = QLineEdit(self.settings.github_repo)
        self.ed_repo.setPlaceholderText("VD: username/v-Lap hoặc https://github.com/username/v-Lap")
        self.btn_check = QPushButton("🔍 Kiểm tra ngay")
        self.btn_check.setObjectName("PrimaryBtn")
        self.btn_check.clicked.connect(self._on_manual_check)
        repo_row.addWidget(lbl_r)
        repo_row.addWidget(self.ed_repo, 1)
        repo_row.addWidget(self.btn_check)
        lay.addLayout(repo_row)

        self.chk_auto = QCheckBox("Tự động kiểm tra cập nhật mỗi khi mở ứng dụng (chạy nền không làm chậm app)")
        self.chk_auto.setChecked(self.settings.auto_check_updates)
        self.chk_auto.stateChanged.connect(self._save_repo_prefs)
        lay.addWidget(self.chk_auto)

        # Release Notes Box
        lbl_notes = QLabel("Nội dung cập nhật (Release Notes):")
        lbl_notes.setStyleSheet("color:#9CA3AF; font-size:11px; font-weight:700;")
        lay.addWidget(lbl_notes)

        self.txt_notes = QPlainTextEdit()
        self.txt_notes.setReadOnly(True)
        self.txt_notes.setPlaceholderText("Ghi chú tính năng mới của bản cập nhật sẽ hiện tại đây...")
        self.txt_notes.setStyleSheet(
            "background:#0B0D12; border:1px solid #262C3A; border-radius:6px; padding:8px; color:#E5E7EB; font-size:12px;"
        )
        lay.addWidget(self.txt_notes, 1)

        # Download Progress
        self.prog_bar = QProgressBar()
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setValue(0)
        self.prog_bar.setVisible(False)
        lay.addWidget(self.prog_bar)

        self.lbl_dl = QLabel("")
        self.lbl_dl.setStyleSheet("color:#34D399; font-size:11px;")
        self.lbl_dl.setVisible(False)
        lay.addWidget(self.lbl_dl)

        # Action Buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        self.btn_skip = QPushButton("Bỏ qua bản này")
        self.btn_skip.setVisible(False)
        self.btn_skip.clicked.connect(self._skip_this_version)

        self.btn_open_web = QPushButton("🌐 Mở GitHub Release")
        self.btn_open_web.setVisible(False)
        self.btn_open_web.clicked.connect(self._open_release_page)

        self.btn_download = QPushButton("⬇ Tải về bản mới")
        self.btn_download.setObjectName("SuccessBtn")
        self.btn_download.setVisible(False)
        self.btn_download.clicked.connect(self._start_download)

        self.btn_install = QPushButton("🚀 Cài đặt bản mới ngay")
        self.btn_install.setStyleSheet("background:#059669; border:1px solid #10B981; color:#FFFFFF; font-weight:700; padding:6px 14px;")
        self.btn_install.setVisible(False)
        self.btn_install.clicked.connect(self._install_downloaded)

        self.btn_close = QPushButton("Đóng")
        self.btn_close.clicked.connect(self._on_close)

        btn_row.addWidget(self.btn_skip)
        btn_row.addWidget(self.btn_open_web)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_download)
        btn_row.addWidget(self.btn_install)
        btn_row.addWidget(self.btn_close)
        lay.addLayout(btn_row)

    def _save_repo_prefs(self) -> None:
        norm = normalize_github_repo(self.ed_repo.text())
        if norm:
            self.settings.github_repo = norm
        elif not self.ed_repo.text().strip():
            self.settings.github_repo = ""
        self.settings.auto_check_updates = self.chk_auto.isChecked()
        self.settings.save()

    def _on_manual_check(self) -> None:
        self._save_repo_prefs()
        self._start_check()

    def _start_check(self) -> None:
        repo = normalize_github_repo(self.ed_repo.text() or self.settings.github_repo)
        self.btn_check.setEnabled(False)
        self.lbl_status.setText("⏳ Đang kết nối GitHub Releases để kiểm tra phiên bản mới...")
        self.lbl_status.setStyleSheet("color:#93C5FD; font-size:12px;")

        self._check_worker = UpdateCheckWorker(repo)
        self._check_worker.finished_check.connect(self._on_check_finished)
        self._check_worker.start()

    def _on_check_finished(self, info: UpdateInfo) -> None:
        self.btn_check.setEnabled(True)
        self._apply_update_info(info)

    def _apply_update_info(self, info: UpdateInfo) -> None:
        self.update_info = info
        self.btn_download.setVisible(False)
        self.btn_install.setVisible(False)
        self.btn_skip.setVisible(False)
        self.btn_open_web.setVisible(bool(info.html_url))

        if info.error:
            self.lbl_status.setText(f"⚠ {info.error}")
            self.lbl_status.setStyleSheet("color:#FBBF24; font-size:12px;")
            return

        if info.has_update:
            mb = info.total_download_bytes / (1024 * 1024)
            sz_txt = f" ({mb:.1f} MB)" if mb > 0 else ""
            date_txt = f" · Ngày phát hành: {info.published_at}" if info.published_at else ""
            self.lbl_status.setText(
                f"🎉 ĐÃ CÓ PHIÊN BẢN MỚI: v{info.latest_version} (hiện tại: v{info.current_version}){date_txt}{sz_txt}"
            )
            self.lbl_status.setStyleSheet("color:#34D399; font-size:13px; font-weight:700;")
            self.txt_notes.setPlainText(f"{info.release_name}\n{'=' * 42}\n{info.release_notes}")
            self.btn_skip.setVisible(True)
            if info.installer_asset is not None:
                n_files = len(info.all_download_assets)
                tag = f" ({n_files} gói)" if n_files > 1 else ""
                self.btn_download.setText(f"⬇ Tải về v{info.latest_version}{tag}")
                self.btn_download.setVisible(True)
            else:
                self.lbl_dl.setText("ℹ Bản phát hành này chưa đính kèm file .exe — bạn có thể mở trang GitHub để tải mã nguồn.")
                self.lbl_dl.setVisible(True)
        else:
            self.lbl_status.setText(f"✅ Bạn đang dùng phiên bản mới nhất (v{info.current_version}).")
            self.lbl_status.setStyleSheet("color:#34D399; font-size:12px; font-weight:600;")
            if info.release_notes:
                self.txt_notes.setPlainText(f"{info.release_name} (v{info.latest_version})\n{'=' * 42}\n{info.release_notes}")

    def _start_download(self) -> None:
        if not self.update_info or not self.update_info.installer_asset:
            return
        self.btn_download.setEnabled(False)
        self.btn_check.setEnabled(False)
        self.btn_skip.setEnabled(False)
        self.prog_bar.setVisible(True)
        self.prog_bar.setValue(0)
        self.lbl_dl.setVisible(True)
        self.lbl_dl.setText("⏳ Đang bắt đầu tải bộ cài đặt từ GitHub...")
        self.btn_close.setText("Hủy tải")

        self._dl_worker = UpdateDownloadWorker(self.update_info)
        self._dl_worker.progress.connect(self._on_dl_progress)
        self._dl_worker.finished_download.connect(self._on_dl_finished)
        self._dl_worker.start()

    def _on_dl_progress(self, val: int, max_v: int, msg: str) -> None:
        self.prog_bar.setRange(0, max_v)
        self.prog_bar.setValue(val)
        self.lbl_dl.setText(msg)

    def _on_dl_finished(self, ok: bool, msg: str, local_exe: Optional[Path]) -> None:
        self.btn_check.setEnabled(True)
        self.btn_close.setText("Đóng")
        if ok and local_exe is not None:
            self.downloaded_installer = local_exe
            self.prog_bar.setValue(100)
            self.lbl_dl.setText(f"✅ {msg}\nĐường dẫn: {local_exe}")
            self.btn_download.setVisible(False)
            self.btn_install.setVisible(True)
            ans = QMessageBox.question(
                self,
                "Đã tải xong bản cập nhật!",
                f"Đã tải xong bộ cài đặt phiên bản mới v{self.update_info.latest_version}.\n\n"
                "Bạn có muốn đóng ứng dụng và chạy trình cài đặt bản mới ngay bây giờ không?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if ans == QMessageBox.Yes:
                self._install_downloaded()
        else:
            self.btn_download.setEnabled(True)
            self.btn_skip.setEnabled(True)
            self.lbl_dl.setText(f"⚠ {msg}")
            QMessageBox.warning(self, "Tải cập nhật chưa hoàn tất", msg)

    def _install_downloaded(self) -> None:
        if not self.downloaded_installer or not self.downloaded_installer.exists():
            return
        ok, msg = launch_installer_for_upgrade(self.downloaded_installer)
        if not ok:
            QMessageBox.critical(self, "Lỗi mở bộ cài đặt", msg)
            return
        self.accept()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def _skip_this_version(self) -> None:
        if self.update_info:
            self.settings.skipped_update_version = self.update_info.latest_version
            self.settings.save()
        self.reject()

    def _open_release_page(self) -> None:
        if self.update_info and self.update_info.html_url:
            webbrowser.open(self.update_info.html_url)

    def _on_close(self) -> None:
        if self._dl_worker and self._dl_worker.isRunning():
            self._dl_worker.cancel()
            return
        self.reject()
