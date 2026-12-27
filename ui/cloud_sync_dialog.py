"""Cloud Storage Backup, Account Connection (Google Drive / Dropbox / OneDrive / Desktop Sync)
& Live Detailed Storage Quota Dashboard Dialog for v-Lap.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from PySide6.QtCore import QRect, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.cloud_storage import (
    PROVIDER_LABELS,
    CloudAccountConfig,
    CloudAccountStore,
    CloudQuota,
    detect_local_cloud_sync_folders,
    estimate_project_upload_bytes,
    fetch_cloud_quota,
    format_bytes,
    run_oauth2_pkce_login,
    upload_projects_to_cloud,
)
from core.project_manager import ProjectManager, ProjectSnapshot


class CloudQuotaBarWidget(QWidget):
    """Crisp visual storage capacity bar displaying Used %, Trash %, Projected Upload %, and Free %."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(32)
        self._quota: Optional[CloudQuota] = None
        self._projected_add_bytes: int = 0

    def set_quota(self, quota: Optional[CloudQuota], projected_add_bytes: int = 0) -> None:
        self._quota = quota
        self._projected_add_bytes = max(0, int(projected_add_bytes))
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect().adjusted(1, 2, -1, -2)

        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1F2430"))
        p.drawRoundedRect(r, 7, 7)

        if self._quota is None or self._quota.error:
            p.setPen(QColor("#9CA3AF"))
            p.setFont(QFont("Segoe UI", 9))
            p.drawText(r, Qt.AlignCenter, "Chọn hoặc kết nối tài khoản đám mây để xem dung lượng chi tiết")
            return

        q = self._quota
        if q.is_unlimited or q.total_bytes <= 0:
            p.setBrush(QColor("#065F46"))
            p.drawRoundedRect(r, 7, 7)
            p.setPen(QColor("#ECFDF5"))
            p.setFont(QFont("Segoe UI", 9, QFont.Bold))
            p.drawText(r, Qt.AlignCenter, f"Không giới hạn dung lượng · Đã dùng {format_bytes(q.used_bytes)}")
            return

        w = r.width()
        used_ratio = min(1.0, q.used_bytes / float(q.total_bytes))
        add_ratio = min(1.0 - used_ratio, self._projected_add_bytes / float(q.total_bytes))

        # Color shifts from Blue -> Amber (>75% used) -> Red (>90% used)
        used_col = QColor("#EF4444") if used_ratio >= 0.90 else (QColor("#F59E0B") if used_ratio >= 0.75 else QColor("#3B82F6"))

        used_w = int(round(w * used_ratio))
        if used_w > 0:
            p.setBrush(used_col)
            p.drawRoundedRect(QRect(r.left(), r.top(), used_w, r.height()), 7, 7)

        add_w = int(round(w * add_ratio))
        if add_w > 0:
            p.setBrush(QColor("#8B5CF6"))
            p.drawRect(QRect(r.left() + used_w, r.top(), add_w, r.height()))

        # Centered bold readout overlay
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        p.setPen(QColor("#FFFFFF"))
        txt = f"Đã dùng: {q.used_percent:.1f}% ({format_bytes(q.used_bytes)})  |  Còn trống: {q.free_percent:.1f}% ({format_bytes(q.free_bytes)})"
        p.drawText(r, Qt.AlignCenter, txt)


class _QuotaWorker(QThread):
    done = Signal(object)  # CloudQuota

    def __init__(self, acc: CloudAccountConfig) -> None:
        super().__init__()
        self.acc = acc

    def run(self) -> None:
        self.done.emit(fetch_cloud_quota(self.acc))


class _OAuthWorker(QThread):
    done = Signal(bool, str, str, str)

    def __init__(self, provider: str, client_id: str, client_secret: str) -> None:
        super().__init__()
        self.provider = provider
        self.client_id = client_id
        self.client_secret = client_secret

    def run(self) -> None:
        ok, msg, at, rt = run_oauth2_pkce_login(self.provider, self.client_id, self.client_secret)
        self.done.emit(ok, msg, at, rt)


class _CloudUploadWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(bool, str, int)

    def __init__(
        self,
        acc: CloudAccountConfig,
        snapshots: List[ProjectSnapshot],
        pm: ProjectManager,
        upload_mode: str,
    ) -> None:
        super().__init__()
        self.acc = acc
        self.snapshots = snapshots
        self.pm = pm
        self.upload_mode = upload_mode
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        def _cb(done_b: int, tot_b: int, msg: str) -> None:
            pct = int(min(100, round((done_b / max(1, tot_b)) * 100)))
            self.progress.emit(pct, 100, msg)

        ok, msg, cnt = upload_projects_to_cloud(
            self.acc,
            self.snapshots,
            self.pm,
            upload_mode=self.upload_mode,
            progress_cb=_cb,
            cancel_check=lambda: self._cancel,
        )
        self.done.emit(ok, msg, cnt)


class CloudSyncDialog(QDialog):
    """Cloud Account Manager, Detailed Live Storage Quota Dashboard & Project Cloud Backup Center."""

    cloud_synced = Signal(str, str)  # (provider_label, summary_msg)

    def __init__(
        self,
        pm: ProjectManager,
        store: Optional[CloudAccountStore] = None,
        selected_project_ids: Optional[Sequence[str]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.pm = pm
        self.store = store or CloudAccountStore()
        self.selected_project_ids: List[str] = list(selected_project_ids or [])
        self._accounts: List[CloudAccountConfig] = []
        self._current_account: Optional[CloudAccountConfig] = None
        self._current_quota: Optional[CloudQuota] = None
        self._quota_worker: Optional[_QuotaWorker] = None
        self._retired_workers: List[QThread] = []
        self._oauth_worker: Optional[_OAuthWorker] = None
        self._upload_worker: Optional[_CloudUploadWorker] = None

        self.setWindowTitle("☁ Lưu trữ Đám mây (Google Drive · Dropbox · OneDrive) & Quản lý Dung lượng")
        self.resize(1120, 720)
        self._build_ui()
        self._reload_accounts()
        self._reload_project_checklist()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(12)

        # ==================== LEFT: CONNECTED CLOUD ACCOUNTS & API/OAUTH SETUP ====================
        left = QVBoxLayout()
        left.setSpacing(8)

        lbl_acc = QLabel("☁ TÀI KHOẢN / KHO LƯU TRỮ ĐÁM MÂY")
        lbl_acc.setObjectName("SectionTitle")
        left.addWidget(lbl_acc)

        self.list_acc = QListWidget()
        self.list_acc.setMaximumHeight(165)
        self.list_acc.currentRowChanged.connect(self._on_account_selected)
        left.addWidget(self.list_acc)

        acc_act = QHBoxLayout()
        btn_new = QPushButton("+ Thêm kho mới")
        btn_new.clicked.connect(self._new_account_form)
        btn_detect = QPushButton("🔍 Tự tìm Drive/Dropbox PC")
        btn_detect.setToolTip("Tự phát hiện thư mục Google Drive Desktop / Dropbox / OneDrive đã cài trên Windows")
        btn_detect.clicked.connect(self._auto_detect_desktop_clouds)
        btn_del = QPushButton("🗑 Xóa")
        btn_del.clicked.connect(self._delete_current_account)
        acc_act.addWidget(btn_new)
        acc_act.addWidget(btn_detect)
        acc_act.addWidget(btn_del)
        left.addLayout(acc_act)

        # Account Connection Form
        g_form = QGroupBox("Cấu hình Kết nối Tài khoản / API")
        fl = QFormLayout(g_form)
        fl.setSpacing(6)

        self.ed_label = QLineEdit()
        self.ed_label.setPlaceholderText("VD: Google Drive Studio 2TB / Dropbox Dự án")
        fl.addRow("Tên gợi nhớ:", self.ed_label)

        self.combo_provider = QComboBox()
        for k, v in PROVIDER_LABELS.items():
            self.combo_provider.addItem(v, k)
        self.combo_provider.currentIndexChanged.connect(self._on_provider_changed)
        fl.addRow("Nền tảng Cloud:", self.combo_provider)

        self.ed_remote_root = QLineEdit("v-Lap_Projects")
        fl.addRow("Thư mục gốc trên Cloud:", self.ed_remote_root)

        # Local Sync Folder row
        self.w_sync_row = QWidget()
        sr_lay = QHBoxLayout(self.w_sync_row)
        sr_lay.setContentsMargins(0, 0, 0, 0)
        self.ed_sync_path = QLineEdit()
        self.ed_sync_path.setPlaceholderText(r"VD: G:\My Drive hoặc C:\Users\...\Dropbox")
        btn_br_sync = QPushButton("Chọn...")
        btn_br_sync.clicked.connect(self._browse_sync_folder)
        sr_lay.addWidget(self.ed_sync_path, 1)
        sr_lay.addWidget(btn_br_sync)
        self.lbl_sync_row = QLabel("Thư mục Cloud PC:")
        fl.addRow(self.lbl_sync_row, self.w_sync_row)

        # API / OAuth2 Credentials rows
        self.ed_client_id = QLineEdit()
        self.ed_client_id.setPlaceholderText("Client ID / Dropbox App Key (để đăng nhập trình duyệt OAuth2)")
        self.lbl_cid = QLabel("Client ID / App Key:")
        fl.addRow(self.lbl_cid, self.ed_client_id)

        self.ed_client_secret = QLineEdit()
        self.ed_client_secret.setEchoMode(QLineEdit.Password)
        self.ed_client_secret.setPlaceholderText("Client Secret (tùy chọn với Google Drive; Dropbox PKCE để trống)")
        self.lbl_csec = QLabel("Client Secret:")
        fl.addRow(self.lbl_csec, self.ed_client_secret)

        self.btn_oauth_login = QPushButton("🌐 Đăng nhập Tài khoản bằng Trình duyệt (OAuth2)")
        self.btn_oauth_login.setStyleSheet("background:#0F766E; border:1px solid #14B8A6; color:#FFFFFF; font-weight:700;")
        self.btn_oauth_login.clicked.connect(self._start_oauth_login)
        fl.addRow("", self.btn_oauth_login)

        self.ed_token = QLineEdit()
        self.ed_token.setEchoMode(QLineEdit.Password)
        self.ed_token.setPlaceholderText("Hoặc dán trực tiếp API Access Token vào đây...")
        self.lbl_tok = QLabel("API Access Token:")
        fl.addRow(self.lbl_tok, self.ed_token)

        self.ed_refresh = QLineEdit()
        self.ed_refresh.setEchoMode(QLineEdit.Password)
        self.ed_refresh.setPlaceholderText("Refresh Token (tự động gia hạn khi hết hạn)")
        self.lbl_ref = QLabel("Refresh Token:")
        fl.addRow(self.lbl_ref, self.ed_refresh)

        save_row = QHBoxLayout()
        btn_save_acc = QPushButton("💾 Lưu & Kiểm tra Dung lượng")
        btn_save_acc.setObjectName("PrimaryBtn")
        btn_save_acc.clicked.connect(self._save_and_check_account)
        save_row.addWidget(btn_save_acc)
        fl.addRow("", save_row)

        left.addWidget(g_form)
        left.addStretch()

        left_wrap = QWidget()
        left_wrap.setLayout(left)
        left_wrap.setFixedWidth(445)
        root.addWidget(left_wrap)

        # ==================== RIGHT: LIVE QUOTA DASHBOARD + PROJECT UPLOAD CENTER ====================
        right = QVBoxLayout()
        right.setSpacing(10)

        # --- 1. Live Detailed Storage Quota Card ---
        q_card = QFrame()
        q_card.setStyleSheet("background:#11141B; border:1px solid #2B3140; border-radius:8px;")
        ql = QVBoxLayout(q_card)
        ql.setContentsMargins(14, 12, 14, 12)
        ql.setSpacing(8)

        q_head = QHBoxLayout()
        lbl_qt = QLabel("📊 DUNG LƯỢNG KHO LƯU TRỮ ĐÁM MÂY (CHI TIẾT)")
        lbl_qt.setStyleSheet("font-size:12px; font-weight:700; color:#F9FAFB; letter-spacing:0.5px;")
        self.btn_refresh_quota = QPushButton("↻ Cập nhật dung lượng")
        self.btn_refresh_quota.clicked.connect(self._refresh_current_quota)
        q_head.addWidget(lbl_qt)
        q_head.addStretch()
        q_head.addWidget(self.btn_refresh_quota)
        ql.addLayout(q_head)

        self.lbl_acc_identity = QLabel("Chưa kết nối tài khoản đám mây")
        self.lbl_acc_identity.setStyleSheet("color:#93C5FD; font-size:12px; font-weight:600;")
        ql.addWidget(self.lbl_acc_identity)

        self.quota_bar = CloudQuotaBarWidget()
        ql.addWidget(self.quota_bar)

        # 4 Crisp Numeric Readout Boxes (Total / Used / Remaining / After Upload)
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(8)
        self.lbl_m_total = self._make_metric_card("TỔNG DUNG LƯỢNG", "—", "#E5E7EB")
        self.lbl_m_used = self._make_metric_card("ĐÃ SỬ DỤNG", "—", "#60A5FA")
        self.lbl_m_free = self._make_metric_card("CÒN TRỐNG (%)", "—", "#34D399")
        self.lbl_m_after = self._make_metric_card("SAU KHI ĐẨY DỰ ÁN", "—", "#C084FC")
        for box in (self.lbl_m_total[0], self.lbl_m_used[0], self.lbl_m_free[0], self.lbl_m_after[0]):
            metrics_row.addWidget(box, 1)
        ql.addLayout(metrics_row)

        self.lbl_quota_extra = QLabel("")
        self.lbl_quota_extra.setWordWrap(True)
        self.lbl_quota_extra.setStyleSheet("color:#9CA3AF; font-size:11px;")
        ql.addWidget(self.lbl_quota_extra)
        right.addWidget(q_card)

        # --- 2. Project Upload Center ---
        u_box = QGroupBox("🚀 ĐẨY DỰ ÁN & DỮ LIỆU DỰ ÁN LÊN ĐÁM MÂY")
        ul = QVBoxLayout(u_box)
        ul.setSpacing(8)

        proj_top = QHBoxLayout()
        lbl_p = QLabel("Chọn các dự án cần đẩy lên kho lưu trữ:")
        lbl_p.setStyleSheet("font-weight:600; color:#E5E7EB;")
        btn_sel_all = QPushButton("Chọn tất cả dự án")
        btn_sel_all.setFixedHeight(24)
        btn_sel_all.clicked.connect(lambda: self._set_all_projects_checked(True))
        btn_sel_none = QPushButton("Bỏ chọn")
        btn_sel_none.setFixedHeight(24)
        btn_sel_none.clicked.connect(lambda: self._set_all_projects_checked(False))
        proj_top.addWidget(lbl_p)
        proj_top.addStretch()
        proj_top.addWidget(btn_sel_all)
        proj_top.addWidget(btn_sel_none)
        ul.addLayout(proj_top)

        self.list_projects = QListWidget()
        self.list_projects.itemChanged.connect(lambda _it: self._update_upload_estimate())
        ul.addWidget(self.list_projects, 1)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Gói dữ liệu đẩy lên:"))
        self.combo_upload_mode = QComboBox()
        self.combo_upload_mode.addItem(
            "📦 Chỉ Dữ liệu Dự án (Snapshot JSON, Sao, Ghi chú, Feedback, Trim, Timeline, Lịch sử, XML/CSV) — Siêu nhanh",
            "metadata_only",
        )
        self.combo_upload_mode.addItem(
            "🎬 Dữ liệu Dự án + Các Video Đã Chọn (✓ Picked & Timeline)",
            "picked_and_metadata",
        )
        self.combo_upload_mode.addItem(
            "💾 Toàn bộ Dự án (Dữ liệu + TẤT CẢ file Source Video gốc)",
            "full_project",
        )
        self.combo_upload_mode.currentIndexChanged.connect(self._update_upload_estimate)
        mode_row.addWidget(self.combo_upload_mode, 1)
        ul.addLayout(mode_row)

        self.lbl_est = QLabel("Ước tính dung lượng cần tải lên: —")
        self.lbl_est.setStyleSheet("color:#FBBF24; font-size:12px; font-weight:600;")
        ul.addWidget(self.lbl_est)

        self.prog_upload = QProgressBar()
        self.prog_upload.setRange(0, 100)
        self.prog_upload.setValue(0)
        self.prog_upload.setVisible(False)
        ul.addWidget(self.prog_upload)

        self.lbl_upload_status = QLabel("")
        self.lbl_upload_status.setStyleSheet("color:#34D399; font-size:11px;")
        ul.addWidget(self.lbl_upload_status)

        bot_row = QHBoxLayout()
        self.btn_upload = QPushButton("☁ Bắt đầu Đẩy Dự án lên Kho Lưu trữ")
        self.btn_upload.setObjectName("SuccessBtn")
        self.btn_upload.setFixedHeight(34)
        self.btn_upload.clicked.connect(self._start_upload)

        self.btn_close = QPushButton("Đóng")
        self.btn_close.setFixedHeight(34)
        self.btn_close.clicked.connect(self._on_close)

        bot_row.addWidget(self.btn_upload, 1)
        bot_row.addWidget(self.btn_close)
        ul.addLayout(bot_row)

        right.addWidget(u_box, 1)
        root.addLayout(right, 1)

        self._on_provider_changed()

    @staticmethod
    def _make_metric_card(title: str, value: str, color: str) -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setStyleSheet("background:#0B0D12; border:1px solid #232834; border-radius:6px;")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(8, 6, 8, 6)
        cl.setSpacing(2)
        lt = QLabel(title)
        lt.setStyleSheet("color:#9CA3AF; font-size:9px; font-weight:700; border:none;")
        lv = QLabel(value)
        lv.setStyleSheet(f"color:{color}; font-size:13px; font-weight:700; border:none;")
        cl.addWidget(lt)
        cl.addWidget(lv)
        return card, lv

    # ==================== ACCOUNT MANAGEMENT ====================
    def _on_provider_changed(self) -> None:
        prov = str(self.combo_provider.currentData() or "google_drive")
        is_sync = prov == "sync_folder"
        self.lbl_sync_row.setVisible(is_sync)
        self.w_sync_row.setVisible(is_sync)
        for w in (self.lbl_cid, self.ed_client_id, self.lbl_csec, self.ed_client_secret, self.btn_oauth_login, self.lbl_tok, self.ed_token, self.lbl_ref, self.ed_refresh):
            w.setVisible(not is_sync)

    def _reload_accounts(self) -> None:
        self._accounts = self.store.list_accounts()
        self.list_acc.blockSignals(True)
        self.list_acc.clear()
        for a in self._accounts:
            short_p = {"google_drive": "Google Drive", "dropbox": "Dropbox", "onedrive": "OneDrive", "sync_folder": "Sync PC"}.get(a.provider, a.provider)
            item = QListWidgetItem(f"☁ {a.label}  [{short_p}]")
            item.setData(Qt.UserRole, a.account_id)
            self.list_acc.addItem(item)
        self.list_acc.blockSignals(False)
        if self._accounts:
            self.list_acc.blockSignals(True)
            self.list_acc.setCurrentRow(0)
            self.list_acc.blockSignals(False)
            self._on_account_selected(0)
        else:
            self._new_account_form()

    def _on_account_selected(self, row: int) -> None:
        if not (0 <= row < len(self._accounts)):
            self._current_account = None
            return
        acc = self._accounts[row]
        self._current_account = acc
        self.ed_label.setText(acc.label)
        idx = self.combo_provider.findData(acc.provider)
        if idx >= 0:
            self.combo_provider.setCurrentIndex(idx)
        self.ed_remote_root.setText(acc.remote_root_folder or "v-Lap_Projects")
        self.ed_sync_path.setText(acc.local_sync_path)
        self.ed_client_id.setText(acc.client_id)
        self.ed_client_secret.setText(acc.client_secret)
        self.ed_token.setText(acc.access_token)
        self.ed_refresh.setText(acc.refresh_token)
        self._on_provider_changed()
        self._refresh_current_quota()

    def _new_account_form(self) -> None:
        self._current_account = CloudAccountConfig(label="Google Drive mới", provider="google_drive")
        self.list_acc.clearSelection()
        self.ed_label.setText("Google Drive mới")
        self.combo_provider.setCurrentIndex(0)
        self.ed_remote_root.setText("v-Lap_Projects")
        self.ed_sync_path.clear()
        self.ed_client_id.clear()
        self.ed_client_secret.clear()
        self.ed_token.clear()
        self.ed_refresh.clear()
        self._on_provider_changed()
        self.quota_bar.set_quota(None)
        self.lbl_acc_identity.setText("Nhập thông tin kết nối tài khoản đám mây ở cột trái rồi nhấn Lưu & Kiểm tra")

    def _auto_detect_desktop_clouds(self) -> None:
        found = detect_local_cloud_sync_folders()
        if not found:
            QMessageBox.information(
                self,
                "Không tìm thấy thư mục đồng bộ sẵn",
                "Không tìm thấy Google Drive Desktop, Dropbox hoặc OneDrive trên máy.\n"
                "Bạn vẫn có thể chọn thủ công thư mục đồng bộ hoặc kết nối trực tiếp qua API / OAuth2!",
            )
            return
        added = 0
        existing_paths = {a.local_sync_path for a in self._accounts if a.provider == "sync_folder"}
        for lbl, p in found:
            if str(p) not in existing_paths:
                acc = CloudAccountConfig(
                    label=lbl,
                    provider="sync_folder",
                    local_sync_path=str(p),
                    remote_root_folder="v-Lap_Projects",
                )
                self.store.upsert_account(acc)
                added += 1
        self._reload_accounts()
        QMessageBox.information(
            self,
            "Đã phát hiện kho đồng bộ Cloud",
            f"Tìm thấy {len(found)} kho Cloud trên máy (đã thêm mới {added}):\n• " + "\n• ".join(f"{l}: {p}" for l, p in found),
        )

    def _browse_sync_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục Google Drive / Dropbox / OneDrive / NAS", self.ed_sync_path.text() or str(Path.home()))
        if d:
            self.ed_sync_path.setText(d)
            if not self.ed_label.text().strip() or self.ed_label.text().startswith("Google Drive mới"):
                self.ed_label.setText(Path(d).name)

    def _read_form_into_account(self) -> CloudAccountConfig:
        acc = self._current_account or CloudAccountConfig()
        acc.label = self.ed_label.text().strip() or "Cloud Account"
        acc.provider = str(self.combo_provider.currentData() or "google_drive")
        acc.remote_root_folder = self.ed_remote_root.text().strip() or "v-Lap_Projects"
        acc.local_sync_path = self.ed_sync_path.text().strip()
        acc.client_id = self.ed_client_id.text().strip()
        acc.client_secret = self.ed_client_secret.text().strip()
        acc.access_token = self.ed_token.text().strip()
        acc.refresh_token = self.ed_refresh.text().strip()
        return acc

    def _save_and_check_account(self) -> None:
        acc = self._read_form_into_account()
        self.store.upsert_account(acc)
        self._reload_accounts()
        for idx, a in enumerate(self._accounts):
            if a.account_id == acc.account_id:
                self.list_acc.setCurrentRow(idx)
                break

    def _delete_current_account(self) -> None:
        if not self._current_account:
            return
        ans = QMessageBox.question(self, "Xóa kết nối Cloud", f"Xóa tài khoản '{self._current_account.label}' khỏi danh sách v-Lap?")
        if ans == QMessageBox.Yes:
            self.store.delete_account(self._current_account.account_id)
            self._reload_accounts()

    def _start_oauth_login(self) -> None:
        prov = str(self.combo_provider.currentData() or "google_drive")
        cid = self.ed_client_id.text().strip()
        csec = self.ed_client_secret.text().strip()
        if not cid:
            QMessageBox.information(
                self,
                "Cần Client ID / App Key",
                "Để đăng nhập trình duyệt OAuth2, hãy nhập Client ID (Google/Microsoft) hoặc App Key (Dropbox).\n"
                "Hoặc bạn có thể dán trực tiếp API Access Token vào ô bên dưới!",
            )
            return
        self.btn_oauth_login.setEnabled(False)
        self.btn_oauth_login.setText("⏳ Đang chờ bạn xác nhận đăng nhập trên trình duyệt...")
        self._oauth_worker = _OAuthWorker(prov, cid, csec)

        def _done(ok: bool, msg: str, at: str, rt: str) -> None:
            self.btn_oauth_login.setEnabled(True)
            self.btn_oauth_login.setText("🌐 Đăng nhập Tài khoản bằng Trình duyệt (OAuth2)")
            if ok:
                self.ed_token.setText(at)
                if rt:
                    self.ed_refresh.setText(rt)
                self._save_and_check_account()
                QMessageBox.information(self, "Kết nối OAuth2 thành công", msg)
            else:
                QMessageBox.warning(self, "Đăng nhập chưa hoàn tất", msg)

        self._oauth_worker.done.connect(_done)
        self._oauth_worker.start()

    # ==================== LIVE QUOTA DASHBOARD ====================
    def _retire_worker(self, w: Optional[QThread]) -> None:
        """Never destroy a still-running QThread; retire it cleanly until it finishes."""
        if w is None:
            return
        try:
            w.disconnect()
        except Exception:
            pass
        if w.isRunning():
            self._retired_workers.append(w)
            w.finished.connect(lambda wk=w: self._retired_workers.remove(wk) if wk in self._retired_workers else None)

    def _refresh_current_quota(self) -> None:
        if not self._current_account:
            return
        self._retire_worker(self._quota_worker)
        self.btn_refresh_quota.setEnabled(False)
        self.lbl_acc_identity.setText("⏳ Đang kiểm tra tổng dung lượng & phần trăm còn lại...")
        self._quota_worker = _QuotaWorker(self._current_account)
        self._quota_worker.done.connect(self._on_quota_ready)
        self._quota_worker.start()

    def _on_quota_ready(self, quota: CloudQuota) -> None:
        self.btn_refresh_quota.setEnabled(True)
        self._current_quota = quota
        if quota.error:
            self.lbl_acc_identity.setText(f"⚠ {quota.error}")
            self.lbl_acc_identity.setStyleSheet("color:#FBBF24; font-size:12px;")
            self.quota_bar.set_quota(quota)
            self.lbl_m_total[1].setText("—")
            self.lbl_m_used[1].setText("—")
            self.lbl_m_free[1].setText("—")
            self.lbl_m_after[1].setText("—")
            return

        # Save discovered email back cleanly
        if self._current_account and quota.account_email and quota.account_email != self._current_account.account_email:
            self._current_account.account_email = quota.account_email
            self.store.upsert_account(self._current_account)

        self.lbl_acc_identity.setStyleSheet("color:#34D399; font-size:12px; font-weight:700;")
        self.lbl_acc_identity.setText(
            f"✅ Đã kết nối: {quota.account_name}  ({quota.account_email})  ·  Cập nhật lúc {quota.fetched_at}"
        )

        if quota.is_unlimited:
            self.lbl_m_total[1].setText("Không giới hạn")
            self.lbl_m_used[1].setText(format_bytes(quota.used_bytes))
            self.lbl_m_free[1].setText("100% còn trống")
        else:
            self.lbl_m_total[1].setText(format_bytes(quota.total_bytes))
            self.lbl_m_used[1].setText(f"{format_bytes(quota.used_bytes)} ({quota.used_percent:.1f}%)")
            free_col = "#34D399" if quota.free_percent >= 25 else ("#F59E0B" if quota.free_percent >= 10 else "#EF4444")
            self.lbl_m_free[1].setStyleSheet(f"color:{free_col}; font-size:13px; font-weight:700; border:none;")
            self.lbl_m_free[1].setText(f"{format_bytes(quota.free_bytes)} ({quota.free_percent:.1f}%)")

        extra = []
        if quota.trash_bytes > 0:
            extra.append(f"Thùng rác Cloud: {format_bytes(quota.trash_bytes)}")
        extra.append(f"Thư mục đích: /{self._current_account.remote_root_folder if self._current_account else 'v-Lap_Projects'}/")
        self.lbl_quota_extra.setText("  ·  ".join(extra))
        self._update_upload_estimate()

    # ==================== PROJECT SELECTION & UPLOAD ====================
    def _reload_project_checklist(self) -> None:
        self.list_projects.blockSignals(True)
        self.list_projects.clear()
        projects = self.pm.list_projects()
        sel_set = set(self.selected_project_ids)
        for p in projects:
            sz = f"{p.total_size_mb / 1024.0:.2f} GB" if p.total_size_mb >= 1024.0 else f"{p.total_size_mb:.0f} MB"
            sync_tag = f" [☁ {p.cloud_synced_at[:10]}]" if p.cloud_synced_at else ""
            li = QListWidgetItem(f"{p.name} — {p.total_clips} clip (✓{p.picked_count} · ★{p.starred_count}) · {sz}{sync_tag}")
            li.setFlags(li.flags() | Qt.ItemIsUserCheckable)
            li.setCheckState(Qt.Checked if (not sel_set or p.project_id in sel_set) else Qt.Unchecked)
            li.setData(Qt.UserRole, p.project_id)
            self.list_projects.addItem(li)
        self.list_projects.blockSignals(False)
        self._update_upload_estimate()

    def _set_all_projects_checked(self, checked: bool) -> None:
        self.list_projects.blockSignals(True)
        for i in range(self.list_projects.count()):
            self.list_projects.item(i).setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self.list_projects.blockSignals(False)
        self._update_upload_estimate()

    def _checked_snapshots(self) -> List[ProjectSnapshot]:
        snaps: List[ProjectSnapshot] = []
        for i in range(self.list_projects.count()):
            it = self.list_projects.item(i)
            if it.checkState() == Qt.Checked:
                pid = str(it.data(Qt.UserRole) or "")
                s = self.pm.load_snapshot(pid)
                if s is not None:
                    snaps.append(s)
        return snaps

    def _update_upload_estimate(self) -> None:
        snaps = self._checked_snapshots()
        mode = str(self.combo_upload_mode.currentData() or "metadata_only")
        est_b, est_files = estimate_project_upload_bytes(snaps, self.pm, upload_mode=mode)
        self.lbl_est.setText(f"Ước tính đẩy lên: {len(snaps)} dự án · ~{est_files} file · Tổng {format_bytes(est_b)}")

        if self._current_quota and not self._current_quota.error:
            q = self._current_quota
            self.quota_bar.set_quota(q, projected_add_bytes=est_b)
            if not q.is_unlimited and q.total_bytes > 0:
                rem_after = q.free_bytes - est_b
                if rem_after < 0:
                    self.lbl_m_after[1].setStyleSheet("color:#EF4444; font-size:12px; font-weight:700; border:none;")
                    self.lbl_m_after[1].setText(f"⚠ Thiếu {format_bytes(abs(rem_after))}!")
                else:
                    pct_after = (rem_after / float(q.total_bytes)) * 100.0
                    self.lbl_m_after[1].setStyleSheet("color:#C084FC; font-size:13px; font-weight:700; border:none;")
                    self.lbl_m_after[1].setText(f"{format_bytes(rem_after)} ({pct_after:.1f}%)")

    def _start_upload(self) -> None:
        if not self._current_account:
            QMessageBox.warning(self, "Chưa chọn kho Cloud", "Hãy thêm và lưu 1 tài khoản lưu trữ đám mây ở cột trái trước.")
            return
        snaps = self._checked_snapshots()
        if not snaps:
            QMessageBox.warning(self, "Chưa chọn dự án", "Hãy tích chọn ít nhất 1 dự án để đẩy lên đám mây.")
            return
        mode = str(self.combo_upload_mode.currentData() or "metadata_only")
        est_b, _ = estimate_project_upload_bytes(snaps, self.pm, upload_mode=mode)
        if self._current_quota and not self._current_quota.error and not self._current_quota.is_unlimited:
            if est_b > self._current_quota.free_bytes:
                ans = QMessageBox.warning(
                    self,
                    "Cảnh báo thiếu dung lượng Cloud",
                    f"Dung lượng cần đẩy ({format_bytes(est_b)}) vượt quá dung lượng trống còn lại "
                    f"({format_bytes(self._current_quota.free_bytes)} — {self._current_quota.free_percent:.1f}%).\n\n"
                    "Bạn có chắc vẫn muốn tiếp tục (hoặc chuyển sang gói 'Chỉ Dữ liệu Dự án')?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if ans != QMessageBox.Yes:
                    return

        self.btn_upload.setEnabled(False)
        self.prog_upload.setVisible(True)
        self.prog_upload.setValue(0)
        self.lbl_upload_status.setText("⏳ Đang chuẩn bị gói dự án & đẩy lên đám mây...")
        self.btn_close.setText("Hủy đẩy")

        self._upload_worker = _CloudUploadWorker(self._current_account, snaps, self.pm, mode)
        self._upload_worker.progress.connect(self._on_upload_progress)
        self._upload_worker.done.connect(self._on_upload_done)
        self._upload_worker.start()

    def _on_upload_progress(self, val: int, max_v: int, msg: str) -> None:
        self.prog_upload.setRange(0, max_v)
        self.prog_upload.setValue(val)
        self.lbl_upload_status.setText(msg)

    def _on_upload_done(self, ok: bool, msg: str, _cnt: int) -> None:
        self.btn_upload.setEnabled(True)
        self.btn_close.setText("Đóng")
        if ok:
            self.prog_upload.setValue(100)
            self.lbl_upload_status.setText(f"✅ {msg}")
            self._reload_project_checklist()
            self._refresh_current_quota()
            self.cloud_synced.emit(self._current_account.label if self._current_account else "Cloud", msg)
            QMessageBox.information(self, "Đồng bộ Đám mây thành công", msg)
        else:
            self.lbl_upload_status.setText(f"⚠ {msg}")
            QMessageBox.warning(self, "Đồng bộ Đám mây chưa hoàn tất", msg)

    def _on_close(self) -> None:
        if self._upload_worker and self._upload_worker.isRunning():
            self._upload_worker.cancel()
            return
        self.accept()

    def closeEvent(self, event) -> None:
        for w in [self._quota_worker, self._oauth_worker, self._upload_worker, *self._retired_workers]:
            if w is not None and w.isRunning():
                if hasattr(w, "cancel"):
                    w.cancel()
                w.wait(3000)
        self._retired_workers.clear()
        super().closeEvent(event)
