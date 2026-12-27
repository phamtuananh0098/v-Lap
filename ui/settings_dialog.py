"""Settings Dialog for Hardware Tuning (CUDA/NVDEC/Threads), Thresholds, and Local Ollama VLM."""

from __future__ import annotations

import json
import urllib.request

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from core.hardware import HardwareProfile
from core.models import VideoCullSettings
from core.updater import normalize_github_repo
from core.version import APP_SHORT_TITLE


class SettingsDialog(QDialog):
    def __init__(self, settings: VideoCullSettings, hardware: HardwareProfile, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Cài đặt Local AI, Phần cứng & Cập nhật — {APP_SHORT_TITLE}")
        self.resize(560, 710)
        self.settings = settings
        self.hardware = hardware

        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        # --- Hardware & Performance ---
        g_hw = QGroupBox(f"Phần cứng máy ({hardware.summary_badge})")
        f_hw = QFormLayout(g_hw)

        self.chk_gpu = QCheckBox("Dùng GPU NVIDIA CUDA cho Local AI (OpenCLIP + LAION)")
        self.chk_gpu.setChecked(settings.use_gpu)
        f_hw.addRow(self.chk_gpu)

        self.chk_nvdec = QCheckBox("Dùng giải mã phần cứng FFmpeg NVDEC (tự fallback CPU cho 4:2:2 10-bit)")
        self.chk_nvdec.setChecked(settings.use_nvdec)
        f_hw.addRow(self.chk_nvdec)

        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(0, 16)
        self.spin_workers.setSpecialValueText(f"Tự động ({hardware.recommended_workers} luồng)")
        self.spin_workers.setValue(settings.max_workers)
        f_hw.addRow("Số luồng giải mã FFmpeg/CV:", self.spin_workers)

        self.spin_kf = QSpinBox()
        self.spin_kf.setRange(3, 16)
        self.spin_kf.setValue(settings.keyframes_per_clip)
        f_hw.addRow("Số khung hình mẫu / clip:", self.spin_kf)

        self.chk_clip = QCheckBox("Bật OpenCLIP + LAION Aesthetic & Tìm kiếm ngữ nghĩa")
        self.chk_clip.setChecked(settings.enable_clip_ai)
        self.chk_face = QCheckBox("Bật AI nhận diện khuôn mặt & biểu cảm (MediaPipe)")
        self.chk_face.setChecked(settings.enable_face_ai)
        self.chk_audio = QCheckBox("Bật phân tích âm thanh (Clipping, Ồn/Gió, Speech VAD)")
        self.chk_audio.setChecked(settings.enable_audio_ai)
        self.chk_shake = QCheckBox("Bật đo rung lắc Optical Flow (tách pan mượt vs rung tay)")
        self.chk_shake.setChecked(settings.enable_shake_check)
        for c in (self.chk_clip, self.chk_face, self.chk_audio, self.chk_shake):
            f_hw.addRow(c)
        lay.addWidget(g_hw)

        # --- Culling Thresholds ---
        g_th = QGroupBox("Ngưỡng đánh giá lỗi kỹ thuật")
        f_th = QFormLayout(g_th)

        self.sp_blur = QDoubleSpinBox()
        self.sp_blur.setRange(0.2, 0.95)
        self.sp_blur.setSingleStep(0.05)
        self.sp_blur.setValue(settings.blur_threshold)
        f_th.addRow("Ngưỡng Out nét / Mờ (0.2–0.95):", self.sp_blur)

        self.sp_shake = QDoubleSpinBox()
        self.sp_shake.setRange(0.2, 0.95)
        self.sp_shake.setSingleStep(0.05)
        self.sp_shake.setValue(settings.shake_threshold)
        f_th.addRow("Ngưỡng Rung lắc mạnh (0.2–0.95):", self.sp_shake)

        self.sp_min_dur = QDoubleSpinBox()
        self.sp_min_dur.setRange(0.0, 30.0)
        self.sp_min_dur.setSingleStep(0.5)
        self.sp_min_dur.setSuffix(" giây")
        self.sp_min_dur.setValue(settings.min_duration_sec)
        f_th.addRow("Thời lượng clip tối thiểu:", self.sp_min_dur)

        self.chk_silent_bad = QCheckBox("Đánh dấu clip im lặng là lỗi (bật khi lọc Vlog / Phỏng vấn)")
        self.chk_silent_bad.setChecked(settings.flag_silent_as_bad)
        f_th.addRow(self.chk_silent_bad)

        self.chk_skip_proxy = QCheckBox("Tự động bỏ qua file Proxy (.LRV, _proxy, thư mục Proxy)")
        self.chk_skip_proxy.setChecked(settings.skip_proxy_files)
        f_th.addRow(self.chk_skip_proxy)
        lay.addWidget(g_th)

        # --- Local Ollama VLM ---
        g_vlm = QGroupBox("Local Vision LLM (Ollama) — Chấm lại Shortlist Offline")
        f_vlm = QFormLayout(g_vlm)
        self.ed_ollama_url = QLineEdit(settings.ollama_url)
        self.ed_ollama_model = QLineEdit(settings.ollama_model)
        self.ed_ollama_model.setPlaceholderText("qwen2.5vl:7b / qwen2.5vl:3b / gemma3:4b")
        f_vlm.addRow("Ollama URL:", self.ed_ollama_url)
        f_vlm.addRow("Model VLM:", self.ed_ollama_model)

        btn_test = QPushButton("Kiểm tra kết nối Ollama")
        btn_test.clicked.connect(self._test_ollama)
        f_vlm.addRow(btn_test)
        lay.addWidget(g_vlm)

        # --- Open-Source GitHub Auto-Update ---
        g_upd = QGroupBox("Tự động kiểm tra & Cập nhật (GitHub Releases)")
        f_upd = QFormLayout(g_upd)
        self.ed_github_repo = QLineEdit(settings.github_repo)
        self.ed_github_repo.setPlaceholderText("VD: username/v-Lap hoặc https://github.com/username/v-Lap")
        f_upd.addRow("Kho GitHub (owner/repo):", self.ed_github_repo)
        self.chk_auto_update = QCheckBox("Tự động thông báo khi có bản cập nhật mới lúc mở app")
        self.chk_auto_update.setChecked(settings.auto_check_updates)
        f_upd.addRow(self.chk_auto_update)

        self.chk_auto_reopen = QCheckBox("Tự động mở lại dự án đang làm việc khi khởi động (không reset khi thoát/tắt máy)")
        self.chk_auto_reopen.setChecked(settings.auto_reopen_last_project)
        f_upd.addRow(self.chk_auto_reopen)
        lay.addWidget(g_upd)

        # Buttons
        btns = QHBoxLayout()
        btns.addStretch()
        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("Lưu cài đặt")
        btn_save.setObjectName("PrimaryBtn")
        btn_save.clicked.connect(self._save)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_save)
        lay.addLayout(btns)

    def _test_ollama(self) -> None:
        url = self.ed_ollama_url.text().strip().rstrip("/") + "/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", [])]
            QMessageBox.information(
                self,
                "Ollama Sẵn Sàng",
                f"Đã kết nối thành công!\nCác model đang có trên máy:\n- " + ("\n- ".join(models) if models else "(Chưa pull model nào — chạy: ollama pull qwen2.5vl:7b)"),
            )
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Chưa kết nối được Ollama",
                f"Không kết nối được {url}\nChi tiết: {exc}\n\n(Lưu ý: OpenCLIP, đo nét/rung/audio và nhận diện Camera Profile vẫn chạy hoàn toàn không cần Ollama.)",
            )

    def _save(self) -> None:
        s = self.settings
        s.use_gpu = self.chk_gpu.isChecked()
        s.use_nvdec = self.chk_nvdec.isChecked()
        s.max_workers = int(self.spin_workers.value())
        s.keyframes_per_clip = int(self.spin_kf.value())
        s.enable_clip_ai = self.chk_clip.isChecked()
        s.enable_face_ai = self.chk_face.isChecked()
        s.enable_audio_ai = self.chk_audio.isChecked()
        s.enable_shake_check = self.chk_shake.isChecked()
        s.blur_threshold = float(self.sp_blur.value())
        s.shake_threshold = float(self.sp_shake.value())
        s.min_duration_sec = float(self.sp_min_dur.value())
        s.flag_silent_as_bad = self.chk_silent_bad.isChecked()
        s.skip_proxy_files = self.chk_skip_proxy.isChecked()
        s.ollama_url = self.ed_ollama_url.text().strip() or "http://localhost:11434"
        s.ollama_model = self.ed_ollama_model.text().strip() or "qwen2.5vl:7b"
        norm_repo = normalize_github_repo(self.ed_github_repo.text())
        s.github_repo = norm_repo if norm_repo else ("" if not self.ed_github_repo.text().strip() else self.ed_github_repo.text().strip())
        s.auto_check_updates = self.chk_auto_update.isChecked()
        s.auto_reopen_last_project = self.chk_auto_reopen.isChecked()
        s.save()
        self.accept()
