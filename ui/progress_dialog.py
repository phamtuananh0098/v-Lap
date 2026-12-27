"""Non-blocking Progress Dialog with ETA, current clip label, and Cancel support."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout


class ProgressDialog(QDialog):
    cancel_requested = Signal()

    def __init__(self, title: str = "Đang phân tích source video...", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setFixedWidth(500)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowCloseButtonHint)
        self._start = time.monotonic()
        self._cancelled = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        self.lbl_status = QLabel("Đang chuẩn bị...")
        self.lbl_status.setStyleSheet("font-weight:600; color:#F3F4F6;")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        lay.addWidget(self.bar)

        row = QHBoxLayout()
        self.lbl_eta = QLabel("0 / 0")
        self.lbl_eta.setStyleSheet("color:#9CA3AF; font-size:12px;")
        self.btn_cancel = QPushButton("Dừng lại")
        self.btn_cancel.clicked.connect(self._on_cancel)
        row.addWidget(self.lbl_eta)
        row.addStretch()
        row.addWidget(self.btn_cancel)
        lay.addLayout(row)

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    def update_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self.bar.setMaximum(total)
            self.bar.setValue(current)
            elapsed = max(0.1, time.monotonic() - self._start)
            rate = current / elapsed
            eta_s = int((total - current) / rate) if rate > 0.05 and current > 0 else 0
            eta_txt = f" · Còn ~{eta_s // 60}p {eta_s % 60}s" if eta_s > 0 else ""
            self.lbl_eta.setText(f"{current} / {total} clip ({int(current * 100 / total)}%){eta_txt}")
        self.lbl_status.setText(message)

    def _on_cancel(self) -> None:
        self._cancelled = True
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setText("Đang dừng...")
        self.cancel_requested.emit()
