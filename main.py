"""Entry point for v-Lap V1.1 — Local AI Video Culling & NLE Round-Trip Studio."""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _log_file() -> Path:
    d = Path.home() / ".vlap"
    d.mkdir(parents=True, exist_ok=True)
    return d / "last_run.log"


def _write_log(text: str) -> None:
    try:
        with _log_file().open("a", encoding="utf-8") as f:
            f.write(text + "\n")
    except Exception:
        pass


def main() -> int:
    smoke_mode = "--smoke-test" in sys.argv
    if smoke_mode:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    try:
        _log_file().write_text("", encoding="utf-8")
    except Exception:
        pass
    _write_log(f"START frozen={getattr(sys, 'frozen', False)} argv={sys.argv}")

    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QFont, QIcon
        from PySide6.QtWidgets import QApplication

        from core.paths import resource_path
        from core.version import APP_NAME, APP_VERSION
        from ui.main_window import MainWindow
        from ui.theme import DARK_STUDIO_QSS

        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        app = QApplication(sys.argv)
        app.setApplicationName(APP_NAME)
        app.setApplicationVersion(APP_VERSION)
        app.setOrganizationName("v-Lap Studio")
        app.setFont(QFont("Segoe UI", 10))
        app.setStyleSheet(DARK_STUDIO_QSS)

        icon_file = resource_path("assets/vlap_icon.ico")
        if not icon_file.exists():
            icon_file = resource_path("assets/vlap_icon.png")
        if icon_file.exists():
            app.setWindowIcon(QIcon(str(icon_file)))

        win = MainWindow()
        status_line = (
            f"SMOKE_OK: {win.windowTitle()} | "
            f"HW={win.hardware.summary_badge} | "
            f"FFMPEG={win.hardware.ffmpeg_path} | "
            f"CUDA={win.hardware.cuda_available}"
        )
        _write_log(status_line)
        if smoke_mode:
            print(status_line)
            win.close()
            return 0

        win.show()
        return app.exec()
    except Exception:
        tb = traceback.format_exc()
        _write_log("CRASH:\n" + tb)
        if smoke_mode:
            print(tb, file=sys.stderr)
            return 1
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                0,
                f"v-Lap V1.1 gặp lỗi khởi động.\nChi tiết đã lưu tại:\n{_log_file()}\n\n{tb[:900]}",
                "v-Lap V1.1 Startup Error",
                0x10,
            )
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
