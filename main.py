"""Entry point for v-Lap V1.1 — Local AI Video & Photo Culling, Color Grading & NLE Studio."""

from __future__ import annotations

import faulthandler
import io
import os
import sys
import threading
import traceback
from pathlib import Path

# Stability & performance environment guards BEFORE importing PySide6 / cv2 / torch / mediapipe
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
# Avoid Qt6 FFmpeg D3D11VA hardware decoder crashes on 4K 10-bit 4:2:2 Sony/Canon footage & RTX CUDA contention
os.environ.setdefault("QT_FFMPEG_DECODING_HW_DEVICE_TYPES", "")


class _NullSafeStream(io.TextIOBase):
    """Prevents AttributeError('NoneType' has no attribute 'write') in PyInstaller console=False builds."""

    def write(self, s: str) -> int:
        return len(s) if s else 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


if sys.stdout is None:
    sys.stdout = _NullSafeStream()
if sys.stderr is None:
    sys.stderr = _NullSafeStream()


def _log_dir() -> Path:
    d = Path.home() / ".vlap"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _log_file() -> Path:
    return _log_dir() / "last_run.log"


def _crash_file() -> Path:
    return _log_dir() / "crash_trace.log"


def _write_log(text: str) -> None:
    try:
        with _log_file().open("a", encoding="utf-8", errors="ignore") as f:
            f.write(text + "\n")
    except Exception:
        pass


_FAULT_FP = None


def _install_crash_guards() -> None:
    global _FAULT_FP
    try:
        _FAULT_FP = _crash_file().open("w", encoding="utf-8", errors="ignore")
        faulthandler.enable(file=_FAULT_FP, all_threads=True)
    except Exception:
        pass

    def _sys_hook(exc_type, exc_value, exc_tb) -> None:
        tb = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        _write_log("UNHANDLED_EXCEPTION:\n" + tb)
        try:
            sys.__excepthook__(exc_type, exc_value, exc_tb)
        except Exception:
            pass

    def _thread_hook(args) -> None:
        tb = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
        _write_log(f"THREAD_EXCEPTION ({args.thread}):\n" + tb)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook


def main() -> int:
    smoke_mode = "--smoke-test" in sys.argv
    if smoke_mode:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    try:
        _log_file().write_text("", encoding="utf-8")
    except Exception:
        pass
    _install_crash_guards()
    _write_log(f"START frozen={getattr(sys, 'frozen', False)} argv={sys.argv}")

    # Prevent OpenCV internal thread-pool contention inside multi-threaded video scanning
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass

    try:
        from PySide6.QtCore import Qt, qInstallMessageHandler
        from PySide6.QtGui import QFont, QIcon
        from PySide6.QtWidgets import QApplication

        from core.paths import resource_path
        from core.version import APP_NAME, APP_VERSION
        from ui.main_window import MainWindow
        from ui.theme import DARK_STUDIO_QSS

        def _qt_msg_handler(msg_type, _ctx, message: str) -> None:
            try:
                if "Critical" in str(msg_type) or "Fatal" in str(msg_type):
                    _write_log(f"QT_{msg_type}: {message}")
            except Exception:
                pass

        qInstallMessageHandler(_qt_msg_handler)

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
