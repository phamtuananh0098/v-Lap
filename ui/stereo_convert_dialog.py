"""In-App Mono / One-Sided Audio -> Stereo Conversion Dialog & Background Worker.

Supports:
- Single clip conversion (save new `_stereo` file OR safe in-place replace sending original to Recycle Bin)
- Batch conversion of all detected Mono / Left-Only / Right-Only clips in the scanned folder
- Balanced Stereo (Dialogue/Interview phase-safe) & Spatial Stereo (B-Roll/Ambient subtle Haas widening)
- Optional -16 LUFS broadcast loudness normalization
- 100% lossless video stream copy (`-c:v copy`)
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)
from send2trash import send2trash

from core.audio_converter import (
    batch_convert_mono_to_stereo,
    convert_video_audio_to_stereo,
    refresh_clip_audio_analysis,
)
from core.models import VideoAnalysisResult


class StereoConvertWorker(QThread):
    progress = Signal(int, int, str)
    finished_convert = Signal(bool, str, list)  # (ok, message, updated_items)

    def __init__(
        self,
        clips: List[VideoAnalysisResult],
        conversion_mode: str,
        normalize_loudness: bool,
        replace_in_place: bool,
        target_path: Path,
        ffmpeg_path: Optional[str] = None,
        ffprobe_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.clips = clips
        self.conversion_mode = conversion_mode
        self.normalize_loudness = normalize_loudness
        self.replace_in_place = replace_in_place
        self.target_path = target_path
        self.ffmpeg_path = ffmpeg_path
        self.ffprobe_path = ffprobe_path

    def run(self) -> None:
        updated: List[VideoAnalysisResult] = []
        if len(self.clips) == 1 and not self.target_path.is_dir():
            item = self.clips[0]
            self.progress.emit(1, 2, f"Đang convert âm thanh sang Stereo: {item.filename}...")
            if self.replace_in_place:
                ext = item.file_path.suffix if item.file_path.suffix.lower() in (".mp4", ".mov", ".mkv", ".mxf") else ".mp4"
                tmp_out = item.file_path.with_name(f"{item.file_path.stem}__vlap_stereo_tmp{ext}")
                ok, msg = convert_video_audio_to_stereo(
                    item,
                    tmp_out,
                    conversion_mode=self.conversion_mode,
                    normalize_loudness=self.normalize_loudness,
                    ffmpeg_path=self.ffmpeg_path,
                    ffprobe_path=self.ffprobe_path,
                )
                if not ok:
                    if tmp_out.exists():
                        try:
                            tmp_out.unlink()
                        except Exception:
                            pass
                    self.finished_convert.emit(False, msg, [])
                    return
                try:
                    orig_path = item.file_path
                    final_path = orig_path.with_suffix(ext)
                    send2trash(str(orig_path))
                    shutil.move(str(tmp_out), str(final_path))
                    item.file_path = final_path
                    refresh_clip_audio_analysis(item, ffmpeg_path=self.ffmpeg_path, ffprobe_path=self.ffprobe_path)
                    updated.append(item)
                    self.progress.emit(2, 2, "Hoàn tất thay thế & phân tích lại Stereo!")
                    self.finished_convert.emit(
                        True,
                        f"Đã convert & cập nhật trực tiếp sang Stereo ({item.audio_mode_label}).\n"
                        f"File gốc đã được đưa an toàn vào Thùng rác Windows.\nFile mới: {final_path}",
                        updated,
                    )
                except Exception as exc:
                    self.finished_convert.emit(False, f"Lỗi khi thay thế file an toàn: {exc}", [])
            else:
                ok, msg = convert_video_audio_to_stereo(
                    item,
                    self.target_path,
                    conversion_mode=self.conversion_mode,
                    normalize_loudness=self.normalize_loudness,
                    ffmpeg_path=self.ffmpeg_path,
                    ffprobe_path=self.ffprobe_path,
                )
                self.progress.emit(2, 2, "Hoàn tất!")
                self.finished_convert.emit(ok, msg, [])
        else:
            ok_n, errs = batch_convert_mono_to_stereo(
                self.clips,
                self.target_path,
                conversion_mode=self.conversion_mode,
                normalize_loudness=self.normalize_loudness,
                ffmpeg_path=self.ffmpeg_path,
                ffprobe_path=self.ffprobe_path,
                progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
            )
            msg = f"Đã chuyển đổi thành công {ok_n}/{len(self.clips)} video sang Stereo tại:\n{self.target_path}"
            if errs:
                msg += f"\n\nLỗi ({len(errs)}):\n" + "\n".join(errs[:5])
            self.finished_convert.emit(ok_n > 0, msg, [])


class StereoConvertDialog(QDialog):
    """User-friendly configuration dialog for single or batch Mono -> Stereo conversion."""

    def __init__(
        self,
        clips: List[VideoAnalysisResult],
        default_dir: Optional[Path] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.clips = clips
        self.is_single = len(clips) == 1
        self.default_dir = default_dir or (clips[0].file_path.parent if clips else Path.home())

        self.setWindowTitle("🎧 Convert Âm thanh Mono → Stereo (Giữ nguyên Video gốc)")
        self.setMinimumWidth(540)
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        # Summary Card
        card = QFrame()
        card.setStyleSheet("background:#11141B; border:1px solid #2B3140; border-radius:8px;")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(12, 10, 12, 10)
        c_lay.setSpacing(4)

        if self.is_single:
            it = self.clips[0]
            lbl_t = QLabel(f"🎬 Clip: {it.filename}")
            lbl_t.setStyleSheet("font-size:13px; font-weight:700; color:#F9FAFB;")
            c_lay.addWidget(lbl_t)

            lr_txt = f"L: {it.audio_left_rms_db:.1f} dB  ·  R: {it.audio_right_rms_db:.1f} dB"
            badge_col = "#F59E0B" if it.needs_stereo_fix else "#34D399"
            lbl_info = QLabel(
                f"Phân tích âm thanh hiện tại: <b style='color:{badge_col};'>{it.audio_mode_label}</b> "
                f"({it.metadata.audio_codec} {it.metadata.audio_channels}ch · {it.metadata.audio_sample_rate}Hz)<br>"
                f"Mức âm lượng 2 kênh: <b>{lr_txt}</b> · Peak: {it.audio_peak_db:.1f} dB"
            )
            lbl_info.setTextFormat(Qt.RichText)
            lbl_info.setStyleSheet("color:#D1D5DB; font-size:12px;")
            c_lay.addWidget(lbl_info)
        else:
            mono_1 = sum(1 for c in self.clips if c.audio_channel_mode == "mono")
            left_o = sum(1 for c in self.clips if c.audio_channel_mode == "one_sided_left")
            right_o = sum(1 for c in self.clips if c.audio_channel_mode == "one_sided_right")
            lbl_t = QLabel(f"🎧 Convert hàng loạt {len(self.clips)} video Mono / Lệch kênh sang Stereo")
            lbl_t.setStyleSheet("font-size:13px; font-weight:700; color:#F9FAFB;")
            c_lay.addWidget(lbl_t)
            lbl_info = QLabel(
                f"Gồm: <b>{mono_1}</b> clip Mono 1ch · <b>{left_o}</b> clip Lệch Trái (L-Only) · "
                f"<b>{right_o}</b> clip Lệch Phải (R-Only)<br>"
                f"<span style='color:#34D399;'>⚡ Video được sao chép Lossless (-c:v copy), giữ nguyên 100% chất lượng & 10-bit Log!</span>"
            )
            lbl_info.setTextFormat(Qt.RichText)
            lbl_info.setStyleSheet("color:#D1D5DB; font-size:12px;")
            c_lay.addWidget(lbl_info)

        lay.addWidget(card)

        # Conversion Mode
        lbl_m = QLabel("Chế độ tạo âm thanh Stereo:")
        lbl_m.setStyleSheet("font-weight:700; color:#E5E7EB;")
        lay.addWidget(lbl_m)

        self.combo_mode = QComboBox()
        self.combo_mode.addItem(
            "🎙 Balanced Stereo 2ch (Khuyên dùng: Giọng nói / Phỏng vấn / Mic cài áo — cân đều 2 tai, chuẩn phase)",
            "balanced_stereo",
        )
        self.combo_mode.addItem(
            "🌊 Spatial Stereo (Mở rộng không gian: B-Roll / Ambient — tách nhẹ 9ms Haas tự nhiên)",
            "spatial_stereo",
        )
        lay.addWidget(self.combo_mode)

        self.chk_loudnorm = QCheckBox("🔊 Tự động chuẩn hóa âm lượng phát sóng (-16 LUFS Loudnorm — chống nhỏ/to thất thường)")
        self.chk_loudnorm.setChecked(False)
        lay.addWidget(self.chk_loudnorm)

        # Output destination
        lbl_o = QLabel("Cách lưu file sau khi convert:")
        lbl_o.setStyleSheet("font-weight:700; color:#E5E7EB;")
        lay.addWidget(lbl_o)

        self._dest_group = QButtonGroup(self)
        self.rb_new = QRadioButton(
            "Lưu thành file mới (*_stereo) — Giữ nguyên file gốc"
            if self.is_single
            else "Xuất tất cả file *_stereo vào thư mục đích (Giữ nguyên file gốc)"
        )
        self.rb_new.setChecked(True)
        self._dest_group.addButton(self.rb_new)
        lay.addWidget(self.rb_new)

        path_row = QHBoxLayout()
        self.ed_path = QLineEdit()
        if self.is_single:
            it = self.clips[0]
            ext = it.file_path.suffix if it.file_path.suffix.lower() in (".mp4", ".mov", ".mkv", ".mxf") else ".mp4"
            self.ed_path.setText(str(it.file_path.with_name(f"{it.file_path.stem}_stereo{ext}")))
        else:
            self.ed_path.setText(str(self.default_dir / "_Stereo_Converted"))
        self.btn_browse = QPushButton("Chọn...")
        self.btn_browse.clicked.connect(self._browse_dest)
        path_row.addWidget(self.ed_path, 1)
        path_row.addWidget(self.btn_browse)
        lay.addLayout(path_row)

        self.rb_replace = QRadioButton("Thay thế trực tiếp vào clip hiện tại (đưa file gốc vào Thùng rác Windows & cập nhật ngay trên app)")
        self.rb_replace.setVisible(self.is_single)
        self._dest_group.addButton(self.rb_replace)
        lay.addWidget(self.rb_replace)

        self.rb_replace.toggled.connect(self._on_dest_toggled)

        # Note about lossless video
        lbl_note = QLabel("ℹ Chỉ mã hóa lại track âm thanh (AAC 256kbps / PCM 48kHz Stereo), giữ nguyên luồng Video gốc không suy giảm chất lượng.")
        lbl_note.setWordWrap(True)
        lbl_note.setStyleSheet("color:#9CA3AF; font-size:11px;")
        lay.addWidget(lbl_note)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("Hủy")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_go = QPushButton("🎧 Bắt đầu Convert sang Stereo")
        self.btn_go.setObjectName("PrimaryBtn")
        self.btn_go.setStyleSheet("background:#B45309; border:1px solid #F59E0B; color:#FFFFFF; font-weight:700; padding:6px 14px;")
        self.btn_go.clicked.connect(self._on_accept)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_go)
        lay.addLayout(btn_row)

    def _on_dest_toggled(self, checked: bool) -> None:
        self.ed_path.setEnabled(not checked)
        self.btn_browse.setEnabled(not checked)

    def _browse_dest(self) -> None:
        if self.is_single:
            fp, _ = QFileDialog.getSaveFileName(
                self, "Lưu video Stereo mới", self.ed_path.text(), "Video (*.mp4 *.mov *.mkv *.mxf)"
            )
            if fp:
                self.ed_path.setText(fp)
        else:
            d = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu các video Stereo", self.ed_path.text())
            if d:
                self.ed_path.setText(d)

    def _on_accept(self) -> None:
        if not self.rb_replace.isChecked() and not self.ed_path.text().strip():
            QMessageBox.warning(self, "Thiếu đường dẫn", "Vui lòng chọn đường dẫn lưu file.")
            return
        self.accept()

    def get_config(self) -> Tuple[str, bool, bool, Path]:
        """Returns (conversion_mode, normalize_loudness, replace_in_place, target_path)."""
        mode = str(self.combo_mode.currentData() or "balanced_stereo")
        loudnorm = self.chk_loudnorm.isChecked()
        replace = self.is_single and self.rb_replace.isChecked()
        target = self.clips[0].file_path if replace else Path(self.ed_path.text().strip())
        return mode, loudnorm, replace, target
