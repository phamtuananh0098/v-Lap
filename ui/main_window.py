"""Main Window for VideoPickLab — Local AI Video Culling, Feedback & Cut/Arrange Studio."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.analyzer import (
    VideoAnalysisPipeline,
    evaluate_scores_and_tags,
    filter_and_sort_videos,
    save_folder_cache,
)
from core.exporter import (
    auto_organize_subfolders,
    copy_or_move_clips,
    export_csv_report,
    export_edl,
    export_fcp7_xml,
    export_feedback_report,
    export_txt_list,
    move_to_trash,
)
from core.hardware import HardwareProfile, detect_hardware
from core.models import ClipDecision, FilterCriteria, VideoAnalysisResult, VideoCullSettings
from core.nle_bridge import NLEImportSummary
from core.updater import UpdateInfo, normalize_github_repo
from core.version import APP_SHORT_TITLE, APP_TITLE, DEFAULT_GITHUB_REPO
from core.video_editor import render_storyboard_sequence, trim_single_clip
from core.vlm_verifier import verify_shortlist_ollama
from ui.color_match_dialog import ColorMatchStudioDialog
from ui.drop_utils import classify_paths, extract_dropped_payload, has_droppable_media
from ui.filter_sidebar import FilterSidebar
from ui.nle_roundtrip_dialog import NLERoundTripDialog
from ui.photo_studio_dialog import PhotoStudioDialog
from ui.progress_dialog import ProgressDialog
from ui.sequence_panel import StoryboardSequencePanel
from ui.settings_dialog import SettingsDialog
from ui.stereo_convert_dialog import StereoConvertDialog, StereoConvertWorker
from ui.update_dialog import UpdateCheckWorker, UpdateDialog
from ui.video_grid import VideoGridView
from ui.video_inspector import VideoInspectorPanel
from ui.video_player_dialog import VideoPlayerDialog


class ScanWorker(QThread):
    progress = Signal(int, int, str)
    finished_scan = Signal(list)
    failed = Signal(str)

    def __init__(self, pipeline: VideoAnalysisPipeline, folder: Path, force_rescan: bool = False) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.folder = folder
        self.force_rescan = force_rescan
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            res = self.pipeline.scan_and_analyze_folder(
                self.folder,
                force_rescan=self.force_rescan,
                progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
                cancel_check=lambda: self._cancel,
            )
            self.finished_scan.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class DropAnalyzeWorker(QThread):
    """Fast incremental worker: analyzes ONLY newly dragged-and-dropped video files (no full folder rescan!)."""

    progress = Signal(int, int, str)
    finished_drop = Signal(list)
    failed = Signal(str)

    def __init__(self, pipeline: VideoAnalysisPipeline, files: List[Path]) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.files = files
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            res = self.pipeline.analyze_video_files(
                self.files,
                progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
                cancel_check=lambda: self._cancel,
            )
            self.finished_drop.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class VLMWorker(QThread):
    progress = Signal(int, int, str)
    finished_vlm = Signal(int, int)

    def __init__(self, items: List[VideoAnalysisResult], ollama_url: str, model: str) -> None:
        super().__init__()
        self.items = items
        self.ollama_url = ollama_url
        self.model = model
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        verdicts = verify_shortlist_ollama(
            self.items,
            ollama_url=self.ollama_url,
            model=self.model,
            progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
            cancel_check=lambda: self._cancel,
        )
        ok = sum(1 for v in verdicts.values() if not v.error)
        err = sum(1 for v in verdicts.values() if v.error)
        self.finished_vlm.emit(ok, err)


class TrimWorker(QThread):
    finished_trim = Signal(bool, str)

    def __init__(self, item: VideoAnalysisResult, out_path: Path, lossless: bool, use_gpu: bool, ffmpeg: Optional[str]) -> None:
        super().__init__()
        self.item = item
        self.out_path = out_path
        self.lossless = lossless
        self.use_gpu = use_gpu
        self.ffmpeg = ffmpeg

    def run(self) -> None:
        ok, msg = trim_single_clip(
            self.item,
            self.out_path,
            lossless=self.lossless,
            use_gpu_nvenc=self.use_gpu,
            ffmpeg_path=self.ffmpeg,
        )
        self.finished_trim.emit(ok, msg)


class SequenceRenderWorker(QThread):
    progress = Signal(int, int, str)
    finished_render = Signal(bool, str)

    def __init__(
        self,
        clips: List[VideoAnalysisResult],
        out_path: Path,
        width: int,
        height: int,
        fps: float,
        use_gpu: bool,
        ffmpeg: Optional[str],
    ) -> None:
        super().__init__()
        self.clips = clips
        self.out_path = out_path
        self.width = width
        self.height = height
        self.fps = fps
        self.use_gpu = use_gpu
        self.ffmpeg = ffmpeg

    def run(self) -> None:
        ok, msg = render_storyboard_sequence(
            self.clips,
            self.out_path,
            target_width=self.width,
            target_height=self.height,
            target_fps=self.fps,
            use_gpu_nvenc=self.use_gpu,
            ffmpeg_path=self.ffmpeg,
            progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
        )
        self.finished_render.emit(ok, msg)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1580, 940)

        self.settings = VideoCullSettings.load()
        self.hardware: HardwareProfile = detect_hardware(self.settings.ollama_url)
        self.pipeline = VideoAnalysisPipeline(self.hardware, self.settings)

        self.current_folder: Optional[Path] = None
        self.all_clips: List[VideoAnalysisResult] = []
        self.filtered_clips: List[VideoAnalysisResult] = []
        self.criteria = FilterCriteria()
        self._scan_worker: Optional[ScanWorker] = None
        self._drop_worker: Optional[DropAnalyzeWorker] = None
        self._vlm_worker: Optional[VLMWorker] = None
        self._trim_worker: Optional[TrimWorker] = None
        self._render_worker: Optional[SequenceRenderWorker] = None
        self._stereo_worker: Optional[StereoConvertWorker] = None
        self._update_check_worker: Optional[UpdateCheckWorker] = None
        self._pending_update_info: Optional[UpdateInfo] = None

        # Debounced cache save (avoids synchronous 6MB+ JSON disk freeze on every click/keystroke for 1000-clip folders!)
        self._cache_dirty: bool = False
        self._cache_save_timer = QTimer(self)
        self._cache_save_timer.setSingleShot(True)
        self._cache_save_timer.setInterval(1500)
        self._cache_save_timer.timeout.connect(self._flush_cache_now)

        self.setAcceptDrops(True)
        self._build_ui()
        self._update_counts()

        # Silent background check for new GitHub Release 3.5s after launch (skipped in smoke-test mode)
        import sys as _sys
        if "--smoke-test" not in _sys.argv and self.settings.auto_check_updates:
            repo = normalize_github_repo(self.settings.github_repo or DEFAULT_GITHUB_REPO)
            if repo:
                QTimer.singleShot(3500, self._silent_check_updates)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # ==================== HEADER BAR ====================
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(58)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(14, 6, 14, 6)
        h_lay.setSpacing(10)

        lbl_app = QLabel(f"🎬 {APP_SHORT_TITLE}")
        lbl_app.setObjectName("AppTitle")
        h_lay.addWidget(lbl_app)

        self.lbl_hw = QLabel(f"⚡ {self.hardware.summary_badge}")
        self.lbl_hw.setObjectName("HardwareBadge")
        h_lay.addWidget(self.lbl_hw)

        h_lay.addSpacing(8)

        self.btn_folder = QPushButton("📂 Chọn thư mục Source Video")
        self.btn_folder.setObjectName("PrimaryBtn")
        self.btn_folder.clicked.connect(self._choose_folder)
        h_lay.addWidget(self.btn_folder)

        self.chk_recursive = QCheckBox("Quét cả thư mục con")
        self.chk_recursive.setChecked(self.settings.recursive_scan)
        self.chk_recursive.stateChanged.connect(self._on_recursive_changed)
        h_lay.addWidget(self.chk_recursive)

        self.btn_rescan = QPushButton("↻ Quét lại")
        self.btn_rescan.setToolTip("Quét lại từ đầu (bỏ qua cache)")
        self.btn_rescan.setEnabled(False)
        self.btn_rescan.clicked.connect(lambda: self.current_folder and self._start_scan(self.current_folder, force_rescan=True))
        h_lay.addWidget(self.btn_rescan)

        self.lbl_folder = QLabel("Kéo thả Video / Ảnh / Thư mục vào đây hoặc chọn thư mục...")
        self.lbl_folder.setStyleSheet("color:#9CA3AF; font-size:12px;")
        h_lay.addWidget(self.lbl_folder, 1)

        self.btn_photo_studio = QPushButton("📸 Studio Ảnh (RAW/HEIC)")
        self.btn_photo_studio.setStyleSheet("background:#0F766E; border:1px solid #14B8A6; color:#FFFFFF;")
        self.btn_photo_studio.setToolTip("Mở hàng loạt ảnh (Camera RAW, HEIC, AVIF, JPG...), xem dạng Lưới / Ngang / Dọc & Xoay 90°")
        self.btn_photo_studio.clicked.connect(self._open_photo_studio)
        h_lay.addWidget(self.btn_photo_studio)

        self.btn_color_match = QPushButton("🎨 Fake Màu AI / LUT")
        self.btn_color_match.setStyleSheet("background:#6D28D9; border:1px solid #8B5CF6; color:#FFFFFF;")
        self.btn_color_match.setToolTip("Phân tích màu từ ảnh/video mẫu đẹp & Matching màu (xuất 3D LUT .cube / Render MP4)")
        self.btn_color_match.clicked.connect(lambda: self._open_color_match_studio(None))
        h_lay.addWidget(self.btn_color_match)

        self.btn_nle_hub = QPushButton("⇄ Premiere 2022+ ↔ Resolve 19+")
        self.btn_nle_hub.setObjectName("SuccessBtn")
        self.btn_nle_hub.setToolTip("Trích xuất & đồng bộ 2 chiều tối ưu cho Adobe Premiere Pro 2022+ và DaVinci Resolve 19+")
        self.btn_nle_hub.clicked.connect(self._open_nle_roundtrip_hub)
        h_lay.addWidget(self.btn_nle_hub)

        self.btn_update = QPushButton("🔄 Cập nhật")
        self.btn_update.setToolTip("Kiểm tra bản cập nhật mới nhất từ GitHub Releases & tự động tải cài đặt")
        self.btn_update.clicked.connect(self._open_update_dialog)
        h_lay.addWidget(self.btn_update)

        self.btn_settings = QPushButton("⚙ Cài đặt")
        self.btn_settings.setToolTip("Cài đặt Local AI, Phần cứng GPU/CPU & Cập nhật GitHub")
        self.btn_settings.clicked.connect(self._open_settings)
        h_lay.addWidget(self.btn_settings)
        main_lay.addWidget(header)

        # ==================== TAB & TOOLBAR ====================
        subbar = QFrame()
        subbar.setStyleSheet("background:#151820; border-bottom:1px solid #232834;")
        subbar.setFixedHeight(48)
        s_lay = QHBoxLayout(subbar)
        s_lay.setContentsMargins(14, 6, 14, 6)
        s_lay.setSpacing(6)

        self.tab_btns = {}
        for mode, text in (
            ("all", "Tất cả (0)"),
            ("bad", "⚠ Clip Lỗi (0)"),
            ("best", "★ Top Đẹp AI (0)"),
            ("picked", "✓ Đã Chọn (0)"),
            ("sequence", "✂ Sắp xếp & Dựng cắt (0)"),
        ):
            btn = QPushButton(text)
            btn.setObjectName("TabBtn")
            btn.setProperty("active", mode == "all")
            btn.clicked.connect(lambda _=False, m=mode: self._switch_tab(m))
            self.tab_btns[mode] = btn
            s_lay.addWidget(btn)

        s_lay.addSpacing(10)

        # Contextual live slider (Bad sensitivity or Best Top %)
        self.lbl_ctx_slider = QLabel("Ngưỡng lỗi: 52%")
        self.lbl_ctx_slider.setStyleSheet("color:#9CA3AF; font-size:12px;")
        self.ctx_slider = QSlider(Qt.Horizontal)
        self.ctx_slider.setFixedWidth(120)
        self.ctx_slider.setRange(25, 85)
        self.ctx_slider.setValue(52)
        self.ctx_slider.valueChanged.connect(self._on_ctx_slider)
        self.lbl_ctx_slider.setVisible(False)
        self.ctx_slider.setVisible(False)
        s_lay.addWidget(self.lbl_ctx_slider)
        s_lay.addWidget(self.ctx_slider)

        s_lay.addStretch()

        self.lbl_showing = QLabel("Hiển thị: 0 clip")
        self.lbl_showing.setStyleSheet("color:#38BDF8; font-weight:600; font-size:12px;")
        s_lay.addWidget(self.lbl_showing)

        s_lay.addSpacing(8)
        s_lay.addWidget(QLabel("Sắp xếp:"))
        self.combo_sort = QComboBox()
        self.combo_sort.addItem("Tên file (A–Z)", "name")
        self.combo_sort.addItem("Đánh giá sao (★ cao nhất)", "rating_desc")
        self.combo_sort.addItem("Điểm AI cao nhất", "score_desc")
        self.combo_sort.addItem("Thứ tự Timeline tự sắp", "custom")
        self.combo_sort.addItem("Thẩm mỹ CLIP cao nhất", "aesthetic_desc")
        self.combo_sort.addItem("Mức lỗi nặng nhất", "badness_desc")
        self.combo_sort.addItem("Độ rung lắc cao nhất", "shake_desc")
        self.combo_sort.addItem("Camera Color Profile", "profile")
        self.combo_sort.addItem("Thời lượng dài nhất", "duration_desc")
        self.combo_sort.addItem("Độ khớp tìm kiếm AI", "semantic")
        self.combo_sort.currentIndexChanged.connect(self._apply_filters)
        s_lay.addWidget(self.combo_sort)
        main_lay.addWidget(subbar)

        # ==================== MAIN 3-PANE WORKSPACE ====================
        splitter = QSplitter(Qt.Horizontal)
        splitter.setContentsMargins(8, 8, 8, 8)
        splitter.setHandleWidth(6)

        self.sidebar = FilterSidebar()
        self.sidebar.filters_changed.connect(self._apply_filters)

        # Center stack: Index 0 = 60fps Video Grid, Index 1 = Drag-and-Drop Storyboard Sequencer
        self.center_stack = QStackedWidget()

        self.grid = VideoGridView()
        self.grid.clip_selected.connect(self._on_clip_selected)
        self.grid.clip_activated.connect(self._open_fullscreen_player)
        self.grid.decision_toggled.connect(self._set_clip_decision)
        self.grid.rating_changed.connect(self._set_clip_rating)
        self.grid.add_to_sequence_requested.connect(self._add_clips_to_sequence)

        self.sequence_panel = StoryboardSequencePanel()
        self.sequence_panel.clip_selected.connect(self._on_clip_selected)
        self.sequence_panel.clip_activated.connect(self._open_fullscreen_player)
        self.sequence_panel.sequence_changed.connect(self._on_sequence_changed)
        self.sequence_panel.load_picked_requested.connect(self._load_picked_to_sequence)
        self.sequence_panel.load_high_stars_requested.connect(self._load_high_stars_to_sequence)
        self.sequence_panel.render_sequence_requested.connect(self._render_sequence_dialog)
        self.sequence_panel.export_xml_requested.connect(self._export_xml_for_items)
        self.sequence_panel.export_edl_requested.connect(self._export_edl_for_items)
        self.sequence_panel.export_feedback_requested.connect(self._export_feedback_for_items)

        self.center_stack.addWidget(self.grid)
        self.center_stack.addWidget(self.sequence_panel)

        self.inspector = VideoInspectorPanel()
        self.inspector.decision_requested.connect(self._set_clip_decision)
        self.inspector.rating_requested.connect(self._set_clip_rating)
        self.inspector.clip_edited.connect(self._on_clip_edited)
        self.inspector.trim_export_requested.connect(self._export_single_trim_dialog)
        self.inspector.add_to_sequence_requested.connect(lambda it: self._add_clips_to_sequence([it]))
        self.inspector.open_fullscreen_requested.connect(self._open_fullscreen_player)
        self.inspector.color_match_requested.connect(self._open_color_match_studio)
        self.inspector.convert_stereo_requested.connect(self._open_stereo_convert_single)
        self.inspector.vlm_verify_requested.connect(lambda it: self._run_vlm([it]))

        splitter.addWidget(self.sidebar)
        splitter.addWidget(self.center_stack)
        splitter.addWidget(self.inspector)
        splitter.setSizes([275, 890, 395])
        main_lay.addWidget(splitter, 1)

        # ==================== BOTTOM ACTION BAR ====================
        action_bar = QFrame()
        action_bar.setObjectName("ActionBar")
        action_bar.setFixedHeight(54)
        a_lay = QHBoxLayout(action_bar)
        a_lay.setContentsMargins(14, 8, 14, 8)
        a_lay.setSpacing(8)

        self.btn_pick_all = QPushButton("✓ Chọn tất cả đang lọc")
        self.btn_pick_all.clicked.connect(self._pick_all_filtered)

        self.btn_add_seq_bar = QPushButton("✂ Đưa vào Timeline dựng")
        self.btn_add_seq_bar.clicked.connect(lambda: self._add_clips_to_sequence(self._resolve_action_targets(prefer_picked=False)))

        self.btn_trash = QPushButton("🗑 Đưa clip Loại/Lỗi vào Thùng rác")
        self.btn_trash.setObjectName("DangerBtn")
        self.btn_trash.clicked.connect(self._trash_rejected_or_selected)

        self.btn_copy_move = QPushButton("📦 Copy / Move...")
        self.btn_copy_move.clicked.connect(self._copy_or_move_menu)

        self.btn_organize = QPushButton("🗂 Tự phân loại thư mục con...")
        self.btn_organize.setObjectName("PrimaryBtn")
        self.btn_organize.clicked.connect(self._auto_organize_menu)

        self.btn_export = QPushButton("🎞 Xuất File / Báo cáo...")
        self.btn_export.clicked.connect(self._export_menu)

        self.btn_roundtrip_bar = QPushButton("⇄ Premiere 2022+ ↔ Resolve 19+")
        self.btn_roundtrip_bar.setObjectName("SuccessBtn")
        self.btn_roundtrip_bar.clicked.connect(self._open_nle_roundtrip_hub)

        self.btn_vlm_batch = QPushButton("🤖 Ollama VLM")
        self.btn_vlm_batch.clicked.connect(self._vlm_batch_current)

        self.btn_mono_stereo = QPushButton("🎧 Mono → Stereo")
        self.btn_mono_stereo.setToolTip("Tự động lọc & chuyển đổi hàng loạt video âm thanh Mono / Lệch kênh sang Stereo")
        self.btn_mono_stereo.clicked.connect(self._mono_stereo_menu)

        a_lay.addWidget(self.btn_pick_all)
        a_lay.addWidget(self.btn_add_seq_bar)
        a_lay.addWidget(self.btn_trash)
        a_lay.addStretch()
        a_lay.addWidget(self.btn_mono_stereo)
        a_lay.addWidget(self.btn_vlm_batch)
        a_lay.addWidget(self.btn_copy_move)
        a_lay.addWidget(self.btn_organize)
        a_lay.addWidget(self.btn_export)
        a_lay.addWidget(self.btn_roundtrip_bar)
        main_lay.addWidget(action_bar)

    # ==================== FOLDER & SCAN ====================
    def _on_recursive_changed(self) -> None:
        self.settings.recursive_scan = self.chk_recursive.isChecked()
        self.settings.save()

    def _choose_folder(self) -> None:
        start_dir = str(self.current_folder) if self.current_folder else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa Source Video", start_dir)
        if not chosen:
            return
        folder = Path(chosen)
        self.current_folder = folder
        self.lbl_folder.setText(str(folder))
        self.btn_rescan.setEnabled(True)
        self._start_scan(folder, force_rescan=False)

    def _start_scan(self, folder: Path, force_rescan: bool = False) -> None:
        self.inspector.stop_playback()
        dlg = ProgressDialog("Đang quét & phân tích Local AI Source Video...", self)
        self._scan_worker = ScanWorker(self.pipeline, folder, force_rescan=force_rescan)
        self._scan_worker.progress.connect(dlg.update_progress)
        dlg.cancel_requested.connect(self._scan_worker.cancel)

        def on_done(results: List[VideoAnalysisResult]) -> None:
            dlg.accept()
            self.all_clips = results
            # Restore saved storyboard sequence clips that had custom_order > 0
            ordered_saved = sorted([c for c in results if c.custom_order > 0], key=lambda x: x.custom_order)
            self.sequence_panel.clear_sequence()
            if ordered_saved:
                self.sequence_panel.add_clips(ordered_saved)
            self.sidebar.populate_from_results(results)
            self._apply_filters()
            if not results:
                QMessageBox.information(self, "Không tìm thấy video", f"Không tìm thấy file video nào trong:\n{folder}")

        def on_fail(err: str) -> None:
            dlg.reject()
            QMessageBox.critical(self, "Lỗi quét thư mục", err)

        self._scan_worker.finished_scan.connect(on_done)
        self._scan_worker.failed.connect(on_fail)
        self._scan_worker.start()
        dlg.exec()
        self._wait_worker(self._scan_worker)

    # ==================== TABS, FILTERS & CURATION ====================
    def _switch_tab(self, mode: str) -> None:
        for m, btn in self.tab_btns.items():
            btn.setProperty("active", m == mode)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if mode == "sequence":
            self.center_stack.setCurrentIndex(1)
            self.lbl_ctx_slider.setVisible(False)
            self.ctx_slider.setVisible(False)
            self.sequence_panel.refresh_list()
            return

        self.center_stack.setCurrentIndex(0)
        self.criteria.tab_mode = mode

        if mode == "bad":
            self.lbl_ctx_slider.setVisible(True)
            self.ctx_slider.setVisible(True)
            self.ctx_slider.blockSignals(True)
            self.ctx_slider.setRange(25, 85)
            self.ctx_slider.setValue(int(self.criteria.bad_sensitivity * 100))
            self.ctx_slider.blockSignals(False)
            self.lbl_ctx_slider.setText(f"Ngưỡng lỗi: {int(self.criteria.bad_sensitivity * 100)}%")
        elif mode == "best":
            self.lbl_ctx_slider.setVisible(True)
            self.ctx_slider.setVisible(True)
            self.ctx_slider.blockSignals(True)
            self.ctx_slider.setRange(5, 60)
            self.ctx_slider.setValue(self.criteria.best_top_percent)
            self.ctx_slider.blockSignals(False)
            self.lbl_ctx_slider.setText(f"Top đẹp nhất: {self.criteria.best_top_percent}%")
        else:
            self.lbl_ctx_slider.setVisible(False)
            self.ctx_slider.setVisible(False)

        self._apply_filters()

    def _on_ctx_slider(self, val: int) -> None:
        if self.criteria.tab_mode == "bad":
            self.criteria.bad_sensitivity = val / 100.0
            self.lbl_ctx_slider.setText(f"Ngưỡng lỗi: {val}%")
        elif self.criteria.tab_mode == "best":
            self.criteria.best_top_percent = val
            self.lbl_ctx_slider.setText(f"Top đẹp nhất: {val}%")
        self._apply_filters()

    def _apply_filters(self) -> None:
        self.criteria = self.sidebar.build_criteria(self.criteria)
        self.criteria.sort_by = str(self.combo_sort.currentData() or "name")
        self.filtered_clips = filter_and_sort_videos(
            self.all_clips,
            self.criteria,
            clip_engine=self.pipeline.clip_engine if self.settings.enable_clip_ai else None,
        )
        self.grid.set_clips(self.filtered_clips)
        self._update_counts()
        if not self.filtered_clips and self.center_stack.currentIndex() == 0:
            self.inspector.load_clip(None)

    def _update_counts(self) -> None:
        total = len(self.all_clips)
        bad_n = sum(1 for c in self.all_clips if c.overall_badness >= self.criteria.bad_sensitivity or len(c.bad_reasons) > 0)
        picked_n = sum(1 for c in self.all_clips if c.decision == ClipDecision.PICKED)
        best_n = max(1, int(round(max(0, total - bad_n) * (self.criteria.best_top_percent / 100.0)))) if total else 0
        seq_n = self.sequence_panel.count()

        self.tab_btns["all"].setText(f"Tất cả ({total})")
        self.tab_btns["bad"].setText(f"⚠ Clip Lỗi ({bad_n})")
        self.tab_btns["best"].setText(f"★ Top Đẹp AI (~{best_n})")
        self.tab_btns["picked"].setText(f"✓ Đã Chọn ({picked_n})")
        self.tab_btns["sequence"].setText(f"✂ Sắp xếp & Dựng cắt ({seq_n})")
        self.lbl_showing.setText(f"Hiển thị: {len(self.filtered_clips)} / {total} clip")

        mono_n = sum(1 for c in self.all_clips if c.needs_stereo_fix)
        if mono_n > 0:
            self.btn_mono_stereo.setText(f"🎧 Mono → Stereo ({mono_n})")
            self.btn_mono_stereo.setStyleSheet(
                "background:#B45309; border:1px solid #F59E0B; color:#FFFFFF; font-weight:700;"
            )
        else:
            self.btn_mono_stereo.setText("🎧 Mono → Stereo")
            self.btn_mono_stereo.setStyleSheet("")

    def _save_cache(self) -> None:
        if self.current_folder and self.all_clips:
            self._cache_dirty = True
            self._cache_save_timer.start()

    def _flush_cache_now(self) -> None:
        self._cache_save_timer.stop()
        if self._cache_dirty and self.current_folder and self.all_clips:
            self._cache_dirty = False
            save_folder_cache(self.current_folder, self.all_clips)

    @staticmethod
    def _wait_worker(worker: Optional[QThread], timeout_ms: int = 8000) -> None:
        if worker is None:
            return
        try:
            if worker.isRunning():
                if hasattr(worker, "cancel"):
                    worker.cancel()
                worker.wait(timeout_ms)
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        self.inspector.stop_playback()
        self._flush_cache_now()
        for w in (
            self._scan_worker,
            self._drop_worker,
            self._vlm_worker,
            self._trim_worker,
            self._render_worker,
            self._stereo_worker,
            self._update_check_worker,
        ):
            self._wait_worker(w, timeout_ms=4000)
        super().closeEvent(event)

    def _on_clip_selected(self, item: VideoAnalysisResult) -> None:
        self.inspector.load_clip(item, autoplay=False)

    def _set_clip_decision(self, item: VideoAnalysisResult, dec: ClipDecision) -> None:
        item.decision = dec
        self.grid.refresh_current()
        self.inspector.load_clip(item, autoplay=False)
        self._update_counts()
        self._save_cache()

    def _set_clip_rating(self, item: VideoAnalysisResult, stars: int) -> None:
        item.rating = max(0, min(5, int(stars)))
        self.grid.refresh_current()
        self.sequence_panel.refresh_list()
        if self.inspector._current_item is item:
            self.inspector._refresh_stars_ui(item.rating)
        self._save_cache()

    def _on_clip_edited(self, item: VideoAnalysisResult) -> None:
        self.grid.refresh_current()
        self.sequence_panel.refresh_list()
        self._save_cache()

    def _pick_all_filtered(self) -> None:
        if not self.filtered_clips:
            return
        for c in self.filtered_clips:
            c.decision = ClipDecision.PICKED
        self.grid.set_clips(self.filtered_clips)
        self._update_counts()
        self._save_cache()

    def _open_fullscreen_player(self, item: VideoAnalysisResult) -> None:
        self.inspector.stop_playback()
        pool = self.sequence_panel.clips() if self.center_stack.currentIndex() == 1 else self.filtered_clips
        if not pool:
            pool = [item]
        try:
            idx = pool.index(item)
        except ValueError:
            idx = 0
        dlg = VideoPlayerDialog(pool, start_index=idx, parent=self)
        dlg.decision_changed.connect(self._set_clip_decision)
        dlg.rating_changed.connect(self._set_clip_rating)
        dlg.clip_edited.connect(self._on_clip_edited)
        dlg.exec()
        self.inspector.load_clip(item, autoplay=False)

    # ==================== STORYBOARD SEQUENCE & DIRECT TRIM ====================
    def _add_clips_to_sequence(self, clips: List[VideoAnalysisResult]) -> None:
        if not clips:
            return
        added = self.sequence_panel.add_clips(clips, deduplicate=True)
        self._update_counts()
        self._save_cache()
        if added > 0:
            self.statusBar().showMessage(f"Đã thêm {added} clip vào Timeline Sắp xếp & Dựng cắt.", 3000)

    def _load_picked_to_sequence(self) -> None:
        picked = [c for c in self.all_clips if c.decision == ClipDecision.PICKED]
        if not picked:
            QMessageBox.information(self, "Chưa có clip Đã Chọn", "Hãy nhấn Space / Chọn các clip ưng ý trước.")
            return
        self.sequence_panel.add_clips(picked, deduplicate=True)
        self._update_counts()
        self._save_cache()

    def _load_high_stars_to_sequence(self) -> None:
        starred = sorted([c for c in self.all_clips if c.rating >= 4], key=lambda x: (-x.rating, -x.overall_score))
        if not starred:
            QMessageBox.information(self, "Chưa có clip 4★–5★", "Hãy chấm 4★ hoặc 5★ (phím 4 / 5) cho các clip nổi bật trước.")
            return
        self.sequence_panel.add_clips(starred, deduplicate=True)
        self._update_counts()
        self._save_cache()

    def _on_sequence_changed(self, seq_clips: List[VideoAnalysisResult]) -> None:
        in_seq = {c.file_path for c in seq_clips}
        for c in self.all_clips:
            if c.file_path not in in_seq:
                c.custom_order = 0
        self._update_counts()
        self._save_cache()

    def _export_single_trim_dialog(self, item: VideoAnalysisResult) -> None:
        menu = QMenu(self)
        act_lossless = menu.addAction(
            f"⚡ Cắt Lossless giữ nguyên chất lượng gốc ({item.trim_in_sec:.1f}s → {item.effective_out_sec:.1f}s) — Siêu nhanh"
        )
        act_accurate = menu.addAction(
            f"🎯 Cắt chuẩn từng khung hình GPU NVENC/H.264 ({item.trim_in_sec:.1f}s → {item.effective_out_sec:.1f}s)"
        )
        chosen = menu.exec(self.inspector.btn_cut_export.mapToGlobal(self.inspector.btn_cut_export.rect().topLeft()))
        if not chosen:
            return
        lossless = chosen == act_lossless
        ext = item.file_path.suffix if lossless else ".mp4"
        default_name = f"{item.file_path.stem}_cut_{int(item.trim_in_sec)}s_{int(item.effective_out_sec)}s{ext}"
        fp, _ = QFileDialog.getSaveFileName(
            self, "Lưu đoạn video đã cắt", str(item.file_path.parent / default_name), f"Video (*{ext});;MP4 (*.mp4)"
        )
        if not fp:
            return

        self.inspector.stop_playback()
        dlg = ProgressDialog("Đang cắt video trực tiếp bằng FFmpeg...", self)
        dlg.update_progress(1, 2, f"Đang xuất: {Path(fp).name}")
        self._trim_worker = TrimWorker(item, Path(fp), lossless=lossless, use_gpu=self.settings.use_gpu, ffmpeg=self.hardware.ffmpeg_path)

        def on_done(ok: bool, msg: str) -> None:
            dlg.accept()
            if ok:
                QMessageBox.information(self, "Cắt video thành công", f"{msg}\n\nĐường dẫn: {fp}")
            else:
                QMessageBox.critical(self, "Lỗi cắt video", msg)

        self._trim_worker.finished_trim.connect(on_done)
        self._trim_worker.start()
        dlg.exec()
        self._wait_worker(self._trim_worker)

    def _render_sequence_dialog(self, clips: List[VideoAnalysisResult], width: int, height: int, fps: float) -> None:
        if not clips:
            QMessageBox.information(self, "Timeline trống", "Hãy thêm ít nhất 1 clip vào bàn sắp xếp trước.")
            return
        default_dir = str(self.current_folder or Path.home())
        fp, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu Video dựng ghép (.mp4)",
            str(Path(default_dir) / "VideoPickLab_RoughCut.mp4"),
            "MP4 Video (*.mp4)",
        )
        if not fp:
            return

        self.inspector.stop_playback()
        dlg = ProgressDialog(f"Đang render ghép {len(clips)} clip ({width}×{height} @ {fps:.0f}fps)...", self)
        self._render_worker = SequenceRenderWorker(
            clips, Path(fp), width, height, fps, use_gpu=self.settings.use_gpu, ffmpeg=self.hardware.ffmpeg_path
        )
        self._render_worker.progress.connect(dlg.update_progress)

        def on_done(ok: bool, msg: str) -> None:
            dlg.accept()
            if ok:
                QMessageBox.information(self, "Render dựng ghép hoàn tất", f"{msg}\n\nFile: {fp}")
            else:
                QMessageBox.critical(self, "Lỗi render video", msg)

        self._render_worker.finished_render.connect(on_done)
        self._render_worker.start()
        dlg.exec()
        self._wait_worker(self._render_worker)

    # ==================== DIRECT DRAG & DROP (ZERO FULL RELOAD!) ====================
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if has_droppable_media(event.mimeData(), allow_videos=True, allow_photos=True, allow_folders=True):
            event.acceptProposedAction()
            self.statusBar().showMessage("⬇ Thả file Video / Ảnh / Thư mục vào đây để thêm ngay (không cần quét lại thư mục)...", 4000)
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        payload = extract_dropped_payload(
            event.mimeData(),
            expand_folders=True,
            recursive=self.settings.recursive_scan,
            skip_proxies=self.settings.skip_proxy_files,
        )
        if payload.is_empty:
            event.ignore()
            return
        event.acceptProposedAction()
        self.handle_dropped_paths(payload.videos, payload.photos, payload.folders)

    def handle_dropped_paths(
        self,
        video_files: List[Path],
        photo_files: List[Path],
        folders: Optional[List[Path]] = None,
    ) -> None:
        """
        Handle external file/folder drops instantaneously without rescanning already-loaded clips!
        - Dropped Video files -> incrementally analyze ONLY new clips & append to current workspace
        - Dropped Photo files -> open directly in Batch Photo Studio pre-loaded with those photos
        """
        folders = folders or []

        # 1. Incremental Video Drop (NO reload of existing clips!)
        if video_files:
            existing_map = {}
            for c in self.all_clips:
                try:
                    existing_map[c.file_path.resolve()] = c
                except Exception:
                    existing_map[c.file_path] = c

            new_files: List[Path] = []
            already_present: List[VideoAnalysisResult] = []
            for vf in video_files:
                try:
                    key = vf.resolve()
                except Exception:
                    key = vf
                if key in existing_map:
                    already_present.append(existing_map[key])
                else:
                    new_files.append(vf)

            if self.current_folder is None:
                self.current_folder = folders[0] if folders else video_files[0].parent
                self.lbl_folder.setText(str(self.current_folder))
                self.btn_rescan.setEnabled(True)

            if new_files:
                self._append_dropped_videos(new_files, add_to_seq=(self.center_stack.currentIndex() == 1))
            elif already_present:
                self._focus_clip_in_grid(already_present[0])
                self.statusBar().showMessage(f"Clip '{already_present[0].filename}' đã có sẵn — đã chọn ngay (không cần tải lại).", 4000)

        # 2. Dropped Photo files -> open Batch Photo Studio directly with those photos!
        if photo_files:
            self._open_photo_studio(initial_paths=photo_files)

    def _append_dropped_videos(self, new_files: List[Path], add_to_seq: bool = False) -> None:
        dlg = ProgressDialog(f"Đang nạp nhanh {len(new_files)} video kéo thả (giữ nguyên clip hiện tại)...", self)
        self._drop_worker = DropAnalyzeWorker(self.pipeline, new_files)
        self._drop_worker.progress.connect(dlg.update_progress)
        dlg.cancel_requested.connect(self._drop_worker.cancel)

        def on_done(new_results: List[VideoAnalysisResult]) -> None:
            dlg.accept()
            if not new_results:
                return
            self.all_clips.extend(new_results)
            if add_to_seq:
                self.sequence_panel.add_clips(new_results, deduplicate=True)
            self.sidebar.populate_from_results(self.all_clips)
            self._apply_filters()
            self._focus_clip_in_grid(new_results[0])
            self._save_cache()
            self.statusBar().showMessage(
                f"✓ Đã thêm nhanh {len(new_results)} video kéo thả (tổng {len(self.all_clips)} clip — không cần quét lại thư mục).",
                5000,
            )

        def on_fail(err: str) -> None:
            dlg.reject()
            QMessageBox.critical(self, "Lỗi nạp video kéo thả", err)

        self._drop_worker.finished_drop.connect(on_done)
        self._drop_worker.failed.connect(on_fail)
        self._drop_worker.start()
        dlg.exec()
        self._wait_worker(self._drop_worker)

    def _focus_clip_in_grid(self, target: VideoAnalysisResult) -> None:
        try:
            row = self.filtered_clips.index(target)
        except ValueError:
            row = -1
        if row >= 0:
            idx = self.grid.video_model.index(row, 0)
            self.grid.setCurrentIndex(idx)
            self.grid.scrollTo(idx)
        self.inspector.load_clip(target, autoplay=False)

    # ==================== BATCH PHOTO STUDIO (RAW / HEIC / GRID-HORIZ-VERT / ROTATE 90) ====================
    def _open_photo_studio(self, initial_paths: Optional[List[Path]] = None) -> None:
        self.inspector.stop_playback()
        start_dir = initial_paths[0].parent if initial_paths else self.current_folder
        dlg = PhotoStudioDialog(default_dir=start_dir, initial_paths=initial_paths, parent=self)

        def _handoff_to_color(photo_items, current_photo) -> None:
            cdlg = ColorMatchStudioDialog(
                clips=[],
                initial_clip=None,
                ffmpeg_path=self.hardware.ffmpeg_path,
                ffprobe_path=self.hardware.ffprobe_path,
                default_dir=dlg.default_dir,
                photo_items=photo_items,
                initial_photo=current_photo,
                parent=dlg,
            )
            cdlg.exec()

        dlg.open_color_match_requested.connect(_handoff_to_color)
        dlg.exec()

    # ==================== MONO -> STEREO AUDIO CONVERTER ====================
    def _mono_stereo_menu(self) -> None:
        mono_clips = [c for c in self.all_clips if c.needs_stereo_fix]
        sel_audio = [c for c in self.grid.selected_clips() if c.metadata.has_audio]
        menu = QMenu(self)
        act_batch = menu.addAction(
            f"🎧 Convert hàng loạt tất cả {len(mono_clips)} clip Mono / Lệch kênh → Stereo..."
            if mono_clips
            else "🎧 Không phát hiện clip Mono / Lệch kênh nào"
        )
        act_batch.setEnabled(bool(mono_clips))

        act_filter = menu.addAction(f"🔍 Lọc chỉ hiện {len(mono_clips)} clip Mono / Lệch kênh trên lưới")
        act_filter.setEnabled(bool(mono_clips))

        menu.addSeparator()
        act_sel = menu.addAction(
            f"🎬 Convert {len(sel_audio)} clip đang chọn sang Stereo..."
            if sel_audio
            else "🎬 Convert clip đang chọn (chưa chọn clip có âm thanh)"
        )
        act_sel.setEnabled(bool(sel_audio))

        chosen = menu.exec(self.btn_mono_stereo.mapToGlobal(self.btn_mono_stereo.rect().topLeft()))
        if not chosen:
            return
        if chosen == act_filter:
            idx = self.sidebar.combo_audio.findData("mono_fix")
            if idx >= 0:
                self.sidebar.combo_audio.setCurrentIndex(idx)
            self._switch_tab("all")
        elif chosen == act_batch:
            self._run_stereo_convert_dialog(mono_clips)
        elif chosen == act_sel:
            self._run_stereo_convert_dialog(sel_audio)

    def _open_stereo_convert_single(self, item: VideoAnalysisResult) -> None:
        if not item.metadata.has_audio:
            QMessageBox.information(self, "Không có âm thanh", f"Video '{item.filename}' không có track âm thanh.")
            return
        self._run_stereo_convert_dialog([item])

    def _run_stereo_convert_dialog(self, clips: List[VideoAnalysisResult]) -> None:
        if not clips:
            return
        dlg = StereoConvertDialog(clips=clips, default_dir=self.current_folder, parent=self)
        if not dlg.exec():
            return
        mode, loudnorm, replace_in_place, target_path = dlg.get_config()

        self.inspector.stop_playback()
        prog = ProgressDialog(f"Đang convert âm thanh {len(clips)} video sang Stereo...", self)
        self._stereo_worker = StereoConvertWorker(
            clips=clips,
            conversion_mode=mode,
            normalize_loudness=loudnorm,
            replace_in_place=replace_in_place,
            target_path=target_path,
            ffmpeg_path=self.hardware.ffmpeg_path,
            ffprobe_path=self.hardware.ffprobe_path,
        )
        self._stereo_worker.progress.connect(prog.update_progress)

        def on_done(ok: bool, msg: str, updated_items: list) -> None:
            prog.accept()
            if updated_items:
                self._save_cache()
                self._apply_filters()
                if self.inspector._current_item in updated_items:
                    self.inspector.load_clip(self.inspector._current_item, autoplay=False)
            if ok:
                QMessageBox.information(self, "Convert Stereo thành công", msg)
            else:
                QMessageBox.critical(self, "Lỗi Convert Stereo", msg)

        self._stereo_worker.finished_convert.connect(on_done)
        self._stereo_worker.start()
        prog.exec()
        self._wait_worker(self._stereo_worker)

    # ==================== COLOR MATCH / FAKE MAU AI STUDIO ====================
    def _open_color_match_studio(self, initial_clip: Optional[VideoAnalysisResult] = None) -> None:
        targets = self._resolve_action_targets(prefer_picked=True)
        if not targets:
            targets = list(self.all_clips)
        self.inspector.stop_playback()
        cur = initial_clip or (
            self.inspector._current_item
            if (self.inspector._current_item and self.inspector._current_item in targets)
            else (targets[0] if targets else None)
        )
        dlg = ColorMatchStudioDialog(
            clips=targets,
            initial_clip=cur,
            ffmpeg_path=self.hardware.ffmpeg_path,
            ffprobe_path=self.hardware.ffprobe_path,
            default_dir=self.current_folder,
            parent=self,
        )
        dlg.exec()

    # ==================== NLE ROUND-TRIP HUB (PREMIERE <-> RESOLVE) ====================
    def _open_nle_roundtrip_hub(self) -> None:
        targets = self._resolve_action_targets(prefer_picked=True)
        dlg = NLERoundTripDialog(
            export_clips=targets,
            all_folder_clips=self.all_clips,
            default_dir=self.current_folder,
            parent=self,
        )
        dlg.timeline_synced.connect(self._on_nle_timeline_synced)
        dlg.exec()

    def _on_nle_timeline_synced(self, summary: NLEImportSummary) -> None:
        if summary.ordered_clips:
            self.sequence_panel.clear_sequence()
            self.sequence_panel.add_clips(summary.ordered_clips, deduplicate=False)
        self._save_cache()
        self._apply_filters()
        self._switch_tab("sequence")

    # ==================== AUTO-UPDATE VIA GITHUB RELEASES ====================
    def _silent_check_updates(self) -> None:
        repo = normalize_github_repo(self.settings.github_repo or DEFAULT_GITHUB_REPO)
        if not repo:
            return
        self._update_check_worker = UpdateCheckWorker(repo)
        self._update_check_worker.finished_check.connect(self._on_silent_update_checked)
        self._update_check_worker.start()

    def _on_silent_update_checked(self, info: UpdateInfo) -> None:
        if info.error or not info.has_update:
            return
        self._pending_update_info = info
        self.btn_update.setText(f"⬇ Có bản mới v{info.latest_version}")
        self.btn_update.setStyleSheet(
            "background:#059669; border:1px solid #34D399; color:#FFFFFF; font-weight:700;"
        )
        if info.latest_version != self.settings.skipped_update_version:
            dlg = UpdateDialog(self.settings, initial_info=info, parent=self)
            dlg.exec()

    def _open_update_dialog(self) -> None:
        dlg = UpdateDialog(self.settings, initial_info=self._pending_update_info, parent=self)
        dlg.exec()

    # ==================== SETTINGS & OLLAMA VLM ====================
    def _open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self.hardware, self)
        if dlg.exec():
            for c in self.all_clips:
                evaluate_scores_and_tags(c, self.settings)
            self._save_cache()
            self._apply_filters()

    def _vlm_batch_current(self) -> None:
        targets = self.grid.selected_clips()
        if len(targets) <= 1:
            targets = self.filtered_clips[:20]
        if not targets:
            QMessageBox.information(self, "Chưa có clip", "Hãy quét thư mục video trước.")
            return
        ans = QMessageBox.question(
            self,
            "Chấm lại bằng Local Ollama VLM",
            f"Gửi contact-sheet 4 khung hình của {len(targets)} clip tới Ollama ({self.settings.ollama_model})?\n"
            f"URL: {self.settings.ollama_url}",
        )
        if ans == QMessageBox.Yes:
            self._run_vlm(targets)

    def _run_vlm(self, targets: List[VideoAnalysisResult]) -> None:
        dlg = ProgressDialog(f"Ollama VLM ({self.settings.ollama_model}) đang chấm điểm...", self)
        self._vlm_worker = VLMWorker(targets, self.settings.ollama_url, self.settings.ollama_model)
        self._vlm_worker.progress.connect(dlg.update_progress)
        dlg.cancel_requested.connect(self._vlm_worker.cancel)

        def on_done(ok: int, err: int) -> None:
            dlg.accept()
            self._save_cache()
            self.grid.refresh_current()
            if targets:
                self.inspector.load_clip(targets[0], autoplay=False)
            QMessageBox.information(
                self,
                "Hoàn tất Ollama VLM",
                f"Đã kiểm tra thành công: {ok} clip.\nLỗi kết nối/model: {err} clip.",
            )

        self._vlm_worker.finished_vlm.connect(on_done)
        self._vlm_worker.start()
        dlg.exec()
        self._wait_worker(self._vlm_worker)

    # ==================== ACTIONS: TRASH / COPY / ORGANIZE / EXPORT ====================
    def _resolve_action_targets(self, prefer_picked: bool = True) -> List[VideoAnalysisResult]:
        if self.center_stack.currentIndex() == 1 and self.sequence_panel.count() > 0:
            return self.sequence_panel.clips()
        if prefer_picked:
            picked = [c for c in self.all_clips if c.decision == ClipDecision.PICKED]
            if picked:
                return picked
        sel = self.grid.selected_clips()
        return sel if len(sel) > 1 else list(self.filtered_clips)

    def _trash_rejected_or_selected(self) -> None:
        rejected = [c for c in self.all_clips if c.decision == ClipDecision.REJECTED]
        if rejected:
            targets = rejected
            label = f"{len(targets)} clip đã gắn nhãn LOẠI (✕)"
        elif self.criteria.tab_mode == "bad" and self.filtered_clips:
            targets = list(self.filtered_clips)
            label = f"{len(targets)} clip trong danh sách LỖI đang hiển thị"
        else:
            targets = self.grid.selected_clips()
            label = f"{len(targets)} clip đang chọn"

        if not targets:
            QMessageBox.information(self, "Chưa có clip", "Hãy gắn nhãn Loại (X) hoặc mở tab Clip Lỗi trước.")
            return

        ans = QMessageBox.warning(
            self,
            "Xác nhận đưa vào Thùng rác (An toàn)",
            f"Bạn muốn chuyển {label} (kèm file XML sidecar nếu có) vào Thùng rác Windows?\n\n"
            "File không bị xóa vĩnh viễn và sẽ có file Log ghi lại danh sách.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return

        self.inspector.stop_playback()
        ok, errs, log_path = move_to_trash(targets, log_dir=self.current_folder)
        trashed_set = {t.file_path for t in targets if not t.file_path.exists()}
        self.all_clips = [c for c in self.all_clips if c.file_path not in trashed_set]
        self.sequence_panel.remove_missing({c.file_path for c in self.all_clips})
        self._save_cache()
        self.sidebar.populate_from_results(self.all_clips)
        self._apply_filters()

        msg = f"Đã chuyển an toàn {ok} clip vào Thùng rác."
        if log_path:
            msg += f"\nFile Log: {log_path.name}"
        if errs:
            msg += f"\nLỗi ({len(errs)}): " + "; ".join(errs[:3])
        QMessageBox.information(self, "Hoàn tất Thùng rác", msg)

    def _copy_or_move_menu(self) -> None:
        targets = self._resolve_action_targets(prefer_picked=True)
        if not targets:
            QMessageBox.information(self, "Chưa có clip", "Không có clip nào để sao chép/di chuyển.")
            return
        menu = QMenu(self)
        act_copy = menu.addAction(f"📋 Sao chép (Copy) {len(targets)} clip sang thư mục khác...")
        act_move = menu.addAction(f"✂ Di chuyển (Move) {len(targets)} clip sang thư mục khác...")
        chosen = menu.exec(self.btn_copy_move.mapToGlobal(self.btn_copy_move.rect().topLeft()))
        if not chosen:
            return
        move_mode = chosen == act_move
        dest = QFileDialog.getExistingDirectory(self, "Chọn thư mục đích", str(self.current_folder or Path.home()))
        if not dest:
            return
        self.inspector.stop_playback()
        ok, errs = copy_or_move_clips(targets, Path(dest), move=move_mode)
        if move_mode:
            moved_set = {t.file_path for t in targets if not t.file_path.exists()}
            self.all_clips = [c for c in self.all_clips if c.file_path not in moved_set]
            self.sequence_panel.remove_missing({c.file_path for c in self.all_clips})
            self._apply_filters()
        QMessageBox.information(
            self,
            "Hoàn tất",
            f"Đã {'di chuyển' if move_mode else 'sao chép'} {ok}/{len(targets)} clip sang:\n{dest}"
            + (f"\nLỗi: {len(errs)}" if errs else ""),
        )

    def _auto_organize_menu(self) -> None:
        targets = list(self.filtered_clips) if self.filtered_clips else list(self.all_clips)
        if not targets:
            QMessageBox.information(self, "Chưa có clip", "Hãy quét thư mục video trước.")
            return
        menu = QMenu(self)
        a_qual_copy = menu.addAction(f"Copy phân loại theo Chất lượng (_Picked / _Best / _Shaky / _Blur...) [{len(targets)} clip]")
        a_prof_copy = menu.addAction(f"Copy phân loại theo Camera Color Profile (S-Log3 / C-Log3 / D-Log / Rec.709...) [{len(targets)} clip]")
        a_res_copy = menu.addAction(f"Copy phân loại theo Độ phân giải & FPS (4K_60fps / 1080p_24fps...) [{len(targets)} clip]")
        menu.addSeparator()
        a_qual_move = menu.addAction(f"✂ Move phân loại theo Chất lượng [{len(targets)} clip]")
        a_prof_move = menu.addAction(f"✂ Move phân loại theo Camera Color Profile [{len(targets)} clip]")

        chosen = menu.exec(self.btn_organize.mapToGlobal(self.btn_organize.rect().topLeft()))
        if not chosen:
            return
        mode = "quality"
        move_mode = False
        if chosen in (a_prof_copy, a_prof_move):
            mode = "profile"
        elif chosen == a_res_copy:
            mode = "resolution_fps"
        if chosen in (a_qual_move, a_prof_move):
            move_mode = True

        dest = QFileDialog.getExistingDirectory(
            self, "Chọn thư mục gốc để tạo các thư mục con phân loại", str(self.current_folder or Path.home())
        )
        if not dest:
            return
        self.inspector.stop_playback()
        ok, errs = auto_organize_subfolders(targets, Path(dest), mode=mode, move=move_mode)
        QMessageBox.information(
            self,
            "Hoàn tất phân loại tự động",
            f"Đã phân loại {ok}/{len(targets)} clip vào các thư mục con trong:\n{dest}"
            + (f"\nLỗi: {len(errs)}" if errs else ""),
        )

    def _export_xml_for_items(self, targets: List[VideoAnalysisResult]) -> None:
        if not targets:
            QMessageBox.information(self, "Trống", "Chưa có clip nào để xuất XML.")
            return
        default_dir = str(self.current_folder or Path.home())
        fp, _ = QFileDialog.getSaveFileName(self, "Lưu Premiere/Resolve XML", str(Path(default_dir) / "VideoPickLab_Selects.xml"), "FCP7 XML (*.xml)")
        if fp:
            export_fcp7_xml(targets, Path(fp))
            QMessageBox.information(self, "Đã xuất XML", f"Đã lưu XML (kèm đúng thứ tự, điểm cắt In/Out & Marker Feedback):\n{fp}")

    def _export_edl_for_items(self, targets: List[VideoAnalysisResult]) -> None:
        if not targets:
            QMessageBox.information(self, "Trống", "Chưa có clip nào để xuất EDL.")
            return
        default_dir = str(self.current_folder or Path.home())
        fp, _ = QFileDialog.getSaveFileName(self, "Lưu EDL", str(Path(default_dir) / "VideoPickLab_Selects.edl"), "EDL (*.edl)")
        if fp:
            export_edl(targets, Path(fp))
            QMessageBox.information(self, "Đã xuất EDL", f"Đã lưu file EDL:\n{fp}")

    def _export_feedback_for_items(self, targets: List[VideoAnalysisResult]) -> None:
        if not targets:
            QMessageBox.information(self, "Trống", "Chưa có clip nào để xuất bảng Feedback.")
            return
        default_dir = str(self.current_folder or Path.home())
        fp, _ = QFileDialog.getSaveFileName(
            self, "Lưu bảng Ghi chú & Feedback", str(Path(default_dir) / "VideoPickLab_Feedback.md"), "Markdown (*.md);;Text (*.txt)"
        )
        if fp:
            export_feedback_report(targets, Path(fp))
            QMessageBox.information(self, "Đã xuất bảng Feedback", f"Đã lưu bảng ghi chú & feedback:\n{fp}")

    def _export_menu(self) -> None:
        targets = self._resolve_action_targets(prefer_picked=True)
        if not targets:
            QMessageBox.information(self, "Chưa có clip", "Không có clip nào để xuất.")
            return
        menu = QMenu(self)
        a_xml = menu.addAction(f"🎬 Xuất Premiere / DaVinci XML (kèm điểm cắt & Feedback Markers) [{len(targets)} clip]")
        a_edl = menu.addAction(f"🎞 Xuất CMX 3600 EDL (kèm điểm cắt & ghi chú) [{len(targets)} clip]")
        a_fb = menu.addAction(f"📝 Xuất bảng Ghi chú & Feedback chi tiết (.md / .txt) [{len(targets)} clip]")
        a_csv = menu.addAction(f"📊 Xuất báo cáo Excel đầy đủ CSV (Sao · Trim · Feedback · AI) [{len(targets)} clip]")
        a_txt = menu.addAction(f"📄 Xuất danh sách đường dẫn TXT [{len(targets)} clip]")

        chosen = menu.exec(self.btn_export.mapToGlobal(self.btn_export.rect().topLeft()))
        if not chosen:
            return
        default_dir = str(self.current_folder or Path.home())

        if chosen == a_xml:
            self._export_xml_for_items(targets)
        elif chosen == a_edl:
            self._export_edl_for_items(targets)
        elif chosen == a_fb:
            self._export_feedback_for_items(targets)
        elif chosen == a_csv:
            fp, _ = QFileDialog.getSaveFileName(self, "Lưu báo cáo CSV", str(Path(default_dir) / "VideoPickLab_Report.csv"), "CSV (*.csv)")
            if fp:
                export_csv_report(targets, Path(fp))
                QMessageBox.information(self, "Đã xuất CSV", f"Đã lưu báo cáo Excel CSV:\n{fp}")
        elif chosen == a_txt:
            fp, _ = QFileDialog.getSaveFileName(self, "Lưu danh sách TXT", str(Path(default_dir) / "VideoPickLab_List.txt"), "Text (*.txt)")
            if fp:
                export_txt_list(targets, Path(fp))
                QMessageBox.information(self, "Đã xuất TXT", f"Đã lưu danh sách file:\n{fp}")
