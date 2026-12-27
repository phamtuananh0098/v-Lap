"""Left-side Dynamic Multi-Criteria Filter Sidebar.

Supports instant zero-rescan filtering across:
- Local AI Semantic Search (VI + EN via OpenCLIP embeddings) & filename search
- Camera Color Profiles (S-Log3, C-Log3, D-Log M, V-Log, N-Log, F-Log, Apple Log, HLG, PQ, Rec.709...)
- Profile Families (Log, HLG, PQ/HDR10, Rec.709, Flat/Cine, Cinema RAW)
- Camera Brand, Resolution, Orientation, FPS, Bit-Depth (10-bit+), Duration range
- Technical/Audio/Face defects & AI Scene Tags
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Set

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.models import FilterCriteria, ProfileFamily, VideoAnalysisResult, VideoBadReason


class FilterSidebar(QFrame):
    filters_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SidebarFrame")
        self.setMinimumWidth(265)
        self.setMaximumWidth(315)
        self._suppress = False

        # Debounce timer for search box
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(220)
        self._search_timer.timeout.connect(self._emit_changed)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        # Header + Reset
        hrow = QHBoxLayout()
        lbl = QLabel("BỘ LỌC ĐA TIÊU CHÍ")
        lbl.setStyleSheet("font-size:12px; font-weight:700; color:#F9FAFB; letter-spacing:0.6px;")
        self.btn_reset = QPushButton("Đặt lại")
        self.btn_reset.setFixedHeight(26)
        self.btn_reset.clicked.connect(self.reset_filters)
        hrow.addWidget(lbl)
        hrow.addStretch()
        hrow.addWidget(self.btn_reset)
        outer.addLayout(hrow)

        # Search bar (AI Semantic + Text)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("🔍 Tìm cảnh AI (VD: cô dâu, drone, S-Log3)...")
        self.search_input.textChanged.connect(lambda: self._search_timer.start())
        outer.addWidget(self.search_input)

        self.chk_ai_search = QCheckBox("Bật tìm kiếm ngữ nghĩa Local AI (CLIP)")
        self.chk_ai_search.setChecked(True)
        self.chk_ai_search.stateChanged.connect(self._emit_changed)
        outer.addWidget(self.chk_ai_search)

        # Scroll area for all filter groups
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        self.lay = QVBoxLayout(inner)
        self.lay.setContentsMargins(2, 4, 4, 12)
        self.lay.setSpacing(6)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

        # --- 0. STAR RATING, NOTES & TRIM FILTERS ---
        self._add_section("★ ĐÁNH GIÁ SAO, GHI CHÚ & CẮT")
        self.combo_rating = QComboBox()
        self.combo_rating.addItem("Đánh giá sao: Tất cả", 0)
        self.combo_rating.addItem("★ 1 sao trở lên", 1)
        self.combo_rating.addItem("★★ 2 sao trở lên", 2)
        self.combo_rating.addItem("★★★ 3 sao trở lên", 3)
        self.combo_rating.addItem("★★★★ 4 sao trở lên", 4)
        self.combo_rating.addItem("★★★★★ 5 sao", 5)
        self.combo_rating.currentIndexChanged.connect(self._emit_changed)
        self.lay.addWidget(self.combo_rating)

        self.chk_only_notes = QCheckBox("Chỉ hiện clip có Ghi chú / Feedback")
        self.chk_only_notes.stateChanged.connect(self._emit_changed)
        self.lay.addWidget(self.chk_only_notes)

        self.chk_only_trimmed = QCheckBox("Chỉ hiện clip đã đặt điểm cắt (In/Out)")
        self.chk_only_trimmed.stateChanged.connect(self._emit_changed)
        self.lay.addWidget(self.chk_only_trimmed)

        # --- 1. CAMERA COLOR PROFILE (Dynamic from scanned folder!) ---
        self._add_section("🎨 CAMERA COLOR PROFILE")
        self.profile_family_box = QVBoxLayout()
        self.profile_family_checks: Dict[str, QCheckBox] = {}
        self.lay.addLayout(self.profile_family_box)

        self.profile_name_box = QVBoxLayout()
        self.profile_name_checks: Dict[str, QCheckBox] = {}
        self.lbl_no_profiles = QLabel("Quét thư mục để hiện Profile máy quay")
        self.lbl_no_profiles.setStyleSheet("color:#6B7280; font-size:11px;")
        self.profile_name_box.addWidget(self.lbl_no_profiles)
        self.lay.addLayout(self.profile_name_box)

        # --- 2. CAMERA MAKE / BIT DEPTH ---
        self._add_section("📷 HÃNG MÁY & BIT-DEPTH")
        self.combo_make = QComboBox()
        self.combo_make.addItem("Tất cả hãng máy", "")
        self.combo_make.currentIndexChanged.connect(self._emit_changed)
        self.lay.addWidget(self.combo_make)

        self.chk_10bit = QCheckBox("Chỉ lấy source 10-bit trở lên (10/12-bit)")
        self.chk_10bit.stateChanged.connect(self._emit_changed)
        self.lay.addWidget(self.chk_10bit)

        # --- 3. METADATA (Resolution, Orientation, FPS, Duration) ---
        self._add_section("🎞 THÔNG SỐ FILE (METADATA)")
        self.res_checks: Dict[str, QCheckBox] = {}
        res_row = QHBoxLayout()
        for r in ("8K", "6K", "4K", "1080p", "720p"):
            cb = QCheckBox(r)
            cb.stateChanged.connect(self._emit_changed)
            self.res_checks[r] = cb
            res_row.addWidget(cb)
        self.lay.addLayout(res_row)

        self.combo_orient = QComboBox()
        self.combo_orient.addItem("Tất cả tỉ lệ (Ngang/Dọc)", "")
        self.combo_orient.addItem("Ngang (Landscape)", "Ngang (Landscape)")
        self.combo_orient.addItem("Dọc (Portrait / Reels)", "Dọc (Portrait)")
        self.combo_orient.addItem("Vuông (Square)", "Vuông (Square)")
        self.combo_orient.currentIndexChanged.connect(self._emit_changed)
        self.lay.addWidget(self.combo_orient)

        self.fps_checks: Dict[str, QCheckBox] = {}
        fps_row1 = QHBoxLayout()
        fps_row2 = QHBoxLayout()
        for idx, fb in enumerate(("24fps", "25fps", "30fps", "50/60fps", "100/120fps+")):
            cb = QCheckBox(fb)
            cb.stateChanged.connect(self._emit_changed)
            self.fps_checks[fb] = cb
            (fps_row1 if idx < 3 else fps_row2).addWidget(cb)
        self.lay.addLayout(fps_row1)
        self.lay.addLayout(fps_row2)

        dur_row = QHBoxLayout()
        self.spin_min_dur = QDoubleSpinBox()
        self.spin_min_dur.setRange(0.0, 36000.0)
        self.spin_min_dur.setPrefix("Từ ")
        self.spin_min_dur.setSuffix("s")
        self.spin_min_dur.valueChanged.connect(self._emit_changed)
        self.spin_max_dur = QDoubleSpinBox()
        self.spin_max_dur.setRange(0.0, 36000.0)
        self.spin_max_dur.setPrefix("Đến ")
        self.spin_max_dur.setSuffix("s")
        self.spin_max_dur.setSpecialValueText("Không giới hạn")
        self.spin_max_dur.valueChanged.connect(self._emit_changed)
        dur_row.addWidget(self.spin_min_dur)
        dur_row.addWidget(self.spin_max_dur)
        self.lay.addLayout(dur_row)

        # --- 4. AUDIO & FACES ---
        self._add_section("🎙 ÂM THANH & KHUÔN MẶT (AI)")
        self.combo_audio = QComboBox()
        self.combo_audio.addItem("Âm thanh: Tất cả", "any")
        self.combo_audio.addItem("🎧 Mono / Lệch 1 bên (Cần đổi Stereo)", "mono_fix")
        self.combo_audio.addItem("🎧 Stereo chuẩn (2ch+)", "stereo_ok")
        self.combo_audio.addItem("🎤 Có giọng nói (Speech VAD)", "speech")
        self.combo_audio.addItem("✅ Âm thanh sạch (Không ồn/vỡ)", "clean")
        self.combo_audio.addItem("🔇 Im lặng / Không có tiếng", "silent")
        self.combo_audio.addItem("⚠ Bị vỡ tiếng (Clipping)", "clipping")
        self.combo_audio.addItem("⚠ Bị ồn / Gió mạnh", "noisy")
        self.combo_audio.currentIndexChanged.connect(self._emit_changed)
        self.lay.addWidget(self.combo_audio)

        self.combo_faces = QComboBox()
        self.combo_faces.addItem("Khuôn mặt: Tất cả", "any")
        self.combo_faces.addItem("👤 Có người / Khuôn mặt", "has_face")
        self.combo_faces.addItem("🌄 Không có khuôn mặt (Cảnh/B-roll)", "no_face")
        self.combo_faces.addItem("😊 Biểu cảm cười / Tươi", "smiling")
        self.combo_faces.currentIndexChanged.connect(self._emit_changed)
        self.lay.addWidget(self.combo_faces)

        # --- 5. MIN QUALITY SCORE ---
        self._add_section("⭐ ĐIỂM CHẤT LƯỢNG TỐI THIỂU")
        sc_row = QHBoxLayout()
        self.slider_min_score = QSlider(Qt.Horizontal)
        self.slider_min_score.setRange(0, 95)
        self.slider_min_score.setValue(0)
        self.slider_min_score.valueChanged.connect(self._on_score_slider)
        self.lbl_min_score = QLabel("0+")
        self.lbl_min_score.setFixedWidth(34)
        sc_row.addWidget(self.slider_min_score, 1)
        sc_row.addWidget(self.lbl_min_score)
        self.lay.addLayout(sc_row)

        # --- 6. TECHNICAL DEFECTS FILTER ---
        self._add_section("⚠ LỌC THEO LOẠI LỖI")
        self.bad_checks: Dict[str, QCheckBox] = {}
        for br in (
            VideoBadReason.SEVERE_BLUR,
            VideoBadReason.SHAKY_CAMERA,
            VideoBadReason.UNDEREXPOSED,
            VideoBadReason.OVEREXPOSED,
            VideoBadReason.BLACK_FRAMES,
            VideoBadReason.FROZEN_FRAMES,
            VideoBadReason.TOO_SHORT,
            VideoBadReason.AUDIO_CLIPPING,
            VideoBadReason.AUDIO_NOISY,
        ):
            cb = QCheckBox(br.value)
            cb.stateChanged.connect(self._emit_changed)
            self.bad_checks[br.value] = cb
            self.lay.addWidget(cb)

        # --- 7. DYNAMIC AI SCENE TAGS ---
        self._add_section("🎬 CHỦ ĐỀ CẢNH (LOCAL AI TAGS)")
        self.scene_box = QVBoxLayout()
        self.scene_checks: Dict[str, QCheckBox] = {}
        self.lay.addLayout(self.scene_box)

        self.lay.addStretch()

    def _add_section(self, title: str) -> None:
        lbl = QLabel(title)
        lbl.setObjectName("SectionTitle")
        self.lay.addWidget(lbl)

    def _clear_layout(self, layout: QVBoxLayout) -> None:
        while layout.count():
            child = layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

    def populate_from_results(self, items: Sequence[VideoAnalysisResult]) -> None:
        """Dynamically populate Camera Profiles, Brands, and AI Scene Tags while preserving checked states."""
        self._suppress = True
        try:
            prev_fams = {k for k, cb in self.profile_family_checks.items() if cb.isChecked()}
            prev_profs = {k for k, cb in self.profile_name_checks.items() if cb.isChecked()}
            prev_scenes = {k for k, cb in self.scene_checks.items() if cb.isChecked()}
            prev_make = self.combo_make.currentData()

            # Profile Families
            self._clear_layout(self.profile_family_box)
            self.profile_family_checks.clear()
            fam_counts = Counter(i.metadata.camera_profile.profile_family.value for i in items)
            for fam, cnt in fam_counts.most_common():
                cb = QCheckBox(f"Nhóm {fam} ({cnt})")
                cb.setStyleSheet("font-weight:600; color:#93C5FD;")
                cb.setChecked(fam in prev_fams)
                cb.stateChanged.connect(self._emit_changed)
                self.profile_family_checks[fam] = cb
                self.profile_family_box.addWidget(cb)

            # Specific Camera Profiles (S-Log3, C-Log3, D-Log M, HLG, Rec.709...)
            self._clear_layout(self.profile_name_box)
            self.profile_name_checks.clear()
            prof_counts = Counter(i.metadata.camera_profile.profile_name for i in items)
            if not prof_counts:
                lbl = QLabel("Không có dữ liệu profile")
                lbl.setStyleSheet("color:#6B7280; font-size:11px;")
                self.profile_name_box.addWidget(lbl)
            else:
                for pname, cnt in prof_counts.most_common():
                    cb = QCheckBox(f"{pname} ({cnt})")
                    cb.setChecked(pname in prev_profs)
                    cb.stateChanged.connect(self._emit_changed)
                    self.profile_name_checks[pname] = cb
                    self.profile_name_box.addWidget(cb)

            # Camera Makes
            self.combo_make.clear()
            self.combo_make.addItem("Tất cả hãng máy", "")
            make_counts = Counter((i.metadata.camera_profile.camera_make or "Không rõ") for i in items)
            for mk, cnt in make_counts.most_common():
                self.combo_make.addItem(f"{mk} ({cnt})", mk)
            if prev_make:
                mk_idx = self.combo_make.findData(prev_make)
                if mk_idx >= 0:
                    self.combo_make.setCurrentIndex(mk_idx)

            # AI Scene Tags
            self._clear_layout(self.scene_box)
            self.scene_checks.clear()
            tag_counts = Counter(t for i in items for t in i.scene_tags)
            for tag, cnt in tag_counts.most_common(12):
                cb = QCheckBox(f"{tag} ({cnt})")
                cb.setChecked(tag in prev_scenes)
                cb.stateChanged.connect(self._emit_changed)
                self.scene_checks[tag] = cb
                self.scene_box.addWidget(cb)
        finally:
            self._suppress = False

    def reset_filters(self) -> None:
        self._suppress = True
        try:
            self.search_input.clear()
            self.chk_ai_search.setChecked(True)
            self.combo_rating.setCurrentIndex(0)
            self.chk_only_notes.setChecked(False)
            self.chk_only_trimmed.setChecked(False)
            self.chk_10bit.setChecked(False)
            self.combo_make.setCurrentIndex(0)
            self.combo_orient.setCurrentIndex(0)
            self.combo_audio.setCurrentIndex(0)
            self.combo_faces.setCurrentIndex(0)
            self.spin_min_dur.setValue(0.0)
            self.spin_max_dur.setValue(0.0)
            self.slider_min_score.setValue(0)
            self.lbl_min_score.setText("0+")
            for d in (
                self.profile_family_checks,
                self.profile_name_checks,
                self.res_checks,
                self.fps_checks,
                self.bad_checks,
                self.scene_checks,
            ):
                for cb in d.values():
                    cb.setChecked(False)
        finally:
            self._suppress = False
        self._emit_changed()

    def build_criteria(self, base: FilterCriteria) -> FilterCriteria:
        base.search_query = self.search_input.text().strip()
        base.use_ai_semantic_search = self.chk_ai_search.isChecked()
        base.profile_families = {k for k, cb in self.profile_family_checks.items() if cb.isChecked()}
        base.profile_names = {k for k, cb in self.profile_name_checks.items() if cb.isChecked()}
        mk = self.combo_make.currentData()
        base.camera_makes = {mk} if mk else set()
        base.resolutions = {k for k, cb in self.res_checks.items() if cb.isChecked()}
        ori = self.combo_orient.currentData()
        base.orientations = {ori} if ori else set()
        base.fps_buckets = {k for k, cb in self.fps_checks.items() if cb.isChecked()}
        base.min_bit_depth = 10 if self.chk_10bit.isChecked() else 0
        base.min_duration = float(self.spin_min_dur.value())
        base.max_duration = float(self.spin_max_dur.value())
        base.min_score = float(self.slider_min_score.value())
        base.min_rating = int(self.combo_rating.currentData() or 0)
        base.only_with_notes = self.chk_only_notes.isChecked()
        base.only_trimmed = self.chk_only_trimmed.isChecked()
        base.audio_filter = str(self.combo_audio.currentData() or "any")
        base.faces_filter = str(self.combo_faces.currentData() or "any")
        base.bad_reason_filter = {k for k, cb in self.bad_checks.items() if cb.isChecked()}
        base.scene_tag_filter = {k for k, cb in self.scene_checks.items() if cb.isChecked()}
        return base

    def _on_score_slider(self, val: int) -> None:
        self.lbl_min_score.setText(f"{val}+")
        self._emit_changed()

    def _emit_changed(self) -> None:
        if not self._suppress:
            self.filters_changed.emit()
