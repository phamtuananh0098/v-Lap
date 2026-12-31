"""Core data models, camera color profile types, and persistent settings for VideoPickLab."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from core.paths import get_config_file


class ClipDecision(str, Enum):
    UNDECIDED = "undecided"
    PICKED = "picked"
    REJECTED = "rejected"


class VideoBadReason(str, Enum):
    # Technical Visual Defects
    SEVERE_BLUR = "Out nét / Mờ"
    SUBJECT_OUT_OF_FOCUS = "Out nét chủ thể"
    SHAKY_CAMERA = "Rung lắc mạnh"
    UNDEREXPOSED = "Thiếu sáng / Tối"
    OVEREXPOSED = "Cháy sáng / Quá sáng"
    BLACK_FRAMES = "Khung hình đen"
    FROZEN_FRAMES = "Đứng hình / Tĩnh"
    EXPOSURE_FLICKER = "Nháy sáng / Flicker"
    TOO_SHORT = "Clip quá ngắn"

    # Subject / Face Defects
    CLOSED_EYES = "Nhắm mắt nhiều"
    AWKWARD_EXPRESSION = "Biểu cảm lỗi"

    # Audio Defects
    AUDIO_CLIPPING = "Âm thanh vỡ / Clipping"
    AUDIO_NOISY = "Âm thanh ồn / Gió"
    AUDIO_SILENT = "Không có tiếng / Im lặng"

    @property
    def category(self) -> str:
        if self in {VideoBadReason.AUDIO_CLIPPING, VideoBadReason.AUDIO_NOISY, VideoBadReason.AUDIO_SILENT}:
            return "audio"
        if self in {VideoBadReason.CLOSED_EYES, VideoBadReason.AWKWARD_EXPRESSION}:
            return "face"
        return "visual"


class VideoGoodTag(str, Enum):
    SHARP = "Sắc nét"
    STEADY_SMOOTH = "Mượt / Ổn định"
    GOOD_EXPOSURE = "Ánh sáng đẹp"
    AESTHETIC_HIGH = "Thẩm mỹ cao (AI)"
    GOOD_EMOTION = "Cảm xúc tốt"
    HAS_SPEECH = "Có giọng nói rõ"
    CINEMA_LOG_10BIT = "Log / 10-bit+"
    HIGH_FPS_SLOMO = "Slow-Mo (50/60/120fps)"
    RESOLUTION_4K_PLUS = "4K+"


class ProfileFamily(str, Enum):
    LOG = "Log"
    HLG = "HLG"
    PQ_HDR = "PQ / HDR10"
    REC709 = "Rec.709"
    REC2020_SDR = "Rec.2020 SDR"
    FLAT_CINE = "Flat / Cine"
    RAW = "Cinema RAW"
    UNKNOWN = "Unknown"


@dataclass
class CameraProfileInfo:
    """Detected camera color profile / gamma / gamut and bit-depth metadata."""

    profile_name: str = "Rec.709"
    profile_family: ProfileFamily = ProfileFamily.REC709
    camera_make: str = ""
    camera_model: str = ""
    color_primaries: str = ""
    color_transfer: str = ""
    color_space: str = ""
    pix_fmt: str = ""
    bit_depth: int = 8
    chroma_subsampling: str = "4:2:0"
    detection_method: str = "Default"
    confidence: float = 0.5
    raw_tags_hint: str = ""

    @property
    def is_log_or_flat(self) -> bool:
        return self.profile_family in {ProfileFamily.LOG, ProfileFamily.FLAT_CINE, ProfileFamily.RAW}

    @property
    def is_hdr(self) -> bool:
        return self.profile_family in {ProfileFamily.HLG, ProfileFamily.PQ_HDR}

    @property
    def short_badge(self) -> str:
        bit = f" {self.bit_depth}b" if self.bit_depth >= 10 else ""
        return f"{self.profile_name}{bit}"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["profile_family"] = self.profile_family.value
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CameraProfileInfo":
        fam = d.get("profile_family", ProfileFamily.UNKNOWN.value)
        try:
            fam_enum = ProfileFamily(fam)
        except Exception:
            fam_enum = ProfileFamily.UNKNOWN
        return cls(
            profile_name=d.get("profile_name", "Unknown"),
            profile_family=fam_enum,
            camera_make=d.get("camera_make", ""),
            camera_model=d.get("camera_model", ""),
            color_primaries=d.get("color_primaries", ""),
            color_transfer=d.get("color_transfer", ""),
            color_space=d.get("color_space", ""),
            pix_fmt=d.get("pix_fmt", ""),
            bit_depth=int(d.get("bit_depth", 8)),
            chroma_subsampling=d.get("chroma_subsampling", "4:2:0"),
            detection_method=d.get("detection_method", "Default"),
            confidence=float(d.get("confidence", 0.5)),
            raw_tags_hint=d.get("raw_tags_hint", ""),
        )


@dataclass
class VideoMetadata:
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration_sec: float = 0.0
    codec: str = ""
    container: str = ""
    bitrate_mbps: float = 0.0
    file_size_mb: float = 0.0
    creation_time: str = ""
    capture_timestamp: float = 0.0
    capture_datetime_str: str = ""
    shoot_date: str = ""
    time_of_day: str = ""              # Rạng sáng | Sáng | Trưa | Chiều | Tối | Đêm
    capture_time_source: str = ""      # Sidecar XML | QuickTime Metadata | Metadata | Filename | File mtime
    camera_unit: str = ""              # e.g. Sony FX3 | Canon EOS R5 | CAM_A (Sony FX3) | DJI Mavic 3 Pro
    time_offset_sec: int = 0
    is_proxy: bool = False             # True if file is a Premiere/Resolve/Camera Proxy (_Proxy, Proxy/, .LRV)
    proxy_file_path: str = ""          # Linked Proxy path when this clip is an Original
    original_source_path: str = ""     # Linked Original path when this clip is a Proxy
    nle_source_app: str = ""           # "Adobe Premiere Pro" | "DaVinci Resolve" | ""
    nle_bin_name: str = ""             # Bin/Folder name inside Premiere or Resolve
    has_audio: bool = False
    audio_codec: str = ""
    audio_channels: int = 0
    audio_sample_rate: int = 0
    sidecar_xml: str = ""
    camera_profile: CameraProfileInfo = field(default_factory=CameraProfileInfo)

    @property
    def resolution_tier(self) -> str:
        long_edge = max(self.width, self.height)
        if long_edge >= 7600:
            return "8K"
        if long_edge >= 5500:
            return "6K"
        if long_edge >= 3600:
            return "4K"
        if long_edge >= 2500:
            return "2.7K"
        if long_edge >= 1800:
            return "1080p"
        if long_edge >= 1200:
            return "720p"
        return "SD"

    @property
    def orientation(self) -> str:
        if self.width <= 0 or self.height <= 0:
            return "Unknown"
        ratio = self.width / float(self.height)
        if ratio > 1.05:
            return "Ngang (Landscape)"
        if ratio < 0.95:
            return "Dọc (Portrait)"
        return "Vuông (Square)"

    @property
    def fps_bucket(self) -> str:
        if self.fps >= 95:
            return "100/120fps+"
        if self.fps >= 45:
            return "50/60fps"
        if self.fps >= 28:
            return "30fps"
        if self.fps >= 24.5:
            return "25fps"
        if self.fps > 0:
            return "24fps"
        return "Unknown"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["camera_profile"] = self.camera_profile.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VideoMetadata":
        cp = CameraProfileInfo.from_dict(d.get("camera_profile", {}))
        return cls(
            width=int(d.get("width", 0)),
            height=int(d.get("height", 0)),
            fps=float(d.get("fps", 0.0)),
            duration_sec=float(d.get("duration_sec", 0.0)),
            codec=d.get("codec", ""),
            container=d.get("container", ""),
            bitrate_mbps=float(d.get("bitrate_mbps", 0.0)),
            file_size_mb=float(d.get("file_size_mb", 0.0)),
            creation_time=d.get("creation_time", ""),
            capture_timestamp=float(d.get("capture_timestamp", 0.0) or 0.0),
            capture_datetime_str=str(d.get("capture_datetime_str", "")),
            shoot_date=str(d.get("shoot_date", "")),
            time_of_day=str(d.get("time_of_day", "")),
            capture_time_source=str(d.get("capture_time_source", "")),
            camera_unit=str(d.get("camera_unit", "")),
            time_offset_sec=int(d.get("time_offset_sec", 0) or 0),
            is_proxy=bool(d.get("is_proxy", False)),
            proxy_file_path=str(d.get("proxy_file_path", "")),
            original_source_path=str(d.get("original_source_path", "")),
            nle_source_app=str(d.get("nle_source_app", "")),
            nle_bin_name=str(d.get("nle_bin_name", "")),
            has_audio=bool(d.get("has_audio", False)),
            audio_codec=d.get("audio_codec", ""),
            audio_channels=int(d.get("audio_channels", 0)),
            audio_sample_rate=int(d.get("audio_sample_rate", 0)),
            sidecar_xml=d.get("sidecar_xml", ""),
            camera_profile=cp,
        )


@dataclass
class FeedbackItem:
    """Single timestamped feedback / review comment attached to a video source."""

    timestamp_sec: Optional[float] = None   # None = general clip feedback; float = exact second
    category: str = "Chung"                 # Chung | Màu sắc | Nét/Rung | Âm thanh | Dựng/Cắt | Khách hàng
    text: str = ""
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_sec": self.timestamp_sec,
            "category": self.category,
            "text": self.text,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FeedbackItem":
        ts = d.get("timestamp_sec")
        return cls(
            timestamp_sec=float(ts) if ts is not None else None,
            category=str(d.get("category", "Chung")),
            text=str(d.get("text", "")),
            created_at=str(d.get("created_at", "")),
        )


@dataclass
class VideoAnalysisResult:
    """Complete technical, audio, face, camera-profile, and local AI analysis for a video clip."""

    file_path: Path
    mtime: float = 0.0
    file_size_bytes: int = 0
    metadata: VideoMetadata = field(default_factory=VideoMetadata)

    # --- Visual Defect Scores (0.0 = clean, 1.0 = severe defect) ---
    blur_score: float = 0.0
    sharpness_avg: float = 0.0
    sharpness_peak: float = 0.0
    face_sharpness: float = 0.0
    shake_score: float = 0.0
    motion_magnitude: float = 0.0
    underexposed_score: float = 0.0
    overexposed_score: float = 0.0
    mean_luminance: float = 128.0
    flicker_score: float = 0.0
    black_frame_ratio: float = 0.0
    frozen_frame_ratio: float = 0.0

    # --- Subject / Face Metrics ---
    face_count_max: int = 0
    face_presence_ratio: float = 0.0
    closed_eyes_ratio: float = 0.0
    smile_score: float = 0.0
    awkward_expr_score: float = 0.0

    # --- Audio Metrics ---
    audio_rms_db: float = -96.0
    audio_peak_db: float = -96.0
    audio_left_rms_db: float = -96.0
    audio_right_rms_db: float = -96.0
    audio_channel_mode: str = "no_audio"   # no_audio | mono | one_sided_left | one_sided_right | dual_mono | stereo | surround
    audio_clipping_ratio: float = 0.0
    audio_noise_score: float = 0.0
    speech_ratio: float = 0.0
    is_silent: bool = False

    # --- Local AI Visual & Semantic Metrics ---
    aesthetic_score: float = 5.0          # 0..10 (LAION Aesthetic v2 / fallback heuristic)
    clip_quality_score: float = 0.5       # 0..1 (Zero-shot cinematic quality)
    scene_tags: List[str] = field(default_factory=list)
    clip_embedding: List[float] = field(default_factory=list)  # 512-dim normalized vector for instant search

    # --- VLM Optional Verification ---
    vlm_checked: bool = False
    vlm_is_bad: Optional[bool] = None
    vlm_rating: Optional[float] = None
    vlm_note: str = ""

    # --- Computed Verdicts ---
    bad_reasons: List[VideoBadReason] = field(default_factory=list)
    good_tags: List[VideoGoodTag] = field(default_factory=list)
    overall_badness: float = 0.0          # 0..1
    overall_score: float = 50.0           # 0..100

    # --- Preview Assets ---
    thumbnail_paths: List[str] = field(default_factory=list)
    keyframe_timestamps: List[float] = field(default_factory=list)

    # --- User Curation, Rating, Notes, Feedback & Trim Cut Points ---
    decision: ClipDecision = ClipDecision.UNDECIDED
    rating: int = 0                                           # 0..5 stars
    user_note: str = ""                                       # Quick freeform note
    feedbacks: List[FeedbackItem] = field(default_factory=list)
    trim_in_sec: float = 0.0                                  # Cut In point (seconds)
    trim_out_sec: Optional[float] = None                      # Cut Out point (None = full duration)
    custom_order: int = 0                                     # Manual storyboard order index
    search_similarity: float = 0.0        # Dynamically computed when user searches
    error: Optional[str] = None

    @property
    def effective_out_sec(self) -> float:
        dur = max(0.0, self.metadata.duration_sec)
        if self.trim_out_sec is not None and self.trim_out_sec > self.trim_in_sec:
            return min(dur, self.trim_out_sec) if dur > 0 else self.trim_out_sec
        return dur

    @property
    def trimmed_duration_sec(self) -> float:
        return max(0.0, self.effective_out_sec - max(0.0, self.trim_in_sec))

    @property
    def has_trim(self) -> bool:
        dur = self.metadata.duration_sec
        if self.trim_in_sec > 0.05:
            return True
        if self.trim_out_sec is not None and dur > 0 and self.trim_out_sec < dur - 0.05:
            return True
        return False

    @property
    def has_notes_or_feedback(self) -> bool:
        return bool(self.user_note.strip() or self.feedbacks)

    @property
    def needs_stereo_fix(self) -> bool:
        return self.audio_channel_mode in ("mono", "one_sided_left", "one_sided_right")

    @property
    def audio_mode_label(self) -> str:
        return {
            "no_audio": "Không tiếng",
            "mono": "Mono (1ch)",
            "one_sided_left": "Lệch Trái (L-Only)",
            "one_sided_right": "Lệch Phải (R-Only)",
            "dual_mono": "Dual-Mono (2ch)",
            "stereo": "Stereo (2ch)",
            "surround": "Surround (5.1+)",
        }.get(self.audio_channel_mode, self.audio_channel_mode)

    @property
    def is_bad(self) -> bool:
        return len(self.bad_reasons) > 0 or self.overall_badness >= 0.55

    @property
    def filename(self) -> str:
        return self.file_path.name

    def to_cache_dict(self) -> Dict[str, Any]:
        return {
            "file_path": str(self.file_path),
            "mtime": self.mtime,
            "file_size_bytes": self.file_size_bytes,
            "metadata": self.metadata.to_dict(),
            "blur_score": self.blur_score,
            "sharpness_avg": self.sharpness_avg,
            "sharpness_peak": self.sharpness_peak,
            "face_sharpness": self.face_sharpness,
            "shake_score": self.shake_score,
            "motion_magnitude": self.motion_magnitude,
            "underexposed_score": self.underexposed_score,
            "overexposed_score": self.overexposed_score,
            "mean_luminance": self.mean_luminance,
            "flicker_score": self.flicker_score,
            "black_frame_ratio": self.black_frame_ratio,
            "frozen_frame_ratio": self.frozen_frame_ratio,
            "face_count_max": self.face_count_max,
            "face_presence_ratio": self.face_presence_ratio,
            "closed_eyes_ratio": self.closed_eyes_ratio,
            "smile_score": self.smile_score,
            "awkward_expr_score": self.awkward_expr_score,
            "audio_rms_db": self.audio_rms_db,
            "audio_peak_db": self.audio_peak_db,
            "audio_left_rms_db": self.audio_left_rms_db,
            "audio_right_rms_db": self.audio_right_rms_db,
            "audio_channel_mode": self.audio_channel_mode,
            "audio_clipping_ratio": self.audio_clipping_ratio,
            "audio_noise_score": self.audio_noise_score,
            "speech_ratio": self.speech_ratio,
            "is_silent": self.is_silent,
            "aesthetic_score": self.aesthetic_score,
            "clip_quality_score": self.clip_quality_score,
            "scene_tags": self.scene_tags,
            "clip_embedding": self.clip_embedding,
            "vlm_checked": self.vlm_checked,
            "vlm_is_bad": self.vlm_is_bad,
            "vlm_rating": self.vlm_rating,
            "vlm_note": self.vlm_note,
            "bad_reasons": [r.name for r in self.bad_reasons],
            "good_tags": [t.name for t in self.good_tags],
            "overall_badness": self.overall_badness,
            "overall_score": self.overall_score,
            "thumbnail_paths": self.thumbnail_paths,
            "keyframe_timestamps": self.keyframe_timestamps,
            "decision": self.decision.value,
            "rating": self.rating,
            "user_note": self.user_note,
            "feedbacks": [fb.to_dict() for fb in self.feedbacks],
            "trim_in_sec": self.trim_in_sec,
            "trim_out_sec": self.trim_out_sec,
            "custom_order": self.custom_order,
            "error": self.error,
        }

    @classmethod
    def from_cache_dict(cls, d: Dict[str, Any]) -> "VideoAnalysisResult":
        res = cls(
            file_path=Path(d["file_path"]),
            mtime=float(d.get("mtime", 0.0)),
            file_size_bytes=int(d.get("file_size_bytes", 0)),
            metadata=VideoMetadata.from_dict(d.get("metadata", {})),
            blur_score=float(d.get("blur_score", 0.0)),
            sharpness_avg=float(d.get("sharpness_avg", 0.0)),
            sharpness_peak=float(d.get("sharpness_peak", 0.0)),
            face_sharpness=float(d.get("face_sharpness", 0.0)),
            shake_score=float(d.get("shake_score", 0.0)),
            motion_magnitude=float(d.get("motion_magnitude", 0.0)),
            underexposed_score=float(d.get("underexposed_score", 0.0)),
            overexposed_score=float(d.get("overexposed_score", 0.0)),
            mean_luminance=float(d.get("mean_luminance", 128.0)),
            flicker_score=float(d.get("flicker_score", 0.0)),
            black_frame_ratio=float(d.get("black_frame_ratio", 0.0)),
            frozen_frame_ratio=float(d.get("frozen_frame_ratio", 0.0)),
            face_count_max=int(d.get("face_count_max", 0)),
            face_presence_ratio=float(d.get("face_presence_ratio", 0.0)),
            closed_eyes_ratio=float(d.get("closed_eyes_ratio", 0.0)),
            smile_score=float(d.get("smile_score", 0.0)),
            awkward_expr_score=float(d.get("awkward_expr_score", 0.0)),
            audio_rms_db=float(d.get("audio_rms_db", -96.0)),
            audio_peak_db=float(d.get("audio_peak_db", -96.0)),
            audio_left_rms_db=float(d.get("audio_left_rms_db", -96.0)),
            audio_right_rms_db=float(d.get("audio_right_rms_db", -96.0)),
            audio_channel_mode=str(d.get("audio_channel_mode", "no_audio")),
            audio_clipping_ratio=float(d.get("audio_clipping_ratio", 0.0)),
            audio_noise_score=float(d.get("audio_noise_score", 0.0)),
            speech_ratio=float(d.get("speech_ratio", 0.0)),
            is_silent=bool(d.get("is_silent", False)),
            aesthetic_score=float(d.get("aesthetic_score", 5.0)),
            clip_quality_score=float(d.get("clip_quality_score", 0.5)),
            scene_tags=list(d.get("scene_tags", [])),
            clip_embedding=list(d.get("clip_embedding", [])),
            vlm_checked=bool(d.get("vlm_checked", False)),
            vlm_is_bad=d.get("vlm_is_bad"),
            vlm_rating=d.get("vlm_rating"),
            vlm_note=d.get("vlm_note", ""),
            overall_badness=float(d.get("overall_badness", 0.0)),
            overall_score=float(d.get("overall_score", 50.0)),
            thumbnail_paths=list(d.get("thumbnail_paths", [])),
            keyframe_timestamps=list(d.get("keyframe_timestamps", [])),
            rating=int(d.get("rating", 0)),
            user_note=str(d.get("user_note", "")),
            feedbacks=[FeedbackItem.from_dict(x) for x in d.get("feedbacks", []) if isinstance(x, dict)],
            trim_in_sec=float(d.get("trim_in_sec", 0.0)),
            trim_out_sec=(float(d["trim_out_sec"]) if d.get("trim_out_sec") is not None else None),
            custom_order=int(d.get("custom_order", 0)),
            error=d.get("error"),
        )
        for name in d.get("bad_reasons", []):
            if name in VideoBadReason.__members__:
                res.bad_reasons.append(VideoBadReason[name])
        for name in d.get("good_tags", []):
            if name in VideoGoodTag.__members__:
                res.good_tags.append(VideoGoodTag[name])
        try:
            res.decision = ClipDecision(d.get("decision", "undecided"))
        except Exception:
            res.decision = ClipDecision.UNDECIDED
        return res


@dataclass
class VideoCullSettings:
    """User-configurable culling thresholds, hardware tuning, and local AI options."""

    # Performance & Hardware
    use_gpu: bool = True
    use_nvdec: bool = True
    max_workers: int = 0            # 0 = Auto-detect based on CPU/RAM/GPU
    keyframes_per_clip: int = 6     # Sampled keyframes for CV + AI
    enable_clip_ai: bool = True
    enable_face_ai: bool = True
    enable_audio_ai: bool = True
    enable_shake_check: bool = True

    # Technical Thresholds
    blur_threshold: float = 0.62
    shake_threshold: float = 0.60
    underexpose_threshold: float = 0.68
    overexpose_threshold: float = 0.68
    black_frame_threshold: float = 0.35
    frozen_frame_threshold: float = 0.85
    min_duration_sec: float = 1.2
    flag_silent_as_bad: bool = False  # B-roll often has no audio; toggleable for talking-head!
    audio_clipping_threshold: float = 0.015
    audio_noise_threshold: float = 0.72

    # Ranking Thresholds
    badness_threshold: float = 0.52
    best_top_ratio: float = 0.20      # Top 20% for Best tab

    # Local Ollama VLM
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5vl:7b"

    # Scanning
    recursive_scan: bool = True
    skip_proxy_files: bool = False    # False = Read Proxy files (_Proxy, Proxy/, Proxies/, .LRV) in projects by default!

    # Auto-Update via GitHub Releases
    github_repo: str = ""             # e.g. "your-username/v-Lap"
    auto_check_updates: bool = True
    skipped_update_version: str = ""

    # Project Persistence & Auto-Resume
    last_project_id: str = ""
    auto_reopen_last_project: bool = True

    def save(self) -> None:
        cfg_path = get_config_file()
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls) -> "VideoCullSettings":
        cfg_path = get_config_file()
        if cfg_path.exists():
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
                return cls(**valid)
            except Exception:
                pass
        return cls()


@dataclass
class FilterCriteria:
    """Real-time sidebar filter state applied instantaneously over scanned clips."""

    tab_mode: str = "all"                         # all | bad | best | picked
    search_query: str = ""                        # Text filename or AI semantic query
    use_ai_semantic_search: bool = True
    semantic_min_sim: float = 0.21

    profile_names: Set[str] = field(default_factory=set)
    profile_families: Set[str] = field(default_factory=set)
    camera_makes: Set[str] = field(default_factory=set)
    camera_units: Set[str] = field(default_factory=set)
    time_of_day_slots: Set[str] = field(default_factory=set)  # Rạng sáng | Sáng | Trưa | Chiều | Tối | Đêm
    shoot_dates: Set[str] = field(default_factory=set)        # YYYY-MM-DD
    only_multicam_overlap: bool = False
    media_role_filter: str = "all"                # all | originals_only | proxies_only | has_proxy | nle_only
    nle_bins: Set[str] = field(default_factory=set)
    resolutions: Set[str] = field(default_factory=set)
    orientations: Set[str] = field(default_factory=set)
    fps_buckets: Set[str] = field(default_factory=set)
    min_bit_depth: int = 0                        # 0 = any, 10 = 10-bit+

    min_duration: float = 0.0
    max_duration: float = 0.0                     # 0 = no limit
    min_score: float = 0.0
    min_rating: int = 0                           # 0 = any, 1..5 stars minimum
    only_with_notes: bool = False                 # Only clips with notes or feedback
    only_trimmed: bool = False                    # Only clips with custom In/Out trim

    bad_reason_filter: Set[str] = field(default_factory=set)
    scene_tag_filter: Set[str] = field(default_factory=set)
    audio_filter: str = "any"                     # any | speech | silent | clipping | noisy | clean
    faces_filter: str = "any"                     # any | has_face | no_face | smiling

    bad_sensitivity: float = 0.52                 # Live slider for Bad tab
    best_top_percent: int = 20                    # Live slider for Best tab (5..50%)
    sort_by: str = "name"                         # name | score_desc | rating_desc | custom | badness_desc | duration_desc | aesthetic_desc | shake_desc | profile | semantic
