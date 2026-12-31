"""Full Local Video Analysis Pipeline + Disk Scan Cache + Instant Re-Scoring & Filtering Engine.

Combines:
- FFprobe metadata + Universal Camera Color Profile detection (S-Log/C-Log/D-Log/V-Log/N-Log/F-Log/Apple Log/HLG/PQ/Rec.709)
- Log-aware exposure & flicker analysis
- Multi-frame sharpness & subject-face focus analysis
- Optical-flow camera shake & gimbal smoothness separation
- Black-frame & frozen-frame detection
- Audio RMS / Peak / Clipping / Noise / Speech VAD analysis
- GPU CUDA OpenCLIP + LAION Aesthetic v2 + Scene Auto-Tagging + Semantic Search embeddings
- Persistent per-folder JSON cache so re-opening large source folders is instantaneous!
"""

from __future__ import annotations

import gc
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.ai_engines import LocalClipVideoEngine, LocalFaceEngine
from core.audio_analyzer import analyze_audio
from core.hardware import HardwareProfile
from core.models import (
    ClipDecision,
    FilterCriteria,
    VideoAnalysisResult,
    VideoBadReason,
    VideoCullSettings,
    VideoGoodTag,
)
from core.nle_project_reader import is_proxy_video_path, pair_originals_and_proxies
from core.paths import get_cache_dir
from core.profile_detector import refine_profile_with_frames
from core.timeline_organizer import TIME_SLOT_ORDER, ensure_clip_time_and_camera, find_multicam_overlaps
from core.video_io import (
    extract_keyframes,
    extract_motion_bursts,
    probe_video_metadata,
    save_filmstrip_thumbnails,
    scan_video_files,
)

ProgressCallback = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def _compute_frame_sharpness(gray: np.ndarray) -> float:
    """Combined Laplacian variance + Tenengrad Sobel energy normalized for 640px frame."""
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    return lap_var * 0.65 + (tenengrad / 25.0) * 0.35


def _analyze_visual_frames(
    rgb_frames: List[np.ndarray],
    is_log_or_flat: bool,
) -> Dict[str, float]:
    """Compute blur, Log-aware exposure, flicker, black frame ratio, and inter-keyframe freeze."""
    if not rgb_frames:
        return {
            "blur_score": 0.5,
            "sharpness_avg": 0.0,
            "sharpness_peak": 0.0,
            "underexposed_score": 0.0,
            "overexposed_score": 0.0,
            "mean_luminance": 128.0,
            "flicker_score": 0.0,
            "black_frame_ratio": 0.0,
            "static_kf_ratio": 0.0,
        }

    sharp_vals: List[float] = []
    lums: List[float] = []
    under_vals: List[float] = []
    over_vals: List[float] = []
    black_count = 0
    prev_small: Optional[np.ndarray] = None
    static_pairs = 0

    for rgb in rgb_frames:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Sharpness (apply mild contrast stretch on Log frames so flat gamma isn't misread as soft!)
        if is_log_or_flat:
            p2, p98 = np.percentile(gray, [2, 98])
            if p98 - p2 > 12:
                norm_gray = np.clip((gray.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
            else:
                norm_gray = gray
            sharp_vals.append(_compute_frame_sharpness(norm_gray))
        else:
            sharp_vals.append(_compute_frame_sharpness(gray))

        mean_y = float(np.mean(gray))
        lums.append(mean_y)

        # Black frame detection
        p95 = float(np.percentile(gray, 95))
        if mean_y < 11.0 and p95 < 24.0:
            black_count += 1

        # Log-profile-aware Exposure scoring!
        # Log profiles naturally sit around middle gray (mean ~85-135, shadows lifted above 15, highlights < 235)
        if is_log_or_flat:
            dark_ratio = float(np.mean(gray < 28))
            bright_ratio = float(np.mean(gray > 235))
            u = _clamp((dark_ratio - 0.50) / 0.40) * 0.7 + _clamp((55.0 - mean_y) / 35.0) * 0.3
            o = _clamp((bright_ratio - 0.18) / 0.35) * 0.7 + _clamp((mean_y - 195.0) / 45.0) * 0.3
        else:
            dark_ratio = float(np.mean(gray < 25))
            bright_ratio = float(np.mean(gray > 240))
            u = _clamp((dark_ratio - 0.45) / 0.45) * 0.65 + _clamp((48.0 - mean_y) / 35.0) * 0.35
            o = _clamp((bright_ratio - 0.22) / 0.40) * 0.65 + _clamp((mean_y - 208.0) / 40.0) * 0.35

        under_vals.append(u)
        over_vals.append(o)

        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_small is not None:
            diff = float(np.mean(np.abs(small - prev_small)))
            if diff < 0.35:
                static_pairs += 1
        prev_small = small

    sharp_avg = float(np.mean(sharp_vals))
    sharp_peak = float(np.max(sharp_vals))
    # Use 60% avg + 40% peak so intentional rack-focus shots aren't penalized harshly
    effective_sharp = 0.6 * sharp_avg + 0.4 * sharp_peak
    # Map effective sharpness to 0 (razor sharp >= 180) .. 1 (severely blurred <= 18)
    blur_score = _clamp((155.0 - effective_sharp) / 140.0)

    # Exposure flicker across keyframes (large sudden luminance jumps)
    flicker = 0.0
    if len(lums) >= 3:
        diffs = np.abs(np.diff(lums))
        flicker = _clamp((float(np.std(diffs)) - 14.0) / 28.0)

    static_ratio = static_pairs / max(1, len(rgb_frames) - 1)
    return {
        "blur_score": round(blur_score, 3),
        "sharpness_avg": round(sharp_avg, 1),
        "sharpness_peak": round(sharp_peak, 1),
        "underexposed_score": round(float(np.mean(under_vals)), 3),
        "overexposed_score": round(float(np.mean(over_vals)), 3),
        "mean_luminance": round(float(np.mean(lums)), 1),
        "flicker_score": round(flicker, 3),
        "black_frame_ratio": round(black_count / len(rgb_frames), 3),
        "static_kf_ratio": round(static_ratio, 3),
    }


def _analyze_camera_shake(bursts: List[List[np.ndarray]]) -> Tuple[float, float, float]:
    """
    Separate deliberate smooth pan/tilt from high-frequency handheld camera shake!
    Uses Lucas-Kanade sparse optical flow + RANSAC partial affine transform across consecutive frames.
    Returns: (shake_score 0..1, motion_magnitude, frozen_burst_ratio 0..1)
    """
    if not bursts:
        return 0.0, 0.0, 0.0

    burst_shakes: List[float] = []
    burst_mags: List[float] = []
    frozen_frames = 0
    total_pairs = 0

    for seq in bursts:
        dxs, dys, das = [], [], []
        for i in range(len(seq) - 1):
            f1, f2 = seq[i], seq[i + 1]
            total_pairs += 1
            mad = float(np.mean(np.abs(f2.astype(np.float32) - f1.astype(np.float32))))
            if mad < 0.25:
                frozen_frames += 1
                dxs.append(0.0)
                dys.append(0.0)
                das.append(0.0)
                continue

            pts = cv2.goodFeaturesToTrack(f1, maxCorners=120, qualityLevel=0.02, minDistance=12, blockSize=5)
            if pts is None or len(pts) < 6:
                continue
            pts2, status, _ = cv2.calcOpticalFlowPyrLK(f1, f2, pts, None, winSize=(15, 15), maxLevel=2)
            if pts2 is None or status is None:
                continue
            ok = status.ravel() == 1
            p1, p2 = pts[ok], pts2[ok]
            if len(p1) < 5:
                continue

            mat, _ = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if mat is not None:
                dx = float(mat[0, 2])
                dy = float(mat[1, 2])
                da = float(np.arctan2(mat[1, 0], mat[0, 0])) * 57.2958  # degrees
            else:
                flow = (p2 - p1).reshape(-1, 2)
                dx = float(np.median(flow[:, 0]))
                dy = float(np.median(flow[:, 1]))
                da = 0.0

            dxs.append(dx)
            dys.append(dy)
            das.append(da)

        if len(dxs) >= 3:
            # First derivative = velocity (smooth gimbal pan has steady velocity, low acceleration!)
            # Second derivative = jerk / high-frequency shake!
            vel = np.sqrt(np.array(dxs) ** 2 + np.array(dys) ** 2)
            acc_x = np.diff(dxs)
            acc_y = np.diff(dys)
            acc = np.sqrt(acc_x ** 2 + acc_y ** 2)
            rot_acc = np.abs(np.diff(das))

            # Direction reversals (classic shaky hand jitter: left-right-left)
            sign_flip_x = float(np.mean(np.diff(np.sign(dxs)) != 0))
            sign_flip_y = float(np.mean(np.diff(np.sign(dys)) != 0))
            jitter_ratio = 0.5 * (sign_flip_x + sign_flip_y)

            raw_shake = float(np.mean(acc)) * (0.65 + 0.7 * jitter_ratio) + float(np.mean(rot_acc)) * 2.2
            burst_shakes.append(_clamp((raw_shake - 1.4) / 7.5))
            burst_mags.append(float(np.mean(vel)))

    shake_score = round(float(np.max(burst_shakes)), 3) if burst_shakes else 0.0
    motion_mag = round(float(np.mean(burst_mags)), 2) if burst_mags else 0.0
    frozen_ratio = round(frozen_frames / max(1, total_pairs), 3)
    return shake_score, motion_mag, frozen_ratio


def evaluate_scores_and_tags(res: VideoAnalysisResult, settings: VideoCullSettings) -> None:
    """Recompute bad_reasons, good_tags, overall_badness, and overall_score (0..100) from raw metrics."""
    bad: List[VideoBadReason] = []
    good: List[VideoGoodTag] = []
    meta = res.metadata
    prof = meta.camera_profile

    # --- Bad Reasons ---
    if meta.duration_sec > 0 and meta.duration_sec < settings.min_duration_sec:
        bad.append(VideoBadReason.TOO_SHORT)
    if res.black_frame_ratio >= settings.black_frame_threshold:
        bad.append(VideoBadReason.BLACK_FRAMES)
    if res.frozen_frame_ratio >= settings.frozen_frame_threshold:
        bad.append(VideoBadReason.FROZEN_FRAMES)
    if res.blur_score >= settings.blur_threshold:
        bad.append(VideoBadReason.SEVERE_BLUR)
    elif res.face_presence_ratio >= 0.4 and res.face_sharpness > 0 and res.face_sharpness < 38.0:
        bad.append(VideoBadReason.SUBJECT_OUT_OF_FOCUS)

    if settings.enable_shake_check and res.shake_score >= settings.shake_threshold:
        bad.append(VideoBadReason.SHAKY_CAMERA)
    if res.underexposed_score >= settings.underexpose_threshold:
        bad.append(VideoBadReason.UNDEREXPOSED)
    if res.overexposed_score >= settings.overexpose_threshold:
        bad.append(VideoBadReason.OVEREXPOSED)
    if res.flicker_score >= 0.65:
        bad.append(VideoBadReason.EXPOSURE_FLICKER)

    if res.face_presence_ratio >= 0.35:
        if res.closed_eyes_ratio >= 0.65:
            bad.append(VideoBadReason.CLOSED_EYES)
        if res.awkward_expr_score >= 0.68:
            bad.append(VideoBadReason.AWKWARD_EXPRESSION)

    if settings.enable_audio_ai and meta.has_audio:
        if res.is_silent and settings.flag_silent_as_bad:
            bad.append(VideoBadReason.AUDIO_SILENT)
        if res.audio_clipping_ratio >= settings.audio_clipping_threshold:
            bad.append(VideoBadReason.AUDIO_CLIPPING)
        if not res.is_silent and res.audio_noise_score >= settings.audio_noise_threshold:
            bad.append(VideoBadReason.AUDIO_NOISY)
    elif settings.enable_audio_ai and not meta.has_audio and settings.flag_silent_as_bad:
        bad.append(VideoBadReason.AUDIO_SILENT)

    # --- Good Tags ---
    if res.blur_score <= 0.32 and res.black_frame_ratio < 0.1:
        good.append(VideoGoodTag.SHARP)
    if settings.enable_shake_check and res.shake_score <= 0.25 and res.frozen_frame_ratio < 0.75:
        good.append(VideoGoodTag.STEADY_SMOOTH)
    if res.underexposed_score <= 0.28 and res.overexposed_score <= 0.28 and res.black_frame_ratio < 0.1:
        good.append(VideoGoodTag.GOOD_EXPOSURE)
    if res.aesthetic_score >= 5.8 or res.clip_quality_score >= 0.68:
        good.append(VideoGoodTag.AESTHETIC_HIGH)
    if res.smile_score >= 0.45:
        good.append(VideoGoodTag.GOOD_EMOTION)
    if res.speech_ratio >= 0.20 and res.audio_clipping_ratio < 0.01 and res.audio_noise_score < 0.65:
        good.append(VideoGoodTag.HAS_SPEECH)
    if prof.is_log_or_flat or prof.bit_depth >= 10:
        good.append(VideoGoodTag.CINEMA_LOG_10BIT)
    if meta.fps >= 48.0:
        good.append(VideoGoodTag.HIGH_FPS_SLOMO)
    if max(meta.width, meta.height) >= 3600:
        good.append(VideoGoodTag.RESOLUTION_4K_PLUS)

    # --- Overall Badness (0..1) ---
    visual_bad = max(
        res.blur_score * 0.95,
        res.shake_score * 0.95,
        res.underexposed_score * 0.85,
        res.overexposed_score * 0.85,
        res.black_frame_ratio * 1.15,
        res.frozen_frame_ratio * 0.72,
    )
    audio_bad = 0.0
    if settings.enable_audio_ai:
        if res.audio_clipping_ratio >= settings.audio_clipping_threshold:
            audio_bad = max(audio_bad, 0.72)
        if not res.is_silent and res.audio_noise_score >= settings.audio_noise_threshold:
            audio_bad = max(audio_bad, res.audio_noise_score * 0.78)
        if res.is_silent and settings.flag_silent_as_bad:
            audio_bad = max(audio_bad, 0.62)

    short_pen = 0.68 if (0 < meta.duration_sec < settings.min_duration_sec) else 0.0
    badness = _clamp(max(visual_bad, audio_bad, short_pen))

    # --- Overall Quality Score (0..100) ---
    aes_norm = _clamp((res.aesthetic_score - 2.5) / 5.5)  # maps 2.5..8.0 -> 0..1
    sharp_norm = 1.0 - res.blur_score
    steady_norm = 1.0 - res.shake_score
    exp_norm = 1.0 - max(res.underexposed_score, res.overexposed_score)
    audio_bonus = 0.06 if VideoGoodTag.HAS_SPEECH in good else 0.0
    tech_bonus = (0.04 if meta.resolution_tier in ("4K", "6K", "8K") else 0.0) + (0.03 if prof.bit_depth >= 10 else 0.0)

    raw_score = (
        0.30 * aes_norm
        + 0.18 * res.clip_quality_score
        + 0.22 * sharp_norm
        + 0.16 * steady_norm
        + 0.14 * exp_norm
        + audio_bonus
        + tech_bonus
        - badness * 0.42
    )
    res.bad_reasons = bad
    res.good_tags = good
    res.overall_badness = round(badness, 3)
    res.overall_score = round(float(np.clip(raw_score * 100.0, 0.0, 100.0)), 1)


def _folder_cache_path(folder: Path) -> Path:
    h = hashlib.md5(str(folder.resolve()).lower().encode("utf-8", errors="ignore")).hexdigest()[:14]
    d = get_cache_dir(create=True) / "scans"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"scan_{h}.json"


def load_folder_cache(folder: Path) -> Dict[str, VideoAnalysisResult]:
    p = _folder_cache_path(folder)
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        out: Dict[str, VideoAnalysisResult] = {}
        for item in raw.get("items", []):
            res = VideoAnalysisResult.from_cache_dict(item)
            out[str(res.file_path)] = res
        return out
    except Exception:
        return {}


def save_folder_cache(folder: Path, results: Sequence[VideoAnalysisResult]) -> None:
    p = _folder_cache_path(folder)
    tmp = p.with_suffix(".json.tmp")
    payload = {
        "folder": str(folder),
        "version": 1,
        "items": [r.to_cache_dict() for r in results],
    }
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


class VideoAnalysisPipeline:
    """High-throughput local video analyzer tuned for multi-core CPU + CUDA GPU."""

    def __init__(self, hardware: HardwareProfile, settings: VideoCullSettings) -> None:
        self.hardware = hardware
        self.settings = settings
        self.clip_engine = LocalClipVideoEngine(use_gpu=settings.use_gpu)
        self.face_engine = LocalFaceEngine()

    def _analyze_single_video(self, video_path: Path, root_folder: Optional[Path] = None) -> VideoAnalysisResult:
        stat = video_path.stat()
        res = VideoAnalysisResult(
            file_path=video_path,
            mtime=stat.st_mtime,
            file_size_bytes=stat.st_size,
        )
        try:
            meta = probe_video_metadata(video_path, ffprobe_path=self.hardware.ffprobe_path, root_folder=root_folder)
            res.metadata = meta

            use_nvdec = self.settings.use_nvdec and self.hardware.nvdec_available
            rgb_frames, timestamps = extract_keyframes(
                video_path,
                meta,
                num_frames=self.settings.keyframes_per_clip,
                max_width=640,
                ffmpeg_path=self.hardware.ffmpeg_path,
                use_nvdec=use_nvdec,
            )
            res.keyframe_timestamps = timestamps

            # Refine unlabeled camera profile using sampled keyframes (catches stripped Log footage!)
            if rgb_frames:
                meta.camera_profile = refine_profile_with_frames(meta.camera_profile, rgb_frames)
                res.thumbnail_paths = save_filmstrip_thumbnails(video_path, stat.st_mtime, rgb_frames)

            # Visual technical analysis (Log-aware!)
            vis = _analyze_visual_frames(rgb_frames, is_log_or_flat=meta.camera_profile.is_log_or_flat)
            res.blur_score = vis["blur_score"]
            res.sharpness_avg = vis["sharpness_avg"]
            res.sharpness_peak = vis["sharpness_peak"]
            res.underexposed_score = vis["underexposed_score"]
            res.overexposed_score = vis["overexposed_score"]
            res.mean_luminance = vis["mean_luminance"]
            res.flicker_score = vis["flicker_score"]
            res.black_frame_ratio = vis["black_frame_ratio"]

            # Camera shake & frozen-frame analysis
            if self.settings.enable_shake_check:
                bursts = extract_motion_bursts(
                    video_path, meta, ffmpeg_path=self.hardware.ffmpeg_path, use_nvdec=use_nvdec
                )
                shake, mag, frozen = _analyze_camera_shake(bursts)
                res.shake_score = shake
                res.motion_magnitude = mag
                # Require BOTH burst stillness and full-clip keyframe stillness so 60/120fps slow-mo isn't misflagged frozen
                res.frozen_frame_ratio = round(min(frozen, vis["static_kf_ratio"]), 3)
            else:
                res.frozen_frame_ratio = vis["static_kf_ratio"]

            # Face & Expression AI
            if self.settings.enable_face_ai and rgb_frames:
                fm = self.face_engine.analyze_keyframes(rgb_frames)
                res.face_count_max = fm.face_count_max
                res.face_presence_ratio = fm.face_presence_ratio
                res.closed_eyes_ratio = fm.closed_eyes_ratio
                res.smile_score = fm.smile_score
                res.awkward_expr_score = fm.awkward_expr_score
                res.face_sharpness = fm.face_sharpness

            # Audio Quality, Channel Layout (Mono/One-Sided/Stereo) & Speech VAD
            if self.settings.enable_audio_ai:
                am = analyze_audio(
                    video_path,
                    has_audio=meta.has_audio,
                    duration_sec=meta.duration_sec,
                    audio_channels=meta.audio_channels,
                    ffmpeg_path=self.hardware.ffmpeg_path,
                )
                res.audio_rms_db = am.rms_db
                res.audio_peak_db = am.peak_db
                res.audio_left_rms_db = am.left_rms_db
                res.audio_right_rms_db = am.right_rms_db
                res.audio_channel_mode = am.channel_mode
                res.audio_clipping_ratio = am.clipping_ratio
                res.audio_noise_score = am.noise_score
                res.speech_ratio = am.speech_ratio
                res.is_silent = am.is_silent

            # GPU Local OpenCLIP + LAION Aesthetic + Scene Tags + Semantic Embedding
            if self.settings.enable_clip_ai and rgb_frames:
                clip_out = self.clip_engine.analyze_keyframes(rgb_frames)
                res.aesthetic_score = clip_out.aesthetic_score
                res.clip_quality_score = clip_out.clip_quality_score
                res.scene_tags = clip_out.scene_tags
                res.clip_embedding = clip_out.embedding

            evaluate_scores_and_tags(res, self.settings)
        except Exception as exc:
            res.error = str(exc)
        return res

    def scan_and_analyze_folder(
        self,
        folder: Path,
        force_rescan: bool = False,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> List[VideoAnalysisResult]:
        files = scan_video_files(
            folder,
            recursive=self.settings.recursive_scan,
            skip_proxies=self.settings.skip_proxy_files,
        )
        total = len(files)
        if total == 0:
            return []

        cached = {} if force_rescan else load_folder_cache(folder)
        results_map: Dict[Path, VideoAnalysisResult] = {}
        to_process: List[Path] = []

        for f in files:
            c = cached.get(str(f))
            try:
                st = f.stat()
            except Exception:
                continue
            if (
                c is not None
                and abs(c.mtime - st.st_mtime) < 1.0
                and c.file_size_bytes == st.st_size
                and not c.error
                and all(Path(tp).exists() for tp in c.thumbnail_paths[:1])
            ):
                ensure_clip_time_and_camera(c, root_folder=folder)
                evaluate_scores_and_tags(c, self.settings)
                results_map[f] = c
            else:
                to_process.append(f)

        done_count = len(results_map)
        if progress_cb and done_count > 0:
            progress_cb(done_count, total, f"Đã nạp nhanh {done_count}/{total} clip từ cache...")

        # Warm up BOTH OpenCLIP & Face AI ONCE on single thread before fanning out worker threads
        if to_process and (self.settings.enable_clip_ai or self.settings.enable_face_ai):
            if progress_cb:
                progress_cb(done_count, total, "Đang khởi tạo Local AI (OpenCLIP CUDA + Face AI)...")
            if self.settings.enable_clip_ai:
                _ = self.clip_engine.is_available
            if self.settings.enable_face_ai:
                self.face_engine._lazy_init()

        workers = self.settings.max_workers if self.settings.max_workers > 0 else self.hardware.recommended_workers
        workers = max(1, min(workers, len(to_process) or 1))

        lock = threading.Lock()
        if to_process:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(self._analyze_single_video, f, folder): f for f in to_process}
                for fut in as_completed(fut_map):
                    if cancel_check and cancel_check():
                        for pending in fut_map:
                            pending.cancel()
                        break
                    vf = fut_map[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:
                        res = VideoAnalysisResult(file_path=vf, error=str(exc))
                    with lock:
                        results_map[vf] = res
                        done_count += 1
                        if done_count % 40 == 0:
                            self.clip_engine.empty_cuda_cache()
                            gc.collect()
                        if progress_cb:
                            prof_tag = res.metadata.camera_profile.profile_name
                            progress_cb(done_count, total, f"[{prof_tag}] {vf.name}")

        ordered = [results_map[f] for f in files if f in results_map]
        if ordered:
            pair_originals_and_proxies(ordered)
            save_folder_cache(folder, ordered)
        return ordered

    def analyze_video_files(
        self,
        files: Sequence[Path],
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> List[VideoAnalysisResult]:
        """
        Incrementally analyze ONLY the given video file(s) (e.g. dragged & dropped from Explorer)
        without re-scanning their parent folder! Automatically reuses per-folder cache when available.
        """
        valid_files: List[Path] = []
        seen: set[Path] = set()
        for p in files:
            try:
                rp = p.resolve()
            except Exception:
                rp = p
            if rp.exists() and rp.is_file() and rp not in seen:
                seen.add(rp)
                valid_files.append(p)

        total = len(valid_files)
        if total == 0:
            return []

        # Reuse cached entries from each dropped file's parent folder if valid
        parent_caches: Dict[Path, Dict[str, VideoAnalysisResult]] = {}
        results_map: Dict[Path, VideoAnalysisResult] = {}
        to_process: List[Path] = []

        for f in valid_files:
            parent = f.parent
            if parent not in parent_caches:
                parent_caches[parent] = load_folder_cache(parent)
            c = parent_caches[parent].get(str(f))
            try:
                st = f.stat()
            except Exception:
                continue
            if (
                c is not None
                and abs(c.mtime - st.st_mtime) < 1.0
                and c.file_size_bytes == st.st_size
                and not c.error
                and all(Path(tp).exists() for tp in c.thumbnail_paths[:1])
            ):
                ensure_clip_time_and_camera(c, root_folder=parent)
                evaluate_scores_and_tags(c, self.settings)
                results_map[f] = c
            else:
                to_process.append(f)

        done_count = len(results_map)
        if progress_cb and done_count > 0:
            progress_cb(done_count, total, f"Đã nạp nhanh {done_count}/{total} clip từ cache...")

        if to_process and (self.settings.enable_clip_ai or self.settings.enable_face_ai):
            if progress_cb:
                progress_cb(done_count, total, "Đang khởi tạo Local AI...")
            if self.settings.enable_clip_ai:
                _ = self.clip_engine.is_available
            if self.settings.enable_face_ai:
                self.face_engine._lazy_init()

        workers = self.settings.max_workers if self.settings.max_workers > 0 else self.hardware.recommended_workers
        workers = max(1, min(workers, len(to_process) or 1))
        lock = threading.Lock()

        if to_process:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(self._analyze_single_video, f, f.parent): f for f in to_process}
                for fut in as_completed(fut_map):
                    if cancel_check and cancel_check():
                        for pending in fut_map:
                            pending.cancel()
                        break
                    vf = fut_map[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:
                        res = VideoAnalysisResult(file_path=vf, error=str(exc))
                    with lock:
                        results_map[vf] = res
                        done_count += 1
                        if progress_cb:
                            prof_tag = res.metadata.camera_profile.profile_name
                            progress_cb(done_count, total, f"[{prof_tag}] {vf.name}")

        out_list = [results_map[f] for f in valid_files if f in results_map]
        if out_list:
            pair_originals_and_proxies(out_list)
        return out_list


def filter_and_sort_videos(
    items: Sequence[VideoAnalysisResult],
    criteria: FilterCriteria,
    clip_engine: Optional[LocalClipVideoEngine] = None,
) -> List[VideoAnalysisResult]:
    """Instant real-time filtering & sorting across all metadata, profile, technical, audio, and AI criteria."""
    # Optional Local AI Semantic Search scoring
    q_text = criteria.search_query.strip()
    q_vec: Optional[np.ndarray] = None
    if q_text and criteria.use_ai_semantic_search and clip_engine is not None and clip_engine.is_available:
        q_vec = clip_engine.encode_search_query(q_text)

    q_lower = q_text.lower()
    matched: List[VideoAnalysisResult] = []
    overlaps = find_multicam_overlaps(items) if criteria.only_multicam_overlap else {}

    for item in items:
        ensure_clip_time_and_camera(item)
        meta = item.metadata
        prof = meta.camera_profile

        # Compute live semantic similarity if query active
        sim = 0.0
        if q_vec is not None and item.clip_embedding:
            vec = np.asarray(item.clip_embedding, dtype=np.float32)
            if vec.shape == q_vec.shape:
                sim = float(np.dot(q_vec, vec))
        item.search_similarity = round(sim, 3)

        # Text / Semantic search gate (also matches user notes, feedback, real-time slot, camera unit, Proxy & NLE Bin!)
        if q_text:
            proxy_kw = "proxy" if (meta.is_proxy or meta.proxy_file_path) else ""
            text_hit = (
                q_lower in item.filename.lower()
                or q_lower in prof.profile_name.lower()
                or q_lower in prof.camera_make.lower()
                or q_lower in prof.camera_model.lower()
                or q_lower in meta.camera_unit.lower()
                or q_lower in meta.time_of_day.lower()
                or q_lower in meta.shoot_date.lower()
                or q_lower in meta.nle_source_app.lower()
                or q_lower in meta.nle_bin_name.lower()
                or (proxy_kw and q_lower in proxy_kw)
                or q_lower in item.user_note.lower()
                or any(q_lower in fb.text.lower() or q_lower in fb.category.lower() for fb in item.feedbacks)
                or any(q_lower in t.lower() for t in item.scene_tags)
                or any(q_lower in r.value.lower() for r in item.bad_reasons)
            )
            ai_hit = q_vec is not None and sim >= criteria.semantic_min_sim
            if not (text_hit or ai_hit):
                continue

        # Tab gates
        if criteria.tab_mode == "picked" and item.decision != ClipDecision.PICKED:
            continue
        if criteria.tab_mode == "bad":
            is_bad_live = item.overall_badness >= criteria.bad_sensitivity or len(item.bad_reasons) > 0
            if not is_bad_live:
                continue

        # Proxy & NLE Project Media Role Filters
        mr = criteria.media_role_filter
        if mr == "originals_only" and meta.is_proxy:
            continue
        elif mr == "proxies_only" and not meta.is_proxy:
            continue
        elif mr == "has_proxy" and (meta.is_proxy or not meta.proxy_file_path):
            continue
        elif mr == "nle_only" and not meta.nle_source_app:
            continue
        if criteria.nle_bins and (meta.nle_bin_name or "Chung") not in criteria.nle_bins:
            continue

        # Real-Time Shooting Schedule & Multi-Camera Filters
        if criteria.time_of_day_slots and meta.time_of_day not in criteria.time_of_day_slots:
            continue
        if criteria.shoot_dates and meta.shoot_date not in criteria.shoot_dates:
            continue
        if criteria.camera_units and meta.camera_unit not in criteria.camera_units:
            continue
        if criteria.only_multicam_overlap and overlaps.get(item.file_path, 0) <= 0:
            continue

        # Camera Color Profile filters
        if criteria.profile_names and prof.profile_name not in criteria.profile_names:
            continue
        if criteria.profile_families and prof.profile_family.value not in criteria.profile_families:
            continue
        if criteria.camera_makes and (prof.camera_make or "Không rõ") not in criteria.camera_makes:
            continue

        # Technical Metadata filters
        if criteria.resolutions and meta.resolution_tier not in criteria.resolutions:
            continue
        if criteria.orientations and meta.orientation not in criteria.orientations:
            continue
        if criteria.fps_buckets and meta.fps_bucket not in criteria.fps_buckets:
            continue
        if criteria.min_bit_depth > 0 and prof.bit_depth < criteria.min_bit_depth:
            continue
        if criteria.min_duration > 0 and meta.duration_sec < criteria.min_duration:
            continue
        if criteria.max_duration > 0 and meta.duration_sec > criteria.max_duration:
            continue
        if criteria.min_score > 0 and item.overall_score < criteria.min_score:
            continue
        if criteria.min_rating > 0 and item.rating < criteria.min_rating:
            continue
        if criteria.only_with_notes and not item.has_notes_or_feedback:
            continue
        if criteria.only_trimmed and not item.has_trim:
            continue

        # Bad reason filter
        if criteria.bad_reason_filter:
            item_reason_vals = {r.value for r in item.bad_reasons}
            if not (item_reason_vals & criteria.bad_reason_filter):
                continue

        # Scene AI Tag filter
        if criteria.scene_tag_filter:
            if not (set(item.scene_tags) & criteria.scene_tag_filter):
                continue

        # Audio filter
        af = criteria.audio_filter
        if af == "speech" and item.speech_ratio < 0.15:
            continue
        elif af == "mono_fix" and not item.needs_stereo_fix:
            continue
        elif af == "stereo_ok" and item.audio_channel_mode not in ("stereo", "dual_mono", "surround"):
            continue
        elif af == "silent" and not item.is_silent:
            continue
        elif af == "clipping" and VideoBadReason.AUDIO_CLIPPING not in item.bad_reasons:
            continue
        elif af == "noisy" and VideoBadReason.AUDIO_NOISY not in item.bad_reasons:
            continue
        elif af == "clean" and (
            item.is_silent
            or VideoBadReason.AUDIO_CLIPPING in item.bad_reasons
            or VideoBadReason.AUDIO_NOISY in item.bad_reasons
        ):
            continue

        # Faces filter
        ff = criteria.faces_filter
        if ff == "has_face" and item.face_count_max == 0:
            continue
        elif ff == "no_face" and item.face_count_max > 0:
            continue
        elif ff == "smiling" and item.smile_score < 0.35:
            continue

        matched.append(item)

    # Best tab: top N% cleanest high-scoring clips
    if criteria.tab_mode == "best" and matched:
        clean = [m for m in matched if m.overall_badness < criteria.bad_sensitivity]
        pool = clean if clean else matched
        pool.sort(key=lambda x: x.overall_score, reverse=True)
        keep_n = max(1, int(round(len(pool) * (criteria.best_top_percent / 100.0))))
        matched = pool[:keep_n]

    # Sorting
    sort_key = criteria.sort_by
    if q_text and q_vec is not None and sort_key == "name":
        sort_key = "semantic"

    if sort_key == "semantic":
        matched.sort(key=lambda x: (x.search_similarity, x.overall_score), reverse=True)
    elif sort_key == "time_asc":
        matched.sort(key=lambda x: (x.metadata.capture_timestamp, x.filename.lower()))
    elif sort_key == "time_desc":
        matched.sort(key=lambda x: (x.metadata.capture_timestamp, x.filename.lower()), reverse=True)
    elif sort_key == "time_slot_cam":
        matched.sort(
            key=lambda x: (
                x.metadata.shoot_date,
                TIME_SLOT_ORDER.get(x.metadata.time_of_day, 99),
                x.metadata.camera_unit.lower(),
                x.metadata.capture_timestamp,
            )
        )
    elif sort_key == "rating_desc":
        matched.sort(key=lambda x: (x.rating, x.overall_score), reverse=True)
    elif sort_key == "custom":
        matched.sort(key=lambda x: (x.custom_order, x.filename.lower()))
    elif sort_key == "score_desc":
        matched.sort(key=lambda x: x.overall_score, reverse=True)
    elif sort_key == "badness_desc":
        matched.sort(key=lambda x: x.overall_badness, reverse=True)
    elif sort_key == "aesthetic_desc":
        matched.sort(key=lambda x: x.aesthetic_score, reverse=True)
    elif sort_key == "shake_desc":
        matched.sort(key=lambda x: x.shake_score, reverse=True)
    elif sort_key == "duration_desc":
        matched.sort(key=lambda x: x.metadata.duration_sec, reverse=True)
    elif sort_key == "profile":
        matched.sort(key=lambda x: (x.metadata.camera_profile.profile_name, x.filename.lower()))
    else:
        matched.sort(key=lambda x: x.filename.lower())

    return matched
