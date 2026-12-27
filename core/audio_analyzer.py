"""Local Audio Quality, Channel Layout (Mono / Left-Only / Right-Only / Dual-Mono / Stereo)
& Speech (VAD) Analyzer using FFmpeg PCM streaming + NumPy.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from core.paths import find_executable


@dataclass
class AudioAnalysisMetrics:
    rms_db: float = -96.0
    peak_db: float = -96.0
    left_rms_db: float = -96.0
    right_rms_db: float = -96.0
    channel_mode: str = "no_audio"     # no_audio | mono | one_sided_left | one_sided_right | dual_mono | stereo | surround
    clipping_ratio: float = 0.0
    noise_score: float = 0.0
    speech_ratio: float = 0.0
    is_silent: bool = True


def _extract_pcm(
    video_path: Path,
    duration_sec: float,
    ffmpeg_path: str,
    channels: int = 1,
    sample_rate: int = 16000,
    max_analyze_sec: float = 90.0,
) -> Optional[np.ndarray]:
    """Stream float32 PCM (1ch or 2ch interleaved) from video via FFmpeg without temp files."""
    kwargs = {"creationflags": 0x08000000} if os.name == "nt" else {}
    out_ch = 2 if channels >= 2 else 1

    start_sec = 0.0
    read_dur = min(duration_sec if duration_sec > 0 else max_analyze_sec, max_analyze_sec)
    if duration_sec > max_analyze_sec:
        start_sec = min(duration_sec * 0.1, 30.0)

    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{start_sec:.2f}",
        "-t", f"{read_dur:.2f}",
        "-i", str(video_path),
        "-vn",
        "-ac", str(out_ch),
        "-ar", str(sample_rate),
        "-f", "f32le",
        "pipe:1",
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=15, **kwargs)
        if not raw or len(raw) < 640 * out_ch:
            return None
        audio = np.frombuffer(raw, dtype=np.float32)
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
        if out_ch == 2:
            n_pairs = len(audio) // 2
            return audio[: n_pairs * 2].reshape(n_pairs, 2)
        return audio
    except Exception:
        return None


def analyze_audio(
    video_path: Path,
    has_audio: bool,
    duration_sec: float,
    audio_channels: int = 2,
    ffmpeg_path: Optional[str] = None,
) -> AudioAnalysisMetrics:
    """
    Compute loudness (RMS/Peak dBFS), Left/Right channel balance & Mono/One-Sided/Stereo detection,
    clipping, background noise/wind score, silence, and speech ratio (VAD).
    """
    metrics = AudioAnalysisMetrics()
    if not has_audio or audio_channels <= 0:
        metrics.channel_mode = "no_audio"
        return metrics

    ffmpeg = ffmpeg_path or find_executable("ffmpeg")
    if not ffmpeg:
        metrics.channel_mode = "mono" if audio_channels == 1 else ("surround" if audio_channels > 2 else "stereo")
        return metrics

    sr = 16000
    raw_pcm = _extract_pcm(video_path, duration_sec, ffmpeg, channels=audio_channels, sample_rate=sr)
    if raw_pcm is None or len(raw_pcm) < sr // 4:
        metrics.channel_mode = "mono" if audio_channels == 1 else "stereo"
        return metrics

    # --- Channel Mode & Left/Right Balance Analysis ---
    if audio_channels == 1 or raw_pcm.ndim == 1:
        samples = raw_pcm if raw_pcm.ndim == 1 else raw_pcm[:, 0]
        rms_v = float(np.sqrt(np.mean(samples ** 2)) + 1e-10)
        db_v = round(float(20.0 * np.log10(rms_v)), 1)
        metrics.left_rms_db = db_v
        metrics.right_rms_db = db_v
        metrics.channel_mode = "mono"
    else:
        left = raw_pcm[:, 0]
        right = raw_pcm[:, 1]
        l_rms = float(np.sqrt(np.mean(left ** 2)) + 1e-10)
        r_rms = float(np.sqrt(np.mean(right ** 2)) + 1e-10)
        l_db = round(float(20.0 * np.log10(l_rms)), 1)
        r_db = round(float(20.0 * np.log10(r_rms)), 1)
        metrics.left_rms_db = l_db
        metrics.right_rms_db = r_db

        # Mixdown to mono for loudness/VAD/noise analysis (use louder channel if one-sided so VAD still works!)
        if audio_channels > 2:
            metrics.channel_mode = "surround"
            samples = 0.5 * (left + right)
        elif l_db > -48.0 and (l_db - r_db) >= 18.0 and r_db < -50.0:
            # Classic single mic recorded on Channel 1 (Left only, Right silent!)
            metrics.channel_mode = "one_sided_left"
            samples = left
        elif r_db > -48.0 and (r_db - l_db) >= 18.0 and l_db < -50.0:
            # Classic single mic recorded on Channel 2 (Right only, Left silent!)
            metrics.channel_mode = "one_sided_right"
            samples = right
        else:
            # Check correlation between L and R to distinguish Dual-Mono vs True Stereo
            diff_rms = float(np.sqrt(np.mean((left - right) ** 2)) + 1e-10)
            sum_rms = float(np.sqrt(np.mean((left + right) ** 2)) + 1e-10)
            side_ratio = diff_rms / sum_rms
            if abs(l_db - r_db) < 0.8 and side_ratio < 0.025 and max(l_db, r_db) > -52.0:
                metrics.channel_mode = "dual_mono"
            else:
                metrics.channel_mode = "stereo"
            samples = 0.5 * (left + right)

    abs_s = np.abs(samples)
    rms = float(np.sqrt(np.mean(samples ** 2)) + 1e-10)
    peak = float(np.max(abs_s) + 1e-10)

    metrics.rms_db = round(float(20.0 * np.log10(rms)), 1)
    metrics.peak_db = round(float(20.0 * np.log10(peak)), 1)

    if metrics.rms_db < -52.0 and metrics.peak_db < -38.0:
        metrics.is_silent = True
        return metrics
    metrics.is_silent = False

    clipped_mask = abs_s >= 0.985
    if np.any(clipped_mask):
        consec = clipped_mask[:-1] & clipped_mask[1:]
        metrics.clipping_ratio = round(float(np.mean(consec)), 5)

    win = 480
    n_frames = len(samples) // win
    if n_frames < 3:
        return metrics

    frames = samples[: n_frames * win].reshape(n_frames, win)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    frame_db = 20.0 * np.log10(frame_rms)

    noise_floor_db = float(np.percentile(frame_db, 15))
    signal_db = float(np.percentile(frame_db, 85))
    snr_db = max(0.0, signal_db - noise_floor_db)

    windowed = frames * np.hanning(win)[None, :]
    spec = np.abs(np.fft.rfft(windowed, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)

    low_rumble_mask = freqs < 180.0
    speech_band_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    hiss_mask = freqs > 4500.0

    total_e = np.sum(spec, axis=1)
    speech_e_ratio = np.sum(spec[:, speech_band_mask], axis=1) / total_e
    rumble_ratio = np.sum(spec[:, low_rumble_mask], axis=1) / total_e
    hiss_ratio = np.sum(spec[:, hiss_mask], axis=1) / total_e

    geo_mean = np.exp(np.mean(np.log(spec + 1e-12), axis=1))
    arith_mean = np.mean(spec, axis=1)
    flatness = geo_mean / (arith_mean + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)

    active_thresh = max(-42.0, noise_floor_db + 6.0)
    is_speech_frame = (
        (frame_db > active_thresh)
        & (speech_e_ratio > 0.42)
        & (flatness < 0.35)
        & (zcr > 0.02)
        & (zcr < 0.32)
    )
    metrics.speech_ratio = round(float(np.mean(is_speech_frame)), 3)

    high_floor_penalty = np.clip((noise_floor_db - (-38.0)) / 24.0, 0.0, 1.0)
    low_snr_penalty = np.clip((12.0 - snr_db) / 12.0, 0.0, 1.0) if metrics.rms_db > -36.0 else 0.0
    wind_penalty = np.clip((float(np.mean(rumble_ratio)) - 0.50) / 0.35, 0.0, 1.0)
    hiss_penalty = np.clip((float(np.mean(hiss_ratio)) - 0.35) / 0.35, 0.0, 1.0)
    flat_penalty = np.clip((float(np.mean(flatness)) - 0.35) / 0.40, 0.0, 1.0)

    noise_score = (
        0.35 * high_floor_penalty
        + 0.20 * low_snr_penalty
        + 0.25 * wind_penalty
        + 0.10 * hiss_penalty
        + 0.10 * flat_penalty
    )
    metrics.noise_score = round(float(np.clip(noise_score, 0.0, 1.0)), 3)
    return metrics
