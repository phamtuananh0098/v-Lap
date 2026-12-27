"""Hardware capability detection and optimal local AI / FFmpeg tuning."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

from core.paths import find_executable


@dataclass
class HardwareProfile:
    cpu_name: str = "Unknown CPU"
    cpu_cores: int = 4
    ram_gb: float = 16.0
    gpu_name: str = "None (CPU only)"
    gpu_vram_gb: float = 0.0
    cuda_available: bool = False
    torch_device: str = "cpu"
    ffmpeg_path: Optional[str] = None
    ffprobe_path: Optional[str] = None
    nvdec_available: bool = False
    ollama_running: bool = False
    ollama_models: List[str] = None
    recommended_workers: int = 4
    recommended_clip_batch: int = 8

    def __post_init__(self) -> None:
        if self.ollama_models is None:
            self.ollama_models = []

    @property
    def summary_badge(self) -> str:
        gpu = f"{self.gpu_name} ({self.gpu_vram_gb:.0f}GB CUDA)" if self.cuda_available else "CPU Mode"
        nvdec = " · NVDEC" if self.nvdec_available else ""
        return f"{gpu}{nvdec} · {self.cpu_cores}T · {self.ram_gb:.0f}GB RAM"


def _run_quiet(cmd: List[str], timeout: float = 4.0) -> str:
    try:
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout, **kwargs)
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def detect_hardware(ollama_url: str = "http://localhost:11434") -> HardwareProfile:
    hp = HardwareProfile()
    hp.cpu_cores = os.cpu_count() or 4
    hp.cpu_name = platform.processor() or "CPU"

    # Windows richer CPU & RAM query
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                hp.ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 1)
        except Exception:
            pass

    # Fast NVIDIA GPU detection via nvidia-smi first (~50ms, avoids slow 2GB PyTorch CUDA DLL load at GUI startup!)
    smi = _run_quiet(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if smi:
        first = smi.splitlines()[0].split(",")
        if len(first) >= 2:
            hp.gpu_name = first[0].strip()
            try:
                hp.gpu_vram_gb = round(float(first[1].strip()) / 1024.0, 1)
            except ValueError:
                pass
            hp.cuda_available = True
            hp.torch_device = "cuda"

    # Fallback to PyTorch probe only if torch is already imported in sys.modules
    if not hp.cuda_available and "torch" in sys.modules:
        try:
            import torch

            if torch.cuda.is_available():
                hp.cuda_available = True
                hp.torch_device = "cuda"
                props = torch.cuda.get_device_properties(0)
                hp.gpu_name = props.name
                hp.gpu_vram_gb = round(props.total_memory / (1024 ** 3), 1)
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                hp.torch_device = "mps"
                hp.gpu_name = "Apple Silicon MPS"
        except Exception:
            pass

    # FFmpeg / FFprobe & NVDEC detection
    hp.ffmpeg_path = find_executable("ffmpeg")
    hp.ffprobe_path = find_executable("ffprobe")
    if hp.ffmpeg_path and (hp.cuda_available or "NVIDIA" in hp.gpu_name.upper()):
        hwaccels = _run_quiet([hp.ffmpeg_path, "-hide_banner", "-hwaccels"])
        if "cuda" in hwaccels.lower():
            hp.nvdec_available = True

    # Ollama local VLM probe
    try:
        req = urllib.request.Request(f"{ollama_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.2) as resp:
            import json

            data = json.loads(resp.read().decode("utf-8"))
            hp.ollama_running = True
            hp.ollama_models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        hp.ollama_running = False

    # Auto-tune worker threads & GPU batch size for the machine
    # e.g., i5-12600K (16 logical threads) + 32GB RAM + RTX 2070 Super (8GB VRAM) -> 6 decode workers, batch 16
    if hp.cpu_cores >= 12 and hp.ram_gb >= 24:
        hp.recommended_workers = 6
    elif hp.cpu_cores >= 8:
        hp.recommended_workers = 4
    else:
        hp.recommended_workers = max(2, hp.cpu_cores // 2)

    if hp.cuda_available:
        if hp.gpu_vram_gb >= 12:
            hp.recommended_clip_batch = 32
        elif hp.gpu_vram_gb >= 7:
            hp.recommended_clip_batch = 16
        else:
            hp.recommended_clip_batch = 8
    else:
        hp.recommended_clip_batch = 4

    return hp
