"""Pre-download Local AI models offline (OpenCLIP ViT-B-32, LAION Aesthetic v2, MediaPipe FaceLandmarker)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ai_engines import LocalClipVideoEngine, LocalFaceEngine


def main() -> int:
    print("1/2 Đang tải & khởi tạo OpenCLIP ViT-B-32 + LAION Aesthetic v2...")
    clip = LocalClipVideoEngine(use_gpu=True)
    print(f"    -> Sẵn sàng: {clip.is_available} (device={clip.device})")

    print("2/2 Đang tải & khởi tạo MediaPipe FaceLandmarker...")
    face = LocalFaceEngine()
    face._lazy_init()
    print(f"    -> MediaPipe ready: {face._landmarker is not None}")
    print("Hoàn tất chuẩn bị model Local AI!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
