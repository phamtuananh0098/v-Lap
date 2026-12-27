"""Local Ollama Vision-Language Model (VLM) Shortlist Verifier for Video Clips.

Composes a clean 2x2 keyframe contact sheet of a video clip and sends it to local Ollama
(e.g. qwen2.5vl:7b / qwen2.5vl:3b / llava / gemma3) for human-like director critique.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from PIL import Image

from core.models import VideoAnalysisResult

ProgressCB = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]


@dataclass
class VideoVLMVerdict:
    file_path: Path
    is_bad: bool = False
    rating: float = 5.0
    note: str = ""
    error: Optional[str] = None


_VIDEO_VLM_PROMPT = (
    "You are a senior video editor & cinematographer culling raw camera footage. "
    "The image is a 2x2 chronological contact sheet of 4 frames from ONE video clip. "
    "Evaluate carefully:\n"
    "1. Focus / sharpness on main subject (ignore artistic background bokeh).\n"
    "2. Framing, composition, exposure & lighting (note: flat/desaturated image may be intentional Log profile like S-Log/C-Log/D-Log, do NOT mark Log footage bad just for being flat!).\n"
    "3. Accidental shot, lens cap, severe camera motion blur, or awkward subject expression.\n"
    "4. Overall cinematic usefulness (0 to 10).\n"
    "Respond ONLY with valid JSON:\n"
    '{"is_bad": true/false, "rating": 0-10, "note": "short Vietnamese reason (<= 15 words)"}'
)


def _build_contact_sheet_b64(thumb_paths: List[str], tile_w: int = 448, tile_h: int = 252) -> Optional[str]:
    imgs: List[Image.Image] = []
    for p in thumb_paths:
        fp = Path(p)
        if fp.exists():
            try:
                im = Image.open(fp).convert("RGB")
                imgs.append(im)
            except Exception:
                pass
    if not imgs:
        return None

    # Select 4 evenly spaced frames (pad with last if fewer)
    if len(imgs) >= 4:
        chosen = [imgs[0], imgs[len(imgs) // 3], imgs[(2 * len(imgs)) // 3], imgs[-1]]
    else:
        chosen = (imgs + [imgs[-1]] * 4)[:4]

    sheet = Image.new("RGB", (tile_w * 2, tile_h * 2), (16, 16, 18))
    positions = [(0, 0), (tile_w, 0), (0, tile_h), (tile_w, tile_h)]
    for im, (px, py) in zip(chosen, positions):
        resized = im.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        sheet.paste(resized, (px, py))

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_verdict(text: str, path: Path) -> VideoVLMVerdict:
    cleaned = text.strip()
    if "```" in cleaned:
        for part in cleaned.split("```"):
            p = part.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{"):
                cleaned = p
                break
    s, e = cleaned.find("{"), cleaned.rfind("}")
    if s != -1 and e != -1:
        cleaned = cleaned[s : e + 1]
    data = json.loads(cleaned)
    return VideoVLMVerdict(
        file_path=path,
        is_bad=bool(data.get("is_bad", False)),
        rating=float(data.get("rating", 5.0)),
        note=str(data.get("note", "")).strip(),
    )


def verify_video_with_ollama(
    item: VideoAnalysisResult,
    ollama_url: str = "http://localhost:11434",
    model: str = "qwen2.5vl:7b",
) -> VideoVLMVerdict:
    b64 = _build_contact_sheet_b64(item.thumbnail_paths)
    if not b64:
        return VideoVLMVerdict(file_path=item.file_path, error="Không có thumbnail để gửi VLM")

    profile_hint = f"Camera profile detected: {item.metadata.camera_profile.profile_name} ({item.metadata.camera_profile.bit_depth}-bit)."
    payload = {
        "model": model,
        "prompt": f"{_VIDEO_VLM_PROMPT}\nContext: {profile_hint}",
        "images": [b64],
        "stream": False,
        "format": "json",
    }
    url = ollama_url.rstrip("/") + "/api/generate"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return _parse_verdict(body.get("response", "{}"), item.file_path)
    except Exception as exc:
        return VideoVLMVerdict(file_path=item.file_path, error=str(exc))


def verify_shortlist_ollama(
    items: Sequence[VideoAnalysisResult],
    ollama_url: str = "http://localhost:11434",
    model: str = "qwen2.5vl:7b",
    progress_cb: Optional[ProgressCB] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> Dict[Path, VideoVLMVerdict]:
    results: Dict[Path, VideoVLMVerdict] = {}
    total = len(items)
    for idx, item in enumerate(items, start=1):
        if cancel_check and cancel_check():
            break
        if progress_cb:
            progress_cb(idx, total, f"Ollama VLM ({model}): {item.filename}")
        verdict = verify_video_with_ollama(item, ollama_url=ollama_url, model=model)
        results[item.file_path] = verdict
        if not verdict.error:
            item.vlm_checked = True
            item.vlm_is_bad = verdict.is_bad
            item.vlm_rating = verdict.rating
            item.vlm_note = verdict.note
    return results
