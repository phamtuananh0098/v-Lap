"""Local AI Visual Engines for VideoPickLab:
1. GPU-accelerated OpenCLIP (ViT-B-32, FP16 on CUDA) + LAION Aesthetic Predictor v2
   - Cinema aesthetic score (0..10)
   - Zero-shot cinematic quality vs amateur blurry/shaky score
   - Zero-shot Scene Auto-Tagging (14 rich video categories)
   - Cached 512-dim normalized visual embeddings for instant AI Semantic Search (VI + EN)
2. Local Face & Expression Engine (MediaPipe FaceLandmarker / OpenCV Haar fallback)
   - Face count, presence ratio, closed eyes, smile score, primary face crop bbox
"""

from __future__ import annotations

import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.paths import get_models_dir

# Lazy-loaded inside LocalClipVideoEngine._lazy_init() so v-Lap.exe opens in <2 seconds!
torch = None
open_clip = None
HAS_TORCH = False
HAS_OPENCLIP = False


def _ensure_clip_imports() -> bool:
    global torch, open_clip, HAS_TORCH, HAS_OPENCLIP
    if torch is None:
        try:
            import torch as _t

            torch = _t
            HAS_TORCH = True
        except Exception:
            HAS_TORCH = False
    if open_clip is None:
        try:
            import open_clip as _oc

            open_clip = _oc
            HAS_OPENCLIP = True
        except Exception:
            HAS_OPENCLIP = False
    return HAS_TORCH and HAS_OPENCLIP


LAION_AESTHETIC_URL = (
    "https://github.com/LAION-AI/aesthetic-predictor/raw/main/sa_0_4_vit_b_32_linear.pth"
)
MEDIAPIPE_FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# Zero-shot video scene categories: (display_label_vi, clip_prompt_en)
SCENE_CATEGORIES: List[Tuple[str, str]] = [
    ("Chân dung / Cận cảnh", "close-up portrait of a person, shallow depth of field, cinema lens"),
    ("Cưới / Cặp đôi", "wedding couple bride and groom romantic moment ceremony celebration"),
    ("Phỏng vấn / Talking Head", "person speaking to camera interview talking head vlog studio microphone"),
    ("Sự kiện / Đám đông", "event party concert crowd celebration people gathering"),
    ("Phong cảnh / Thiên nhiên", "scenic landscape nature mountains ocean sunset forest wide shot"),
    ("Flycam / Drone", "aerial drone top-down view from high above landscape city beach"),
    ("Đô thị / Kiến trúc", "city street urban architecture buildings skyline traffic"),
    ("Đêm / Ánh sáng yếu", "night scene low light neon city lights evening dark atmosphere"),
    ("Trong nhà / Studio", "indoor interior room office studio lighting"),
    ("Hành động / Chuyển động", "fast action sports running dancing dynamic movement"),
    ("Sản phẩm / Chi tiết B-Roll", "product commercial macro close-up detail object b-roll shot"),
    ("Ẩm thực / Quán cafe", "food dish coffee drink restaurant table culinary cinematography"),
    ("Xe cộ / Du lịch", "car motorcycle road trip travel highway vehicle shot"),
    ("Hoàng hôn / Golden Hour", "golden hour warm sunset sunlight lens flare backlit silhouette"),
]

# Common Vietnamese -> English query expansions so Vietnamese users can search naturally in OpenCLIP!
_VI_EN_MAP: Dict[str, str] = {
    "cô dâu": "bride wedding dress",
    "chú rể": "groom wedding suit",
    "đám cưới": "wedding ceremony",
    "cưới": "wedding couple",
    "cười": "smiling happy laughing",
    "khóc": "crying emotional tears",
    "người": "person people human",
    "chân dung": "portrait face close up",
    "cận cảnh": "close up macro detail",
    "toàn cảnh": "wide establishing shot",
    "phỏng vấn": "interview talking head speaking to camera",
    "nói chuyện": "person talking speaking",
    "biển": "ocean beach sea waves",
    "núi": "mountain landscape nature",
    "hoàng hôn": "sunset golden hour warm light",
    "bình minh": "sunrise morning light",
    "đêm": "night dark neon lights",
    "thành phố": "city urban buildings street",
    "đường phố": "street road traffic",
    "trong nhà": "indoor room interior",
    "ngoài trời": "outdoor daylight outside",
    "đồ ăn": "food dish meal restaurant",
    "cà phê": "coffee cafe cup drink",
    "xe": "car vehicle driving road",
    "hoa": "flowers bouquet floral",
    "nhẫn": "wedding ring jewelry close up",
    "máy bay": "airplane airport",
    "flycam": "aerial drone view from above",
    "drone": "aerial drone shot from above",
    "sân khấu": "stage concert spotlight performance",
    "nhảy": "dancing party movement",
    "chạy": "running sport action",
    "trẻ em": "child kid baby",
    "gia đình": "family group photo",
    "sản phẩm": "product commercial studio",
    "đẹp": "cinematic beautiful aesthetic",
    "mưa": "rain wet weather",
    "rừng": "forest trees green nature",
}


def expand_bilingual_query(query: str) -> str:
    """Translate/augment Vietnamese search phrases into CLIP-friendly English descriptors."""
    q = query.strip()
    if not q:
        return ""
    low = q.lower()
    additions: List[str] = []
    for vi, en in _VI_EN_MAP.items():
        if vi in low:
            additions.append(en)
    if additions:
        return f"{q}, " + ", ".join(additions)
    return q


@dataclass
class ClipVideoInference:
    aesthetic_score: float = 5.0
    clip_quality_score: float = 0.5
    scene_tags: List[str] = field(default_factory=list)
    embedding: List[float] = field(default_factory=list)


class LocalClipVideoEngine:
    """Thread-safe CUDA/CPU OpenCLIP ViT-B-32 + LAION Aesthetic v2 engine for video keyframes."""

    def __init__(self, use_gpu: bool = True) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._available = False
        self._use_gpu = use_gpu
        self._device = "cpu"
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._laion_head = None
        self._quality_text_feats = None
        self._scene_text_feats = None
        self._text_cache: Dict[str, np.ndarray] = {}

    @property
    def device(self) -> str:
        if not self._initialized:
            self._lazy_init()
        return self._device

    @property
    def is_available(self) -> bool:
        if not self._initialized:
            self._lazy_init()
        return self._available

    def _lazy_init(self) -> None:
        with self._lock:
            if self._initialized:
                return
            self._initialized = True
            if not _ensure_clip_imports():
                return
            try:
                if self._use_gpu and torch.cuda.is_available():
                    self._device = "cuda"
                elif self._use_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self._device = "mps"
                else:
                    self._device = "cpu"

                cache_dir = str(get_models_dir(create=True) / "openclip")

                # CRITICAL WINDOWS FIX: safetensors' default mmap backend (`load_file(..., backend="mmap")`)
                # triggers intermittent Windows Access Violations (0xC0000005) in `torch/storage.py:__getitem__`
                # when invoked from a Qt QThread alongside PySide6 GUI! Bypass mmap by reading pure bytes into RAM.
                try:
                    import safetensors.torch as _st_torch

                    if not getattr(_st_torch, "_vlap_nommap_patched", False):
                        _orig_load = _st_torch.load

                        def _safe_load_file(filename, device="cpu", **_kw):
                            raw = Path(filename).read_bytes()
                            sd = _orig_load(raw)
                            if device and str(device) != "cpu":
                                sd = {k: v.to(device) for k, v in sd.items()}
                            return sd

                        _st_torch.load_file = _safe_load_file
                        _st_torch._vlap_nommap_patched = True
                except Exception:
                    pass

                # Always load weights on CPU first, then move cleanly to CUDA/MPS!
                model, _, preprocess = open_clip.create_model_and_transforms(
                    "ViT-B-32",
                    pretrained="laion2b_s34b_b79k",
                    device="cpu",
                    cache_dir=cache_dir,
                )
                model = model.to(self._device)
                model.eval()
                tokenizer = open_clip.get_tokenizer("ViT-B-32")

                quality_prompts = [
                    "cinematic professional film footage, razor sharp focus, balanced exposure, beautiful composition, steady camera",
                    "amateur accidental blurry video frame, motion blur, out of focus, shaky messy framing, bad lighting",
                ]
                scene_prompts = [p for _, p in SCENE_CATEGORIES]

                with torch.no_grad():
                    q_tok = tokenizer(quality_prompts).to(self._device)
                    q_feat = model.encode_text(q_tok)
                    q_feat = q_feat / q_feat.norm(dim=-1, keepdim=True)

                    s_tok = tokenizer(scene_prompts).to(self._device)
                    s_feat = model.encode_text(s_tok)
                    s_feat = s_feat / s_feat.norm(dim=-1, keepdim=True)

                self._model = model
                self._preprocess = preprocess
                self._tokenizer = tokenizer
                self._quality_text_feats = q_feat.float()
                self._scene_text_feats = s_feat.float()
                self._load_laion_head()
                self._available = True
            except Exception:
                self._available = False

    def _load_laion_head(self) -> None:
        try:
            weights_path = get_models_dir(create=True) / "sa_0_4_vit_b_32_linear.pth"
            if not weights_path.exists():
                req = urllib.request.Request(LAION_AESTHETIC_URL, headers={"User-Agent": "VideoPickLab/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    weights_path.write_bytes(resp.read())
            if weights_path.exists() and weights_path.stat().st_size > 256:
                state = torch.load(str(weights_path), map_location=self._device, weights_only=True)
                head = torch.nn.Linear(512, 1).to(self._device)
                head.load_state_dict(state)
                head.eval()
                self._laion_head = head
        except Exception:
            self._laion_head = None

    def analyze_keyframes(self, rgb_frames: List[np.ndarray]) -> ClipVideoInference:
        """Batch-encode video keyframes on GPU/CPU to compute aesthetic, quality, scene tags, and mean embedding."""
        out = ClipVideoInference()
        if not rgb_frames or not self.is_available:
            return out

        with self._lock:
            try:
                tensors = [self._preprocess(Image.fromarray(f)) for f in rgb_frames]
                batch = torch.stack(tensors, dim=0).to(self._device)
                with torch.no_grad():
                    if self._device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            img_feats = self._model.encode_image(batch)
                    else:
                        img_feats = self._model.encode_image(batch)

                    img_feats = img_feats.float()
                    img_feats = img_feats / (img_feats.norm(dim=-1, keepdim=True) + 1e-8)

                    # Mean video embedding (re-normalized)
                    mean_feat = img_feats.mean(dim=0, keepdim=True)
                    mean_feat = mean_feat / (mean_feat.norm(dim=-1, keepdim=True) + 1e-8)

                    # Zero-shot cinema quality probability
                    q_logits = (100.0 * img_feats @ self._quality_text_feats.T).softmax(dim=-1)
                    out.clip_quality_score = round(float(q_logits[:, 0].mean().item()), 3)

                    # LAION Aesthetic v2 score (0..10)
                    if self._laion_head is not None:
                        aes_vals = self._laion_head(img_feats).squeeze(-1)
                        # Weight slightly toward the best frames (70% mean + 30% max) since a great clip has hero moments
                        aes = 0.7 * float(aes_vals.mean().item()) + 0.3 * float(aes_vals.max().item())
                        out.aesthetic_score = round(float(np.clip(aes, 1.0, 10.0)), 2)
                    else:
                        out.aesthetic_score = round(float(np.clip(3.2 + out.clip_quality_score * 5.2, 1.0, 10.0)), 2)

                    # Top Zero-Shot Scene Tags
                    s_sims = (mean_feat @ self._scene_text_feats.T).squeeze(0).cpu().numpy()
                    ranked = np.argsort(-s_sims)
                    tags: List[str] = []
                    for idx in ranked[:3]:
                        if float(s_sims[idx]) >= 0.215:
                            tags.append(SCENE_CATEGORIES[int(idx)][0])
                    out.scene_tags = tags

                    out.embedding = [round(float(x), 4) for x in mean_feat.squeeze(0).cpu().tolist()]
            except Exception:
                pass
        return out

    def empty_cuda_cache(self) -> None:
        if self._device == "cuda" and torch is not None:
            with self._lock:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def encode_search_query(self, query: str) -> Optional[np.ndarray]:
        """Encode user text query (cached) into a normalized 512-dim CLIP vector for instant search."""
        q = expand_bilingual_query(query)
        if not q or not self.is_available:
            return None
        if q in self._text_cache:
            return self._text_cache[q]
        with self._lock:
            try:
                tok = self._tokenizer([q]).to(self._device)
                with torch.no_grad():
                    feat = self._model.encode_text(tok).float()
                    feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-8)
                vec = feat.squeeze(0).cpu().numpy().astype(np.float32)
                self._text_cache[q] = vec
                return vec
            except Exception:
                return None


@dataclass
class FaceVideoMetrics:
    face_count_max: int = 0
    face_presence_ratio: float = 0.0
    closed_eyes_ratio: float = 0.0
    smile_score: float = 0.0
    awkward_expr_score: float = 0.0
    face_sharpness: float = 0.0


class LocalFaceEngine:
    """
    Local face & expression analyzer for video keyframes.
    Uses MediaPipe FaceLandmarker (blendshapes: eyeBlink, mouthSmile, jawOpen) when available,
    with automatic ultra-fast OpenCV Haar cascade fallback so it never crashes.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._landmarker = None
        self._haar_face = None
        self._haar_eye = None

    def _lazy_init(self) -> None:
        with self._lock:
            if self._initialized:
                return
            self._initialized = True
            # Always prepare lightweight Haar fallback
            try:
                face_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
                eye_xml = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
                if face_xml.exists():
                    self._haar_face = cv2.CascadeClassifier(str(face_xml))
                if eye_xml.exists():
                    self._haar_eye = cv2.CascadeClassifier(str(eye_xml))
            except Exception:
                pass

            # Try MediaPipe FaceLandmarker (tasks API)
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                model_path = get_models_dir(create=True) / "face_landmarker.task"
                if not model_path.exists():
                    req = urllib.request.Request(MEDIAPIPE_FACE_URL, headers={"User-Agent": "VideoPickLab/1.0"})
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        model_path.write_bytes(resp.read())

                if model_path.exists() and model_path.stat().st_size > 100_000:
                    opts = mp_vision.FaceLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                        output_face_blendshapes=True,
                        num_faces=4,
                        min_face_detection_confidence=0.45,
                    )
                    self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
            except Exception:
                self._landmarker = None

    def analyze_keyframes(self, rgb_frames: List[np.ndarray]) -> FaceVideoMetrics:
        metrics = FaceVideoMetrics()
        if not rgb_frames:
            return metrics
        if not self._initialized:
            self._lazy_init()

        frames_with_face = 0
        closed_eye_frames = 0
        smiles: List[float] = []
        awkwards: List[float] = []
        sharp_vals: List[float] = []

        for rgb in rgb_frames:
            h, w = rgb.shape[:2]
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

            if self._landmarker is not None:
                try:
                    import mediapipe as mp

                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                    with self._lock:
                        res = self._landmarker.detect(mp_img)
                    n_faces = len(res.face_landmarks) if res.face_landmarks else 0
                    if n_faces > 0:
                        frames_with_face += 1
                        metrics.face_count_max = max(metrics.face_count_max, n_faces)
                        # Primary face bbox sharpness
                        lm = res.face_landmarks[0]
                        xs = [p.x * w for p in lm]
                        ys = [p.y * h for p in lm]
                        x1, x2 = max(0, int(min(xs))), min(w, int(max(xs)))
                        y1, y2 = max(0, int(min(ys))), min(h, int(max(ys)))
                        if x2 - x1 > 16 and y2 - y1 > 16:
                            crop = gray[y1:y2, x1:x2]
                            sharp_vals.append(float(cv2.Laplacian(crop, cv2.CV_64F).var()))

                        if res.face_blendshapes:
                            bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
                            blink = 0.5 * (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0))
                            smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
                            jaw = bs.get("jawOpen", 0.0)
                            frown = 0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0))
                            if blink > 0.58 and smile < 0.45:
                                closed_eye_frames += 1
                            smiles.append(smile)
                            awk = max(0.0, (jaw * 0.6 + frown * 0.6) - smile * 0.5)
                            awkwards.append(min(1.0, awk))
                    continue
                except Exception:
                    pass

            # Fast OpenCV Haar fallback (strictly locked because cv2.CascadeClassifier is NOT thread-safe!)
            if self._haar_face is not None:
                try:
                    with self._lock:
                        faces = self._haar_face.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
                    n_faces = len(faces)
                    if n_faces > 0:
                        frames_with_face += 1
                        metrics.face_count_max = max(metrics.face_count_max, n_faces)
                        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                        crop = gray[fy : fy + fh, fx : fx + fw]
                        sharp_vals.append(float(cv2.Laplacian(crop, cv2.CV_64F).var()))
                except Exception:
                    pass

        total = len(rgb_frames)
        metrics.face_presence_ratio = round(frames_with_face / total, 3)
        if frames_with_face > 0:
            metrics.closed_eyes_ratio = round(closed_eye_frames / frames_with_face, 3)
        if smiles:
            metrics.smile_score = round(float(max(smiles)), 3)
        if awkwards:
            metrics.awkward_expr_score = round(float(np.mean(awkwards)), 3)
        if sharp_vals:
            metrics.face_sharpness = round(float(np.mean(sharp_vals)), 1)
        return metrics
