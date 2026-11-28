"""
Inference wrapper shared by the FastAPI service and the Streamlit app.

    from src.inference import Predictor
    pred = Predictor("models")          # loads every *.pt in the folder
    pred.predict(open("photo.jpg", "rb").read(), explain=True)
"""

import base64
import io
import math
import os
import time
from pathlib import Path

import torch
from PIL import Image

from . import config
from .checkpoint import load_checkpoint
from .transforms import build_eval_transform, jpeg_compress, perturb
from .utils import get_device

MAX_PIXELS = 40_000_000  # refuse absurdly large images (decompression bombs)


def verdict_from_prob(p: float, low: float = 0.35, high: float = 0.65) -> str:
    if p >= high:
        return "AI-generated"
    if p <= low:
        return "Real"
    return "Uncertain"


def load_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes to RGB. The original file format is kept in
    `img.format` because the model input normalisation depends on it."""
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    img = Image.open(io.BytesIO(data))
    img.load()
    fmt = img.format
    if img.mode in ("RGBA", "LA", "P"):
        out = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        out.paste(rgba, mask=rgba.split()[-1])
    else:
        out = img.convert("RGB")
    out.format = fmt
    return out


def to_model_input(img: Image.Image) -> Image.Image:
    """Same input normalisation as in training: every training image was a
    JPEG of quality ~96 (real photos natively, AI images after the bias fix).
    So a non-JPEG upload (PNG screenshot, raw generator output) is encoded the
    same way before the model sees it. JPEG uploads are left untouched."""
    if (getattr(img, "format", None) or "").upper() in ("JPEG", "JPG", "MPO"):
        return img
    return jpeg_compress(img, config.REAL_JPEG_QUALITY)


def pil_to_b64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def download_models(model_dir, repo_id: str) -> list:
    """Fetch *.pt checkpoints from a Hugging Face *model* repo (free hosting
    for large files) into model_dir, skipping files that are already there."""
    from huggingface_hub import hf_hub_download, list_repo_files

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    got = []
    for f in list_repo_files(repo_id):
        if f.endswith(".pt"):
            if not (model_dir / Path(f).name).exists():
                hf_hub_download(repo_id, f, local_dir=model_dir)
            got.append(f)
    return got


def _release_memory():
    """Give freed memory back to the OS (glibc keeps it otherwise), so the
    process size drops after loading/quantising a big checkpoint."""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class Predictor:
    """
    Loads trained checkpoints from model_dir (*.pt). If $MODEL_REPO is set
    and the folder is empty, they are first downloaded from that Hugging Face
    model repo.

    Models are loaded lazily, at most MAX_LOADED_MODELS (default 2) stay in
    memory, and on CPU the 1.2 GB CLIP model keeps float16 weights (~0.6 GB,
    same predictions), so the app fits on small free servers.
    """

    def __init__(self, model_dir=None, device=None, model_repo=None, max_loaded=None, calibration=None):
        self.model_dir = Path(model_dir or os.environ.get("MODEL_DIR", config.MODEL_DIR))
        self.device = torch.device(device) if device else get_device()
        repo = model_repo or os.environ.get("MODEL_REPO")
        if repo and not list(self.model_dir.glob("*.pt")):
            download_models(self.model_dir, repo)
        self.max_loaded = int(max_loaded or os.environ.get("MAX_LOADED_MODELS", 2))
        self.calibration = dict(config.CALIBRATION if calibration is None else calibration)
        self.models, self.meta = {}, {}
        for ckpt in sorted(self.model_dir.glob("*.pt")):
            try:
                info = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
            except Exception:
                info = torch.load(ckpt, map_location="cpu", weights_only=False)
            name = ckpt.stem
            self.meta[name] = {
                "arch": info["arch"],
                "img_size": info["config"].get("img_size", config.IMG_SIZE),
                "epoch": info.get("epoch"),
                "val_metrics": info.get("metrics", {}),
                # generators the model saw in training (stored by train.py; may be absent in old checkpoints)
                "train_generators": info["config"].get("trained_on") or info["config"].get("train_generators"),
                "file": str(ckpt),
            }
            del info
        names = list(self.meta)
        # prefer the CLIP model (best on unseen generators) as default
        pref = os.environ.get("DEFAULT_MODEL") or next((n for n in names if "clip" in n), None)
        self.default = pref if pref in self.meta else (names[0] if names else None)

    @property
    def available(self):
        return list(self.meta)

    def _get(self, name):
        if not self.meta:
            raise RuntimeError(f"No model checkpoints found in {self.model_dir}. "
                               "Copy a trained best.pt there (e.g. models/resnet50.pt).")
        name = name or self.default
        if name not in self.meta:
            raise KeyError(f"Unknown model '{name}'. Available: {self.available}")
        if name not in self.models:
            while len(self.models) >= self.max_loaded:  # free memory first
                self.models.pop(next(iter(self.models)))
                _release_memory()
            self.models[name], _ = load_checkpoint(self.meta[name]["file"], self.device,
                                                   half_storage=self._half(self.meta[name]["file"]))
            _release_memory()
        return name, self.models[name], self.meta[name]

    def _half(self, path) -> bool:
        """MODEL_HALF=auto (default) | on | off. auto: big models (> 300 MB,
        i.e. CLIP ViT-L) keep their weights in float16 on CPU and compute in
        float32 (see src/lowmem.py): ~0.6 GB instead of 1.2 GB, predictions
        unchanged. Keeps the app inside free-hosting memory limits."""
        mode = os.environ.get("MODEL_HALF", "auto").lower()
        if mode in ("on", "1", "true"):
            return True
        return mode == "auto" and self.device.type == "cpu" and Path(path).stat().st_size > 300e6

    @torch.no_grad()
    def prob_ai(self, img: Image.Image, model_name=None) -> float:
        _, model, meta = self._get(model_name)
        tf = build_eval_transform(meta["img_size"], model.norm_mean, model.norm_std)
        x = tf(to_model_input(img)).unsqueeze(0).to(self.device)
        p = float(torch.softmax(model(x).float(), 1)[0, 1])
        name = model_name or self.default
        if name in self.calibration:
            a, b = self.calibration[name]
            p = min(max(p, 1e-6), 1 - 1e-6)
            p = 1.0 / (1.0 + math.exp(-(a * math.log(p / (1 - p)) + b)))
        return p

    def predict(self, data_or_img, model_name=None, explain=False, provenance=True) -> dict:
        """Full prediction for one image (bytes or PIL)."""
        raw = data_or_img if isinstance(data_or_img, (bytes, bytearray)) else None
        img = load_image(raw) if raw is not None else data_or_img
        name, model, meta = self._get(model_name)
        t = time.perf_counter()
        p = self.prob_ai(img, name)
        ms = (time.perf_counter() - t) * 1000
        out = {
            "model": name,
            "arch": meta["arch"],
            "label": verdict_from_prob(p),
            "prob_ai": round(p, 4),
            "prob_real": round(1 - p, 4),
            "confidence": round(max(p, 1 - p), 4),
            "inference_ms": round(ms, 1),
            "image_size": list(img.size),
            "input_format": getattr(img, "format", None),
        }
        if provenance and raw is not None:
            from .provenance import provenance_check
            out["provenance"] = provenance_check(bytes(raw))
        if explain:
            from .gradcam import explain as gradcam
            cam_name, cam_model, cam_meta = name, model, meta
            if cam_model is not None:
                overlay, _ = gradcam(cam_model, to_model_input(img), cam_meta["img_size"])
                out["heatmap_png_base64"] = pil_to_b64(overlay)
                out["heatmap_model"] = cam_name
        return out

    def heatmap(self, img: Image.Image, model_name=None):
        """Grad-CAM heat map (224x224, values 0-1) and the RGB crop the model
        saw (float 0-1), for apps that want to blend them themselves."""
        from .gradcam import explain as gradcam
        from .transforms import denormalize

        name, model, meta = self._get(model_name)
        x = to_model_input(img)
        _, heat = gradcam(model, x, meta["img_size"])
        tf = build_eval_transform(meta["img_size"], model.norm_mean, model.norm_std)
        return heat, denormalize(tf(x), model.norm_mean, model.norm_std)

    def compare(self, data_or_img) -> list:
        """Same image through every loaded model."""
        img = load_image(data_or_img) if isinstance(data_or_img, (bytes, bytearray)) else data_or_img
        rows = []
        for n in self.available:
            p = self.prob_ai(img, n)
            rows.append({"model": n, "arch": self.meta[n]["arch"], "prob_ai": round(p, 4),
                         "label": verdict_from_prob(p)})
        return rows

    def robustness(self, img: Image.Image, kind: str, levels, model_name=None) -> list:
        """How the AI-probability changes when this image is degraded."""
        return [{"kind": kind, "level": lv, "prob_ai": round(self.prob_ai(perturb(img, kind, lv), model_name), 4)}
                for lv in levels]
