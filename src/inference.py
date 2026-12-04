"""
Inference wrapper shared by the FastAPI service and the Streamlit app.

    from src.inference import Predictor
    pred = Predictor("models")          # loads every *.pt in the folder
    pred.predict(open("photo.jpg", "rb").read(), explain=True)
"""

import base64
import io
import json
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
MIN_SIDE = 32             # smaller images carry too little signal to judge
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP", "BMP")  # the JPEG opener also covers MPO files from phone cameras


class ImageRejected(ValueError):
    """The upload is not an image this service accepts (message is user-facing)."""


def verdict_from_prob(p: float, low: float = 0.35, high: float = 0.65) -> str:
    if p >= high:
        return "AI-generated"
    if p <= low:
        return "Real"
    return "Uncertain"


def load_image(data: bytes) -> Image.Image:
    """Decode uploaded bytes to RGB. The original file format is kept in
    `img.format` because the model input normalisation depends on it.

    Only the formats in ALLOWED_FORMATS are decoded (Pillow would otherwise
    also open EPS, TIFF and others, some through external programs), images
    over MAX_PIXELS are refused instead of decoded, and truncated or corrupt
    files raise ImageRejected with a message that can be shown to the user."""
    import warnings

    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
            img.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageRejected(f"This image is too large to analyse safely (over {MAX_PIXELS // 1_000_000} "
                            "megapixels). Use a smaller copy.")
    except Image.UnidentifiedImageError:
        raise ImageRejected("This file isn't a supported image. Use a JPG, PNG, WebP or BMP file.")
    except (OSError, SyntaxError, ValueError) as e:
        raise ImageRejected(f"This image file is damaged or incomplete ({e}). Try exporting it again.")
    if min(img.size) < MIN_SIDE:
        raise ImageRejected(f"This image is only {img.size[0]} × {img.size[1]} pixels. Use one at least "
                            f"{MIN_SIDE} pixels on each side.")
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


def _sha256(path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_models(model_dir, repo_id: str, revision: str | None = None) -> list:
    """Fetch *.pt checkpoints from a Hugging Face *model* repo (free hosting
    for large files) into model_dir, skipping files that are already there.

    The repo commit is pinned (config.MODEL_REPO_REVISION unless overridden
    with $MODEL_REVISION) and every downloaded file is checked against
    config.MODEL_SHA256; a mismatch deletes the file and raises, so the app
    never runs a model other than the one that was evaluated."""
    from huggingface_hub import hf_hub_download, list_repo_files

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    revision = revision or os.environ.get("MODEL_REVISION") or config.MODEL_REPO_REVISION
    got = []
    for f in list_repo_files(repo_id, revision=revision):
        if not f.endswith(".pt"):
            continue
        dest = model_dir / Path(f).name
        if not dest.exists():
            hf_hub_download(repo_id, f, revision=revision, local_dir=model_dir)
            want = config.MODEL_SHA256.get(dest.name)
            if want and _sha256(dest) != want:
                dest.unlink()
                raise RuntimeError(f"{dest.name} from {repo_id}@{revision[:8]} does not match the expected "
                                   "checksum; refusing to load it.")
        got.append(f)
    for name, spec in config.EXTRA_MODELS.items():
        if not (model_dir / name).exists():
            import_published_model(model_dir / name, spec)
        got.append(name)
    return got


def build_modern_model(model_dir) -> list:
    """Combine the Community Forensics backbone (unchanged) with the project's
    trained head (config.MODERN_HEAD, a small JSON kept in the repository,
    SHA-256 checked) into one checkpoint the Predictor can load."""
    spec = config.MODERN_HEAD
    model_dir = Path(model_dir)
    base, dest, head_path = model_dir / spec["base"], model_dir / spec["file"], Path(spec["head_json"])
    if dest.exists() or not base.exists() or not head_path.exists():
        return [spec["file"]] if dest.exists() else []
    if _sha256(head_path) != spec["sha256"]:
        raise RuntimeError(f"{head_path.name} does not match the expected checksum; refusing to use it.")
    head = json.loads(head_path.read_text())
    ckpt = torch.load(base, map_location="cpu", weights_only=False)
    state = dict(ckpt["state_dict"])
    state["feat_mean"] = torch.tensor(head["mean"], dtype=torch.float32)
    state["feat_scale"] = torch.tensor(head["scale"], dtype=torch.float32)
    layers = head["layers"]
    if len(layers) == 1:
        prefixes, hidden = ["modern_head."], 0
    else:
        prefixes, hidden = ["modern_head.0.", "modern_head.2."], len(layers[0]["bias"])
    for pre, layer in zip(prefixes, layers):
        state[pre + "weight"] = torch.tensor(layer["weight"], dtype=torch.float32)
        state[pre + "bias"] = torch.tensor(layer["bias"], dtype=torch.float32)
    cfg = dict(ckpt["config"], **spec["config"], modern_hidden=hidden)
    torch.save({**ckpt, "arch": "commfor_modern", "config": cfg, "state_dict": state}, dest)
    return [spec["file"]]


def import_published_model(dest, spec: dict):
    """Download a detector published by its authors (pinned commit, SHA-256
    checked) and store it in this project's checkpoint format. Weights are
    copied unchanged; only the file format differs."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"])
    if _sha256(path) != spec["sha256"]:
        raise RuntimeError(f"{spec['repo']}@{spec['revision'][:8]} does not match the expected checksum; "
                           "refusing to use it.")
    state = load_file(path)
    torch.save({"arch": spec["arch"], "config": dict(spec["config"]), "state_dict": state,
                "norm_mean": list(config.IMAGENET_MEAN), "norm_std": list(config.IMAGENET_STD),
                "metrics": {}, "epoch": None}, dest)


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
        missing = not list(self.model_dir.glob("*.pt")) or any(
            not (self.model_dir / n).exists() for n in config.EXTRA_MODELS)
        if repo and missing:
            download_models(self.model_dir, repo)
        try:
            build_modern_model(self.model_dir)
        except Exception as e:  # keep serving the other models rather than failing to start
            print(f"[real-or-ai] modern model not available: {e}")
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
                "resize": info["config"].get("resize_size"),
                # our models were trained on JPEG-normalised images (bias fix);
                # imported models declare whether they want that step
                "jpeg_normalize": info["config"].get("input_jpeg_normalize", True),
                "source": info["config"].get("source"),
                "epoch": info.get("epoch"),
                "val_metrics": info.get("metrics", {}),
                # generators the model saw in training (stored by train.py; may be absent in old checkpoints)
                "train_generators": info["config"].get("trained_on") or info["config"].get("train_generators"),
                "file": str(ckpt),
            }
            del info
        names = list(self.meta)
        # prefer the CLIP model (best on unseen generators) as default
        pref = (os.environ.get("DEFAULT_MODEL") or getattr(config, "DEFAULT_MODEL", None)
                or next((n for n in names if "clip" in n), None))
        if pref not in self.meta:
            pref = next((n for n in names if "clip" in n), None)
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
            big = Path(self.meta[name]["file"]).stat().st_size > 300 * 2**20
            # free memory first; a big model (CLIP ViT-L) is loaded on its own,
            # because its loading peak plus other models would not fit free hosting
            while self.models and (len(self.models) >= self.max_loaded or big):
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

    @staticmethod
    def _input(img: Image.Image, meta: dict) -> Image.Image:
        return to_model_input(img) if meta.get("jpeg_normalize", True) else img

    @torch.no_grad()
    def raw_prob_ai(self, img: Image.Image, model_name=None) -> float:
        """Softmax output of the network for the AI class (no calibration)."""
        _, model, meta = self._get(model_name)
        tf = build_eval_transform(meta["img_size"], model.norm_mean, model.norm_std, meta.get("resize"))
        x = tf(self._input(img, meta)).unsqueeze(0).to(self.device)
        return float(torch.softmax(model(x).float(), 1)[0, 1])

    def calibrate(self, p: float, model_name=None) -> float:
        """Platt scaling fitted on held-out images of the training generators
        (config.CALIBRATION). Models without an entry are returned unchanged."""
        name = model_name or self.default
        if name in self.calibration:
            a, b = self.calibration[name]
            p = min(max(p, 1e-6), 1 - 1e-6)
            p = 1.0 / (1.0 + math.exp(-(a * math.log(p / (1 - p)) + b)))
        return p

    def is_calibrated(self, model_name=None) -> bool:
        return (model_name or self.default) in self.calibration

    def prob_ai(self, img: Image.Image, model_name=None) -> float:
        return self.calibrate(self.raw_prob_ai(img, model_name), model_name)

    def predict(self, data_or_img, model_name=None, explain=False, provenance=True) -> dict:
        """Full prediction for one image (bytes or PIL)."""
        raw = data_or_img if isinstance(data_or_img, (bytes, bytearray)) else None
        img = load_image(raw) if raw is not None else data_or_img
        name, model, meta = self._get(model_name)
        t = time.perf_counter()
        raw_p = self.raw_prob_ai(img, name)
        p = self.calibrate(raw_p, name)
        ms = (time.perf_counter() - t) * 1000
        out = {
            "model": name,
            "arch": meta["arch"],
            "label": verdict_from_prob(p),
            "prob_ai": round(p, 4),
            "prob_real": round(1 - p, 4),
            "confidence": round(max(p, 1 - p), 4),
            "prob_ai_raw": round(raw_p, 6),
            "calibrated": self.is_calibrated(name),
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
                overlay, _ = gradcam(cam_model, self._input(img, cam_meta), cam_meta["img_size"],
                                     resize=cam_meta.get("resize"))
                out["heatmap_png_base64"] = pil_to_b64(overlay)
                out["heatmap_model"] = cam_name
        return out

    def heatmap(self, img: Image.Image, model_name=None):
        """Grad-CAM heat map (224x224, values 0-1) and the RGB crop the model
        saw (float 0-1), for apps that want to blend them themselves."""
        from .gradcam import explain as gradcam
        from .transforms import denormalize

        name, model, meta = self._get(model_name)
        x = self._input(img, meta)
        _, heat = gradcam(model, x, meta["img_size"], resize=meta.get("resize"))
        tf = build_eval_transform(meta["img_size"], model.norm_mean, model.norm_std, meta.get("resize"))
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
