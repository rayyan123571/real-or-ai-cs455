"""Shared look, state and small components of the Real-or-AI web app."""

import base64
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.inference import Predictor, load_image  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
EXAMPLES = json.loads((APP_DIR / "examples" / "examples.json").read_text())
RESULTS = json.loads((APP_DIR / "assets" / "results.json").read_text())

DEFAULT_MODEL_REPO = "rayyanch/real-or-ai-models"
MAX_MB = 10

INK, PAPER, PANEL, RULE, MUTED = "#18202F", "#F2F4F7", "#FFFFFF", "#D8DDE6", "#5B6578"
ACCENT, REAL, AI, UNSURE = "#2B47C9", "#1E7A5A", "#B0216E", "#A86A12"

MODEL_NOTES = {
    "clip_vitl14": ("CLIP ViT-L/14 detector",
                    "Frozen CLIP image encoder with a trained linear head. Trained on camera photos plus "
                    "Stable Diffusion 1.5, BigGAN and ADM images; caught 83% of AI images from four "
                    "generators it never saw."),
    "efficientnet_b0": ("EfficientNet-B0 detector",
                        "Small CNN fine-tuned on camera photos and Stable Diffusion 1.5 only. Very sure of "
                        "itself on that generator, weak on others. Kept for comparison."),
}

CSS = f"""
<style>
:root {{ --ink:{INK}; --paper:{PAPER}; --panel:{PANEL}; --rule:{RULE}; --muted:{MUTED};
        --accent:{ACCENT}; --real:{REAL}; --ai:{AI}; --unsure:{UNSURE}; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1180px; padding-top: 2.4rem; padding-bottom: 4rem; }}
h1 {{ font-size: 2.55rem !important; line-height: 1.05 !important; letter-spacing: -0.015em; }}
h2 {{ font-size: 1.55rem !important; letter-spacing: -0.01em; }}
h3 {{ font-size: 1.15rem !important; }}
.lede {{ color: var(--muted); font-size: 1.06rem; line-height: 1.55; max-width: 64ch; margin: -.4rem 0 1.4rem; }}
.muted {{ color: var(--muted); }}
.small {{ font-size: .86rem; }}
.num {{ font-variant-numeric: tabular-nums; }}

/* bordered containers become white evidence panels */
[data-testid="stVerticalBlockBorderWrapper"] {{ background: var(--panel); }}

/* verdict */
.verdict {{ padding: .2rem .1rem .3rem; }}
.verdict .label {{ font-family: 'IBM Plex Sans Condensed', 'IBM Plex Sans', sans-serif; font-weight: 700;
                   font-size: 2.1rem; line-height: 1.05; margin: 0; }}
.verdict .figure {{ display: flex; align-items: baseline; gap: .55rem; margin: .35rem 0 1.1rem; }}
.verdict .figure b {{ font-family: 'IBM Plex Sans Condensed', 'IBM Plex Sans', sans-serif; font-size: 3.4rem;
                      line-height: 1; font-weight: 700; font-variant-numeric: tabular-nums; }}
.verdict .figure span {{ color: var(--muted); }}
.verdict p.note {{ margin: 1rem 0 0; line-height: 1.55; max-width: 60ch; }}
.v-ai .label, .v-ai .figure b {{ color: var(--ai); }}
.v-real .label, .v-real .figure b {{ color: var(--real); }}
.v-unsure .label, .v-unsure .figure b {{ color: var(--unsure); }}

/* the evidence meter: camera photo <-> AI-generated */
.meter {{ position: relative; height: 14px; border-radius: 7px; overflow: visible;
          background: linear-gradient(90deg, color-mix(in srgb, var(--real) 32%, white) 0 35%,
                                             color-mix(in srgb, var(--unsure) 22%, white) 35% 65%,
                                             color-mix(in srgb, var(--ai) 32%, white) 65% 100%); }}
.meter .needle {{ position: absolute; top: -7px; width: 4px; height: 28px; margin-left: -2px; border-radius: 2px;
                  background: var(--ink); box-shadow: 0 0 0 3px var(--panel); }}
.meter-ends {{ display: flex; justify-content: space-between; font-size: .82rem; color: var(--muted); margin-top: .55rem; }}
.facts {{ display: grid; grid-template-columns: max-content 1fr; gap: .3rem 1.2rem; font-size: .92rem; margin: 0; }}
.facts dt {{ color: var(--muted); }}
.facts dd {{ margin: 0; font-variant-numeric: tabular-nums; }}
.dot {{ display: inline-block; width: .62rem; height: .62rem; border-radius: 50%; margin-right: .45rem; }}
.hist {{ font-size: .86rem; line-height: 1.35; margin: .15rem 0 .5rem; }}
.hist span {{ color: var(--muted); }}
.stat b {{ font-family: 'IBM Plex Sans Condensed', 'IBM Plex Sans', sans-serif; font-size: 2.2rem; display: block;
           line-height: 1.05; font-variant-numeric: tabular-nums; }}
.stat span {{ color: var(--muted); font-size: .9rem; }}
.empty {{ border: 1.5px dashed var(--rule); border-radius: 10px; padding: 2.2rem 1.6rem; color: var(--muted);
          line-height: 1.6; background: transparent; }}
.empty b {{ color: var(--ink); }}
.steps {{ counter-reset: s; list-style: none; padding: 0; margin: 0; }}
.steps li {{ counter-increment: s; position: relative; padding: 0 0 1.1rem 2.6rem; line-height: 1.55; }}
.steps li::before {{ content: counter(s); position: absolute; left: 0; top: -.1rem; width: 1.75rem; height: 1.75rem;
                     border-radius: 50%; border: 1.5px solid var(--accent); color: var(--accent);
                     display: grid; place-items: center; font-weight: 600; font-size: .9rem; }}
@media (max-width: 640px) {{ h1 {{ font-size: 2rem !important; }} .verdict .figure b {{ font-size: 2.6rem; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ model access
def _setting(key, default=None):
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


def _limit_memory_growth():
    """Free hosting has a hard memory cap. glibc gives every thread its own
    malloc arena and keeps freed memory, so a multi-user Streamlit server can
    grow far past what the models need. Cap the arenas and CPU threads."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").mallopt(-8, 2)  # M_ARENA_MAX = 2
    except Exception:
        pass
    try:
        import torch

        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    except Exception:
        pass


@st.cache_resource(show_spinner="Starting up: fetching the trained models (about a minute the first time)")
def get_predictor() -> Predictor:
    _limit_memory_growth()
    return Predictor(_setting("MODEL_DIR", str(config.MODEL_DIR)),
                     model_repo=_setting("MODEL_REPO", DEFAULT_MODEL_REPO))


def model_title(name: str) -> str:
    return MODEL_NOTES.get(name, (name, ""))[0]


@st.cache_data(max_entries=64, show_spinner=False)
def analyse(image_hash: str, data: bytes, model_name: str) -> dict:
    out = get_predictor().predict(data, model_name, explain=False, provenance=True)
    _trim()
    return out


def _trim():
    from src.inference import _release_memory
    _release_memory()


@st.cache_data(max_entries=16, show_spinner=False)
def heat(image_hash: str, data: bytes, model_name: str):
    h, rgb = get_predictor().heatmap(load_image(data), model_name)
    _trim()
    return h.astype(np.float32), rgb.astype(np.float32)


def prob(img: Image.Image, model_name: str) -> float:
    return get_predictor().prob_ai(img, model_name)


# ------------------------------------------------------------------ current image + history
def digest(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def set_image(data: bytes, name: str, source: str):
    if len(data) > MAX_MB * 1024 * 1024:
        st.error(f"That file is larger than {MAX_MB} MB. Use a smaller copy of the image.")
        return
    try:
        load_image(data)
    except Exception:
        st.error("That file isn't an image this app can read. Use a JPG, PNG, WebP or BMP file.")
        return
    st.session_state["image"] = {"data": data, "name": name, "source": source, "hash": digest(data)}


def current_image():
    return st.session_state.get("image")


def remember(res: dict, img: dict):
    hist = st.session_state.setdefault("history", [])
    key = (img["hash"], res["model"])
    if hist and hist[0]["key"] == key:
        return
    hist.insert(0, {"key": key, "name": img["name"], "label": res["label"], "prob": res["prob_ai"],
                    "model": res["model"]})
    del hist[8:]


def colour(label: str) -> str:
    return {"AI-generated": AI, "Real": REAL}.get(label, UNSURE)


def fetch_url(url: str) -> bytes:
    import requests

    url = url.strip()
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("The link has to start with http:// or https://")
    r = requests.get(url, timeout=12, stream=True, headers={"User-Agent": "RealOrAI-CS455/1.0"})
    r.raise_for_status()
    data = b""
    for chunk in r.iter_content(64 * 1024):
        data += chunk
        if len(data) > MAX_MB * 1024 * 1024:
            raise ValueError(f"The image behind that link is larger than {MAX_MB} MB")
    return data


# ------------------------------------------------------------------ components
VERDICT_COPY = {
    "AI-generated": ("Likely AI-generated",
                     "The pixel patterns match images made by image generators. The highlighted regions "
                     "below carried the most weight."),
    "Real": ("Likely a real photo",
             "No strong generator fingerprints were found. Treat this as a likelihood, not proof: "
             "brand-new generators and heavy editing can slip past."),
    "Uncertain": ("Can't tell with confidence",
                  "The signals point both ways. Heavy compression, resizing and the newest generators make "
                  "this harder. Check where the image came from and the provenance details."),
}


def pct_text(p: float) -> str:
    """Percent for people: never claims 0% or 100% certainty."""
    return ">99%" if p >= 0.995 else ("<1%" if p < 0.005 else f"{round(p * 100)}%")


def verdict_html(p: float, label: str, with_note: bool = True) -> str:
    title, note = VERDICT_COPY[label]
    note = note if with_note else ""
    cls = {"AI-generated": "v-ai", "Real": "v-real"}.get(label, "v-unsure")
    pct = round(p * 100)
    shown = pct_text(p)
    return f"""
<div class="verdict {cls}">
  <p class="label">{title}</p>
  <div class="figure"><b>{shown}</b><span>chance this image was made by AI</span></div>
  <div class="meter" role="img" aria-label="AI probability {pct} percent">
    <div class="needle" style="left:{min(max(p * 100, 1), 99):.1f}%"></div>
  </div>
  <div class="meter-ends"><span>Camera photo</span><span>Unsure</span><span>AI-generated</span></div>
  {f'<p class="note">{note}</p>' if note else ''}
</div>"""


def stat(value: str, caption: str) -> str:
    return f'<div class="stat"><b>{value}</b><span>{caption}</span></div>'


def thumb(path: Path, size=220) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return ImageOps.fit(im, (size, size), Image.BICUBIC)


def blend_heat(rgb: np.ndarray, h: np.ndarray, strength: float) -> Image.Image:
    """Overlay the Grad-CAM map in the app's 'AI' colour."""
    col = np.array([0xB0, 0x21, 0x6E], dtype=np.float32) / 255.0
    a = (np.clip(h, 0, 1) ** 1.3)[..., None] * strength
    out = rgb * (1 - a) + col * a
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def spectrum(img: Image.Image, size=256) -> Image.Image:
    """Log-magnitude Fourier spectrum of the centre crop (brightness = energy)."""
    g = ImageOps.fit(img.convert("L"), (size, size), Image.BICUBIC)
    a = np.asarray(g, dtype=np.float32) / 255.0
    a = a - a.mean()
    f = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(size), np.hanning(size))))))
    lo, hi = np.percentile(f, [1, 99.7])
    f = np.clip((f - lo) / (hi - lo + 1e-9), 0, 1)
    ink = np.array([0x18, 0x20, 0x2F], np.float32) / 255
    light = np.array([0xE8, 0xEC, 0xFF], np.float32) / 255
    rgb = ink + (light - ink) * f[..., None]
    return Image.fromarray((rgb * 255).astype(np.uint8))


def image_b64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()
