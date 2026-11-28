"""
Streamlit web app for the Real-or-AI detector.

    streamlit run app/streamlit_app.py

Loads every checkpoint in $MODEL_DIR (default ./models) in-process, so the
same file runs locally, in Docker and on Hugging Face Spaces.
"""

import base64
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.inference import Predictor, load_image  # noqa: E402
from src.transforms import perturb  # noqa: E402

st.set_page_config(page_title="Real or AI?", page_icon="🔍", layout="wide")

MAX_MB = 10


# Trained checkpoints are hosted for free in a Hugging Face *model* repo and
# downloaded on first start (Streamlit Community Cloud / any fresh machine).
DEFAULT_MODEL_REPO = "rayyanch/real-or-ai-models"


def _setting(key, default=None):
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


@st.cache_resource(show_spinner="First start: downloading the trained models (~1-2 min)...")
def get_predictor():
    return Predictor(_setting("MODEL_DIR", str(config.MODEL_DIR)),
                     model_repo=_setting("MODEL_REPO", DEFAULT_MODEL_REPO))


def fetch_url(url: str) -> bytes:
    import requests

    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")
    r = requests.get(url, timeout=10, stream=True, headers={"User-Agent": "RealOrAI-CS455"})
    r.raise_for_status()
    data = b""
    for chunk in r.iter_content(64 * 1024):
        data += chunk
        if len(data) > MAX_MB * 1024 * 1024:
            raise ValueError(f"Image larger than {MAX_MB} MB")
    return data


def verdict_card(res: dict):
    p = res["prob_ai"]
    label = res["label"]
    color = {"AI-generated": "#c53030", "Real": "#2f855a", "Uncertain": "#b7791f"}[label]
    st.markdown(
        f"<div style='border-left:6px solid {color};padding:0.6rem 1rem;background:rgba(0,0,0,0.03);"
        f"border-radius:4px'><div style='font-size:0.9rem;color:#666'>Verdict</div>"
        f"<div style='font-size:1.8rem;font-weight:700;color:{color}'>{label}</div>"
        f"<div style='color:#444'>AI probability <b>{p:.1%}</b> · real probability <b>{1 - p:.1%}</b>"
        f" · {res['inference_ms']:.0f} ms · model <code>{res['model']}</code></div></div>",
        unsafe_allow_html=True)
    st.progress(p, text=f"P(AI-generated) = {p:.2f}")


# ------------------------------------------------------------------ sidebar
pred = get_predictor()
st.sidebar.title("🔍 Real or AI?")
st.sidebar.caption("CS455 Deep Learning · AI-generated image detector")
if not pred.available:
    st.sidebar.error(f"No model checkpoints in `{pred.model_dir}`.")
    st.title("Real or AI?")
    st.error("No trained model found. Train one (notebooks/02) and copy its `best.pt` into the "
             "`models/` folder, or set MODEL_REPO to a Hugging Face model repo with the checkpoints.")
    st.stop()

model_name = st.sidebar.selectbox("Model", pred.available, index=pred.available.index(pred.default),
                                  format_func=lambda n: f"{n} ({pred.meta[n]['arch']})")
meta = pred.meta[model_name]
MODEL_NOTES = {  # what the shipped checkpoints are (see the project report)
    "clip_vitl14": "CLIP ViT-L/14 + linear head, trained on SD 1.5 + BigGAN + ADM "
                   "(83% accuracy on 4 generators it never saw)",
    "efficientnet_b0": "EfficientNet-B0, trained on SD 1.5 only (fast, weaker on new generators)",
}
gens = meta.get("train_generators")
info = MODEL_NOTES.get(model_name) or (f"Trained on: {', '.join(gens)}" if gens else meta["arch"])
st.sidebar.caption(info)
st.sidebar.markdown(f"**Validation AUC:** {meta['val_metrics'].get('auc', float('nan')):.3f}")
show_cam = st.sidebar.checkbox("Show Grad-CAM heatmap", value=True)
st.sidebar.markdown("---")
st.sidebar.caption("Verdict bands: P(AI) ≥ 0.65 → AI-generated, ≤ 0.35 → Real, otherwise Uncertain.")

tab_check, tab_robust, tab_compare, tab_batch, tab_about = st.tabs(
    ["Check an image", "Robustness tester", "Compare models", "Batch check", "How it works"])

# ------------------------------------------------------------------ check
with tab_check:
    st.header("Is this image real or AI-generated?")
    c1, c2 = st.columns([1, 1])
    with c1:
        up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"])
        url = st.text_input("...or paste an image URL")
    data = None
    try:
        if up is not None:
            data = up.getvalue()
        elif url:
            data = fetch_url(url)
    except Exception as e:
        st.error(f"Could not load the image: {e}")
    if data:
        if len(data) > MAX_MB * 1024 * 1024:
            st.error(f"Image larger than {MAX_MB} MB")
            st.stop()
        st.session_state["last_image"] = data
        img = load_image(data)
        with st.spinner("Analysing..."):
            res = pred.predict(data, model_name, explain=show_cam)
        with c1:
            st.image(img, caption=f"{img.size[0]}×{img.size[1]} px", width="stretch")
        with c2:
            verdict_card(res)
            if show_cam and "heatmap_png_base64" in res:
                cap = "Grad-CAM: red regions pushed the model towards 'AI-generated'"
                if res.get("heatmap_model") and res["heatmap_model"] != res["model"]:
                    cap += (f" (computed with {res['heatmap_model']}: on this free server the CLIP "
                            "model runs compressed to int8, which has no gradients)")
                st.image(base64.b64decode(res["heatmap_png_base64"]), width="stretch", caption=cap)
            prov = res.get("provenance", {})
            with st.expander(f"Provenance check: {prov.get('verdict', 'n/a')}", expanded=True):
                st.write("**C2PA content credentials:**", prov.get("c2pa", {}).get("detail", "-"))
                st.write("**File metadata:**", prov.get("metadata", {}).get("detail", "-"))
                st.caption("Metadata and watermarks are often stripped by screenshots and social media, "
                           "so a missing signal proves nothing - the verdict above comes from the pixels.")

# ------------------------------------------------------------------ robustness
with tab_robust:
    st.header("Robustness tester")
    st.write("Degrade the last checked image the way social media or screenshots do and watch "
             "how the model's answer changes.")
    data = st.session_state.get("last_image")
    if not data:
        st.info("Check an image in the first tab first.")
    else:
        img = load_image(data)
        kind = st.radio("Degradation", ["jpeg", "downscale", "blur", "noise"], horizontal=True,
                        format_func={"jpeg": "JPEG compression", "downscale": "Downscaling",
                                     "blur": "Blur", "noise": "Noise"}.get)
        if kind == "jpeg":
            level = st.slider("JPEG quality", 10, 100, 60)
        elif kind == "downscale":
            level = st.slider("Scale factor", 0.1, 1.0, 0.5)
        elif kind == "blur":
            level = st.slider("Blur sigma", 0.0, 5.0, 1.5)
        else:
            level = st.slider("Noise std", 0.0, 0.2, 0.05)
        deg = perturb(img, kind, level)
        p0, p1 = pred.prob_ai(img, model_name), pred.prob_ai(deg, model_name)
        a, b = st.columns(2)
        a.image(img, caption=f"Original: P(AI) = {p0:.2f}", width="stretch")
        b.image(deg, caption=f"Degraded: P(AI) = {p1:.2f}", width="stretch")
        curve = pd.DataFrame(pred.robustness(img, kind, config.ROBUSTNESS_LEVELS[kind], model_name))
        st.line_chart(curve, x="level", y="prob_ai")

# ------------------------------------------------------------------ compare
with tab_compare:
    st.header("Compare models")
    data = st.session_state.get("last_image")
    if not data:
        st.info("Check an image in the first tab first.")
    elif len(pred.available) < 2:
        st.info("Only one model is loaded. Put more checkpoints in models/ to compare.")
    else:
        rows = pd.DataFrame(pred.compare(data))
        st.dataframe(rows, width="stretch", hide_index=True)
        st.bar_chart(rows, x="model", y="prob_ai")

# ------------------------------------------------------------------ batch
with tab_batch:
    st.header("Batch check")
    files = st.file_uploader("Upload several images", type=["jpg", "jpeg", "png", "webp"],
                             accept_multiple_files=True, key="batch")
    if files:
        rows = []
        bar = st.progress(0.0)
        for i, f in enumerate(files[:100]):
            try:
                r = pred.predict(f.getvalue(), model_name, provenance=True)
                rows.append({"file": f.name, "verdict": r["label"], "prob_ai": r["prob_ai"],
                             "provenance": r["provenance"]["verdict"]})
            except Exception as e:
                rows.append({"file": f.name, "verdict": "error", "prob_ai": None, "provenance": str(e)})
            bar.progress((i + 1) / len(files[:100]))
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Download results (CSV)", df.to_csv(index=False), "real_or_ai_results.csv")

# ------------------------------------------------------------------ about
with tab_about:
    st.header("How it works")
    st.markdown("""
**Model.** A deep network trained on the GenImage benchmark (real ImageNet photos vs images from
8 generators: BigGAN, GLIDE, ADM, VQDM, Stable Diffusion 1.4/1.5, Wukong, Midjourney).

**Bias fix.** In GenImage, real photos are JPEGs of many sizes and AI images are PNGs of fixed
sizes, so a naive model learns "JPEG = real". We JPEG-compress AI images like the real ones and
resize both classes identically, forcing the model to learn real generation artifacts.

**Explainability.** Grad-CAM highlights the regions that drove the "AI" score.

**Provenance.** C2PA content credentials and generator metadata are checked first; they are
reliable when present but easily stripped.

**Limitations.** Accuracy drops on generators the model never saw (e.g. newest 2025–26 models),
on heavily compressed images, and on partly edited (inpainted) photos. Treat the output as a
signal, not proof.
""")
