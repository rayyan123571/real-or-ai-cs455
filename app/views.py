"""The pages of the Real-or-AI web app."""

import json
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

import ui
from src import config
from src.inference import load_image, verdict_from_prob
from src.transforms import perturb


def _model() -> str:
    return st.session_state.get("model") or ui.get_predictor().default


# ================================================================== check an image
def check_page():
    st.title("Is this picture real or AI-generated?")
    st.markdown('<p class="lede">Add a picture and the detector looks for the traces image generators leave '
                'in pixels. You get a likelihood, the regions that drove it and what the file itself says '
                'about its origin.</p>', unsafe_allow_html=True)

    left, right = st.columns([5, 7], gap="large")
    with left:
        with st.container(border=True):
            up = st.file_uploader("Upload a picture", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                  help=f"Up to {ui.MAX_MB} MB. Nothing is stored after you close the page.")
            if up is not None and st.session_state.get("_last_upload") != up.file_id:
                st.session_state["_last_upload"] = up.file_id
                ui.set_image(up.getvalue(), up.name, "upload")
            with st.form("url", border=False, clear_on_submit=False):
                url = st.text_input("Or paste a link to an image", placeholder="https://...")
                if st.form_submit_button("Check this link") and url:
                    try:
                        ui.set_image(ui.fetch_url(url), url.rsplit("/", 1)[-1][:60] or "linked image", "link")
                    except Exception as e:
                        st.error(f"Couldn't load that link: {e}. Check that it points straight to an image file.")

            img = ui.current_image()
            if img:
                pil = load_image(img["data"])
                st.image(pil, width="stretch")
                st.caption(f"{img['name']}  \n{pil.size[0]} × {pil.size[1]} px, {pil.format or 'image'}, "
                           f"{len(img['data']) / 1024:.0f} KB")

    with right:
        img = ui.current_image()
        if not img:
            st.markdown('<div class="empty"><b>No picture yet.</b><br>Upload one, paste a link, or pick one of '
                        'the examples below. A check takes about two seconds; the very first one after the '
                        'app wakes up takes a little longer while the model loads.</div>',
                        unsafe_allow_html=True)
        else:
            model = _model()
            with st.spinner("Looking for generator fingerprints"):
                res = ui.analyse(img["hash"], img["data"], model)
            ui.remember(res, img)
            with st.container(border=True):
                st.markdown(ui.verdict_html(res["prob_ai"], res["label"]), unsafe_allow_html=True)
                st.caption(f"Checked by the {ui.model_title(model)} in {res['inference_ms'] / 1000:.1f} s.")
            _evidence(img, res, model)

    st.subheader("Try an example")
    st.caption("Pictures from the GenImage benchmark; click a name to check it. \"Unseen\" generators were never "
               "shown to the detector during training. The last Midjourney picture is one it gets wrong: no "
               "detector is perfect, and photorealistic generators are the hardest.")
    for start in range(0, len(ui.EXAMPLES), 5):  # row by row, so keyboard order follows reading order
        cols = st.columns(5)
        for col, ex in zip(cols, ui.EXAMPLES[start:start + 5]):
            with col:
                path = ui.APP_DIR / "examples" / ex["file"]
                st.image(ui.thumb(path), width="stretch")
                if st.button(ex["label"], key=f"ex_{ex['file']}", width="stretch",
                             help=f"Check this picture. Source: {ex['source']}"):
                    ui.set_image(path.read_bytes(), ex["file"], f"example: {ex['source']}")
                    st.rerun()


def _evidence(img: dict, res: dict, model: str):
    t1, t2, t3 = st.tabs(["Where the model looked", "Frequency fingerprint", "File and provenance"])
    with t1:
        with st.spinner("Tracing which regions drove the score"):
            h, rgb = ui.heat(img["hash"], img["data"], model)
        strength = st.slider("Highlight strength", 0.0, 1.0, 0.75, 0.05)
        a, b = st.columns(2)
        a.image(ui.blend_heat(rgb, h, 0.0), caption="What the model saw (centre crop)", width="stretch")
        b.image(ui.blend_heat(rgb, h, strength), caption="Grad-CAM: stronger colour = pushed the score "
                                                         "towards AI-generated", width="stretch")
    with t2:
        pil = load_image(img["data"])
        a, b = st.columns([1, 1])
        a.image(ui.spectrum(pil), caption="Fourier spectrum of the centre crop", width="stretch")
        b.markdown("This view shows how much fine, repeating detail the picture has at every scale. "
                   "Generators build images by repeatedly upscaling, which can leave a regular grid of "
                   "bright dots or lines here. Camera photos usually show a smooth star-like shape that "
                   "fades towards the edges.\n\nIt is supporting evidence for a human to look at; the "
                   "verdict above comes from the trained model.")
    with t3:
        prov = res.get("provenance", {})
        pil = load_image(img["data"])
        rows = {
            "File type": pil.format or "unknown",
            "Size": f"{pil.size[0]} × {pil.size[1]} px",
            "File size": f"{len(img['data']) / 1024:.0f} KB",
            "Content Credentials (C2PA)": prov.get("c2pa", {}).get("detail", "not checked"),
            "Generator hints in metadata": prov.get("metadata", {}).get("detail", "not checked"),
            "What the file says": prov.get("verdict", "not checked"),
        }
        st.markdown('<dl class="facts">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows.items())
                    + "</dl>", unsafe_allow_html=True)
        st.caption("Screenshots, re-saving and social media strip this information, so its absence proves "
                   "nothing. Non-JPEG files are converted to JPEG (quality 96) before the model sees them, "
                   "exactly as in training.")
    report = {"file": img["name"], "source": img["source"], "verdict": res["label"],
              "ai_probability": res["prob_ai"], "model": model,
              "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "image_size": res["image_size"], "provenance": res.get("provenance")}
    st.download_button("Download this result (JSON)", json.dumps(report, indent=2),
                       file_name=f"real-or-ai_{img['hash']}.json", mime="application/json")


# ================================================================== stress test
def stress_page():
    st.title("Stress test")
    st.markdown('<p class="lede">Real pictures get compressed, shrunk and blurred on their way around the '
                'internet. Degrade the current picture and see whether the verdict holds.</p>',
                unsafe_allow_html=True)
    img = ui.current_image()
    if not img:
        st.markdown('<div class="empty"><b>Check a picture first.</b><br>Open <i>Check an image</i>, add a '
                    'picture, then come back here.</div>', unsafe_allow_html=True)
        return
    model = _model()
    pil = load_image(img["data"])
    kinds = {"jpeg": "JPEG compression", "downscale": "Shrinking", "blur": "Blur", "noise": "Sensor noise"}
    kind = st.segmented_control("Damage to apply", list(kinds), format_func=kinds.get, default="jpeg")
    kind = kind or "jpeg"
    if kind == "jpeg":
        level = st.slider("JPEG quality (lower = more compression)", 10, 100, 50)
    elif kind == "downscale":
        level = st.slider("Keep this share of the width and height", 0.1, 1.0, 0.5, 0.05)
    elif kind == "blur":
        level = st.slider("Blur radius (pixels)", 0.0, 5.0, 2.0, 0.5)
    else:
        level = st.slider("Noise strength", 0.0, 0.2, 0.05, 0.01)

    with st.spinner("Re-checking the damaged copy"):
        p0 = ui.prob(pil, model)
        deg = perturb(pil, kind, level)
        p1 = ui.prob(deg, model)
    a, b, c = st.columns([1, 1, 1.3], gap="medium")
    with a.container(border=True):
        st.image(pil, width="stretch")
        st.markdown(ui.stat(ui.pct_text(p0), "Original: " + ui.VERDICT_COPY[verdict_from_prob(p0)][0].lower()),
                    unsafe_allow_html=True)
    with b.container(border=True):
        st.image(deg, width="stretch")
        st.markdown(ui.stat(ui.pct_text(p1), "Damaged copy: " + ui.VERDICT_COPY[verdict_from_prob(p1)][0].lower()),
                    unsafe_allow_html=True)
    with c:
        shift = (p1 - p0) * 100
        if abs(shift) < 5:
            st.markdown(f"**The verdict holds.** The AI probability moved by {abs(shift):.0f} points.")
        else:
            st.markdown(f"**The damage moved the score by {abs(shift):.0f} points** "
                        f"({'towards AI-generated' if shift > 0 else 'towards real'}).")
        st.caption("The chart below repeats the check at every damage level. Shaded bands show where the "
                   "verdict reads real, unsure or AI-generated.")

    with st.spinner("Sweeping all damage levels"):
        levels = config.ROBUSTNESS_LEVELS[kind]
        df = pd.DataFrame({"level": levels, "AI probability": [ui.prob(perturb(pil, kind, l), model) for l in levels]})
        ui._trim()
    st.altair_chart(_curve(df, kinds[kind], reverse=kind == "jpeg"), use_container_width=True)


def _curve(df, xtitle, reverse=False):
    band = pd.DataFrame({"y0": [0, .35, .65], "y1": [.35, .65, 1], "c": [ui.REAL, ui.UNSURE, ui.AI]})
    bands = alt.Chart(band).mark_rect(opacity=.08).encode(
        y=alt.Y("y0:Q", title="AI probability"), y2="y1:Q", color=alt.Color("c:N", scale=None))
    x = alt.X("level:Q", title=xtitle, scale=alt.Scale(reverse=reverse))
    line = alt.Chart(df).mark_line(point=True, color=ui.INK, strokeWidth=2).encode(
        x=x, y=alt.Y("AI probability:Q", title="AI probability", scale=alt.Scale(domain=[0, 1]),
                     axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("level:Q"), alt.Tooltip("AI probability:Q", format=".0%")])
    return (bands + line).properties(height=280)


# ================================================================== compare models
def compare_page():
    st.title("Compare the detectors")
    st.markdown('<p class="lede">Run the current picture through both trained detectors. They were trained on '
                'different generators, so disagreement is informative.</p>', unsafe_allow_html=True)
    img = ui.current_image()
    if not img:
        st.markdown('<div class="empty"><b>Check a picture first.</b><br>Open <i>Check an image</i> and add one.'
                    '</div>', unsafe_allow_html=True)
        return
    pred = ui.get_predictor()
    left, right = st.columns([4, 8], gap="large")
    left.image(load_image(img["data"]), width="stretch")
    verdicts = []
    with right:
        cols = st.columns(len(pred.available))
        for col, name in zip(cols, pred.available):
            with col, st.container(border=True):
                with st.spinner("Running"):
                    r = ui.analyse(img["hash"], img["data"], name)
                verdicts.append(r["label"])
                title, note = ui.MODEL_NOTES.get(name, (name, ""))
                st.markdown(f"**{title}**")
                st.markdown(ui.verdict_html(r["prob_ai"], r["label"], with_note=False), unsafe_allow_html=True)
                st.caption(note)
        if len(set(verdicts)) == 1:
            st.success(f"Both detectors agree: {ui.VERDICT_COPY[verdicts[0]][0].lower()}.")
        else:
            st.warning("The detectors disagree. Trust the CLIP detector more for pictures from unfamiliar "
                       "generators; the EfficientNet one mainly knows Stable Diffusion 1.5.")


# ================================================================== batch
def batch_page():
    st.title("Check many pictures")
    st.markdown('<p class="lede">Upload up to 30 pictures at once and download the results as a spreadsheet.'
                '</p>', unsafe_allow_html=True)
    files = st.file_uploader("Pictures", type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True)
    if not files:
        st.markdown('<div class="empty"><b>No pictures yet.</b><br>Select several files at once in the upload '
                    'dialog.</div>', unsafe_allow_html=True)
        return
    model = _model()
    files = files[:30]
    rows, bar = [], st.progress(0.0, text="Checking")
    for i, f in enumerate(files):
        data = f.getvalue()
        try:
            r = ui.analyse(ui.digest(data), data, model)
            rows.append({"File": f.name, "Verdict": r["label"], "AI probability": r["prob_ai"],
                         "What the file says": r["provenance"]["verdict"]})
        except Exception as e:
            rows.append({"File": f.name, "Verdict": "Error", "AI probability": None, "What the file says": str(e)})
        bar.progress((i + 1) / len(files), text=f"Checked {i + 1} of {len(files)}")
    bar.empty()
    df = pd.DataFrame(rows)
    c = st.columns(3)
    for col, lab in zip(c, ["AI-generated", "Uncertain", "Real"]):
        col.markdown(ui.stat(str((df.Verdict == lab).sum()), {"AI-generated": "likely AI-generated",
                                                               "Uncertain": "unsure", "Real": "likely real"}[lab]),
                     unsafe_allow_html=True)
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"AI probability": st.column_config.ProgressColumn(format="percent", min_value=0,
                                                                                  max_value=1)})
    st.download_button("Download results (CSV)", df.to_csv(index=False), "real_or_ai_results.csv", "text/csv")


# ================================================================== research results
def research_page():
    R = ui.RESULTS
    st.title("What we found")
    st.markdown('<p class="lede">Results of the CS455 project: nine detectors trained on GenImage and tested '
                'on generators they had never seen.</p>', unsafe_allow_html=True)

    c = st.columns(4)
    c[0].markdown(ui.stat(f"{R['dataset']['total']:,}", "images used"), unsafe_allow_html=True)
    c[1].markdown(ui.stat("7", "image generators"), unsafe_allow_html=True)
    c[2].markdown(ui.stat("9", "detectors trained"), unsafe_allow_html=True)
    c[3].markdown(ui.stat("83%", "of AI images caught from unseen generators (best model)"), unsafe_allow_html=True)

    st.subheader("A shortcut hidden in the benchmark")
    st.markdown(f"Every real photo in GenImage is a {R['bias']['real_format']}; every AI image is a "
                f"{R['bias']['ai_format']}. A classifier that sees **only the file type and size, never a single "
                f"pixel**, separates the two classes perfectly ({R['bias']['metadata_only_before']:.0%} balanced "
                f"accuracy). A detector trained on this data can learn \"JPEG means real\" instead of anything "
                f"about AI images. We re-save AI images as JPEG at the same quality and resize both classes "
                f"identically; after that the shortcut is gone ({R['bias']['metadata_only_after']:.0%}, "
                f"chance level).")

    st.subheader("Seen versus unseen generators")
    st.markdown("Most detectors score above 90% on the generator they were trained on and fall to chance on the "
                "others. Training a CLIP-based detector on three different generators is what made it generalise.")
    m = pd.DataFrame(R["models"])
    long = m.melt(id_vars="run", value_vars=["seen", "unseen"], var_name="Test set", value_name="Accuracy")
    long["Test set"] = long["Test set"].map({"seen": "Generator seen in training", "unseen": "Unseen generators"})
    order = list(m.sort_values("unseen").run)
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("run:N", sort=order, title=None, axis=alt.Axis(labelLimit=320, labelFontSize=12),
                scale=alt.Scale(paddingInner=0.35)),
        yOffset="Test set:N",
        color=alt.Color("Test set:N", scale=alt.Scale(range=[ui.MUTED, ui.ACCENT]),
                        legend=alt.Legend(orient="top", title=None, labelLimit=300)),
        tooltip=["run", "Test set", alt.Tooltip("Accuracy:Q", format=".1%")])
    chance = alt.Chart(pd.DataFrame({"x": [.5]})).mark_rule(strokeDash=[4, 4], color=ui.MUTED).encode(x="x:Q")
    st.altair_chart((bars + chance).properties(height=430), use_container_width=True)

    st.subheader("The deployed detector, generator by generator")
    g = pd.DataFrame(R["per_generator_best"])
    g["Group"] = g.seen.map({True: "Seen in training", False: "Never seen"})
    chart = alt.Chart(g).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("detected:Q", title="AI images detected", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("generator:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=12),
                scale=alt.Scale(paddingInner=0.3)),
        color=alt.Color("Group:N", scale=alt.Scale(domain=["Seen in training", "Never seen"],
                                                   range=[ui.MUTED, ui.AI]),
                        legend=alt.Legend(orient="top", title=None, labelLimit=300)),
        tooltip=["generator", "Group", alt.Tooltip("detected:Q", format=".1%"), alt.Tooltip("auc:Q", format=".3f")])
    st.altair_chart(chart.properties(height=300), use_container_width=True)
    st.caption(f"Real photos correctly recognised: {R['real_photos_correct']:.1%}. Midjourney, the most "
               f"photorealistic generator in the set, is still the hardest.")

    st.subheader("How damage affects the detector")
    names = {"jpeg": "JPEG quality", "downscale": "Size kept", "blur": "Blur radius", "noise": "Noise"}
    cols = st.columns(4)
    for col, (k, pts) in zip(cols, R["robustness"].items()):
        df = pd.DataFrame(pts, columns=["level", "Accuracy"])
        ch = alt.Chart(df).mark_line(point=True, color=ui.ACCENT).encode(
            x=alt.X("level:Q", title=names[k], scale=alt.Scale(reverse=k == "jpeg")),
            y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[.4, 1]), axis=alt.Axis(format="%")),
            tooltip=["level", alt.Tooltip("Accuracy:Q", format=".1%")]).properties(height=190)
        col.altair_chart(ch, use_container_width=True)
    st.caption("Moderate JPEG compression costs a few points; strong blur or shrinking to a quarter of the size "
               "pushes the detector towards guessing. These are the limits to keep in mind.")


# ================================================================== how it works
def about_page():
    st.title("How it works")
    st.markdown('<p class="lede">A deep-learning detector for AI-generated images, built for the CS455 Deep '
                'Learning course at Air University, Multan.</p>', unsafe_allow_html=True)
    a, b = st.columns([7, 5], gap="large")
    with a:
        st.subheader("What happens to your picture")
        st.markdown("""<ol class="steps">
<li><b>Normalise.</b> Non-JPEG files are saved as JPEG at quality 96, the same treatment every training image
had, so the file format can't give the answer away.</li>
<li><b>Crop.</b> The picture is resized so its short side is 256 pixels and the centre 224 × 224 is kept.</li>
<li><b>Detect.</b> A frozen CLIP ViT-L/14 image encoder turns the crop into 768 numbers that describe it; a
linear layer trained on our data turns those into the AI probability.</li>
<li><b>Explain.</b> Grad-CAM traces which regions pushed the score up; the Fourier spectrum and the file's
metadata are shown alongside as extra evidence.</li>
</ol>""", unsafe_allow_html=True)
        st.subheader("Limits")
        st.markdown("- Pictures from generators released after the training data (2025-26 models) are caught "
                    "less often.\n- Heavy blur, shrinking or repeated compression push the score towards the "
                    "middle.\n- Partly edited photos (one object inpainted) are out of scope.\n- The score is a "
                    "likelihood. Use it together with the source of the picture, never as proof on its own.")
    with b:
        with st.container(border=True):
            st.markdown("**Built on**")
            st.markdown("- GenImage benchmark, Zhu et al., NeurIPS 2023\n- UnivFD (CLIP features), Ojha et al., "
                        "CVPR 2023\n- NPR up-sampling artefacts, Tan et al., CVPR 2024\n- *Fake or JPEG?* dataset "
                        "bias study, Grommelt et al., 2024\n- Grad-CAM, Selvaraju et al., ICCV 2017")
            st.markdown("**Code**: [github.com/rayyan123571/real-or-ai-cs455]"
                        "(https://github.com/rayyan123571/real-or-ai-cs455)")
            st.markdown("**API**: the same detector is available as a REST service (FastAPI); see the README.")
