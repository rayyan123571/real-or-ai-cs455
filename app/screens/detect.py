"""AI Detection: upload -> analyze -> result with evidence; batch mode."""

import json
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

import ui
from src import config
from src.inference import ImageRejected, load_image, verdict_from_prob
from src.transforms import perturb


def _model() -> str:
    pred = ui.get_predictor()
    m = st.session_state.get("model")
    return m if m in pred.available else pred.default


def render():
    st.markdown(ui.head_html("AI Detection", "Analyze an image",
                             "Upload a photo or paste a link. The detector estimates how likely it is to be "
                             "AI-generated and shows the evidence behind the result.", "scan"),
                unsafe_allow_html=True)
    mode = st.segmented_control("Mode", ["Single image", "Batch"], default="Single image", key="mode",
                                label_visibility="collapsed") or "Single image"
    if mode == "Batch":
        _batch()
    else:
        _single()


# ================================================================== single image
def _single():
    pred = ui.get_predictor()
    left, right = st.columns([5, 7], gap="large")
    img = ui.current_image()
    with left, st.container(key="card_upload"):
        if not img or st.session_state.get("replacing"):
            up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                  key=f"up_{st.session_state.get('uploader_n', 0)}",
                                  help=f"JPG, PNG, WebP or BMP, up to {ui.MAX_MB} MB. Drag a file here or browse.")
            if up is not None and st.session_state.get("_last_upload") != up.file_id:
                st.session_state["_last_upload"] = up.file_id
                if ui.set_image(up.getvalue(), up.name, "upload"):
                    st.session_state["replacing"] = False
                    st.rerun()
            with st.expander("Use an image link instead"):
                with st.form("url", border=False):
                    url = st.text_input("Image link", placeholder="https://example.com/photo.jpg")
                    if st.form_submit_button("Load image from link", icon=":material/link:") and url:
                        try:
                            data = ui.fetch_url(url)
                            if ui.set_image(data, url.rsplit("/", 1)[-1][:60] or "linked image", "link"):
                                st.session_state["replacing"] = False
                                st.rerun()
                        except ImageRejected as e:
                            st.session_state["upload_error"] = str(e)
                        except Exception as e:
                            st.session_state["upload_error"] = (f"Couldn't download that link ({type(e).__name__}). "
                                                                "Check that it opens in your browser.")
            if st.session_state.get("upload_error"):
                st.error(st.session_state["upload_error"], icon=":material/error:")
            if img and st.button("Keep the current image", key="cancel_replace", width="stretch"):
                st.session_state["replacing"] = False
                st.rerun()
        if img and not st.session_state.get("replacing"):
            st.image(load_image(img["data"]), width="stretch")
            st.markdown(f'<div class="file-meta"><span>{img["name"]}</span><span>{img["size"][0]} × {img["size"][1]} px'
                        f'</span><span>{img["format"]}</span><span>{len(img["data"]) / 1024:.0f} KB</span></div>',
                        unsafe_allow_html=True)
            names = ui.ordered_models(pred.available)
            st.selectbox("Detector", names, index=names.index(_model()), format_func=ui.model_title, key="model",
                         help="The 2025 detector is the most accurate on today's generators. The others are kept "
                              "for comparison: Community Forensics as published, and the project's first GenImage "
                              "models.")
            if st.button("Analyze image", type="primary", icon=":material/center_focus_strong:", width="stretch",
                         key="analyze"):
                st.session_state["analysed"] = (img["hash"], _model())
            with st.container(horizontal=True, gap="small"):
                if st.button("Replace image", icon=":material/swap_horiz:", key="replace", width="stretch"):
                    st.session_state["replacing"] = True
                    st.session_state.pop("upload_error", None)
                    st.rerun()
                if st.button("Remove image", icon=":material/delete:", key="remove", width="stretch"):
                    ui.clear_image()
                    st.rerun()

    with right, st.container(key="card_result"):
        img = ui.current_image()
        res = None
        if not img:
            st.markdown(ui.empty_html("Your result appears here",
                                      "Upload an image on the left, or pick one of the sample images below, then "
                                      "press Analyze image. A check takes a few seconds; the very first one after "
                                      "the app wakes up takes longer while the model loads.", "upload"),
                        unsafe_allow_html=True)
        elif st.session_state.get("analysed") != (img["hash"], _model()):
            st.markdown(ui.empty_html("Ready to analyze",
                                      f"<b>{img['name']}</b> is loaded. Press <b>Analyze image</b> to run the "
                                      f"{ui.model_title(_model())} on it.", "scan"), unsafe_allow_html=True)
        else:
            res = _analyse(img)
    if res:
        _evidence(img, res)
    _samples()


def _analyse(img: dict) -> dict:
    model = _model()
    key = (img["hash"], model)
    done = st.session_state.setdefault("_done", set())
    ph = st.empty()
    if key not in done:  # real wait: show the scan until the model has answered
        ph.markdown(ui.scanning_html(ui.preview_b64(img["data"])), unsafe_allow_html=True)
    try:
        res = ui.analyse(img["hash"], img["data"], model)
    except Exception as e:
        ph.empty()
        st.error(f"The analysis failed ({type(e).__name__}). Try again; if it keeps failing, use another image.",
                 icon=":material/error:")
        return None
    done.add(key)
    ph.markdown(ui.result_html(res), unsafe_allow_html=True)
    ui.remember(res, img)
    report = {"file": img["name"], "verdict": res["label"], "prob_ai": res["prob_ai"], "prob_real": res["prob_real"],
              "raw_model_score_ai": res.get("prob_ai_raw"), "calibrated": res.get("calibrated"),
              "model": model, "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "image_size": res["image_size"], "input_format": res.get("input_format"),
              "provenance": res.get("provenance"),
              "note": "Model assessment, not proof of authenticity."}
    st.download_button("Download report (JSON)", json.dumps(report, indent=2), icon=":material/download:",
                       file_name=f"real-or-ai_{img['hash'][:12]}.json", mime="application/json")
    return res


def _evidence(img: dict, res: dict):
    # lazy tabs: only the open tab runs, so Grad-CAM, the stress sweep and the
    # second model are computed only when someone opens them
    tabs = st.tabs(["Analysis details", "Where the model looked", "Frequency view", "Stress test",
                    "Compare detectors"], key="evidence_tab", on_change="rerun")
    parts = [_details, _gradcam, _frequency, _stress, _compare]
    for i, (tab, fn) in enumerate(zip(tabs, parts)):
        if tab.open:
            with tab, st.container(key=f"card_tab{i}"):
                fn(img, res)


def _details(img: dict, res: dict):
    prov = res.get("provenance", {})
    rows = {
        "Predicted class": res["label"],
        "AI-generated probability": f"{res['prob_ai'] * 100:.1f}%",
        "Real photograph probability": f"{res['prob_real'] * 100:.1f}%",
        "Raw model score (before calibration)": (f"{res['prob_ai_raw'] * 100:.1f}% AI"
                                                 if res.get("prob_ai_raw") is not None else "n/a"),
        "Decision rule": "AI-generated at 65% or more, real at 35% or less, uncertain in between",
        "Image dimensions": f"{res['image_size'][0]} × {res['image_size'][1]} px",
        "File format": res.get("input_format") or "unknown",
        "File size": f"{len(img['data']) / 1024:.0f} KB",
        "Model": ui.model_title(res["model"]),
        "Analysis time": f"{res['inference_ms'] / 1000:.2f} s",
        "Content Credentials (C2PA)": prov.get("c2pa", {}).get("detail", "not checked"),
        "Generator hints in metadata": prov.get("metadata", {}).get("detail", "not checked"),
    }
    st.markdown(ui.facts_html(rows), unsafe_allow_html=True)
    meta = ui.get_predictor().meta.get(res["model"], {})
    if meta.get("jpeg_normalize", True):
        prep = ("Non-JPEG files are re-saved as JPEG (quality 96) before the model sees them, exactly as every "
                "training image was; JPEG files are used as they are.")
    else:
        prep = ("The image is used in its original format, resized and centre-cropped the same way as the "
                "model's training images.")
    st.caption(prep + " Metadata is easy to strip, so its absence proves nothing.")


def _gradcam(img: dict, res: dict):
    model = res["model"]
    key = ("heat", img["hash"], model)
    done = st.session_state.setdefault("_done", set())
    ph = st.empty()
    if key not in done:
        ph.markdown('<div style="display:flex;gap:16px"><div class="sk" style="flex:1;height:260px"></div>'
                    '<div class="sk" style="flex:1;height:260px"></div></div>', unsafe_allow_html=True)
    h, rgb = ui.heat(img["hash"], img["data"], model)
    done.add(key)
    ph.empty()
    strength = st.slider("Highlight strength", 0.0, 1.0, 0.75, 0.05)
    a, b = st.columns(2)
    a.image(ui.blend_heat(rgb, h, 0.0), caption="What the model saw (centre crop)", width="stretch")
    b.image(ui.blend_heat(rgb, h, strength), caption="Grad-CAM: stronger pink pushed the score towards "
                                                     "AI-generated", width="stretch")


def _frequency(img: dict, res: dict):
    a, b = st.columns(2, gap="large")
    a.image(ui.spectrum(load_image(img["data"])), caption="Fourier spectrum of the centre crop", width="stretch")
    b.markdown("This view shows how much fine, repeating detail the picture has at every scale. Generators "
               "build images by repeated upscaling, which can leave a regular grid of bright dots or lines "
               "here; camera photos usually show a smooth star-like shape.\n\nIt is a visual aid computed "
               "from your image, not part of the model's decision.")


def _stress(img: dict, res: dict):
    model = res["model"]
    st.markdown("Real pictures get compressed, shrunk and blurred on their way around the internet. Damage this "
                "picture and see whether the verdict holds.")
    pil = load_image(img["data"])
    kinds = {"jpeg": "JPEG compression", "downscale": "Shrinking", "blur": "Blur", "noise": "Sensor noise"}
    c1, c2 = st.columns(2, gap="large")
    kind = c1.segmented_control("Damage to apply", list(kinds), format_func=kinds.get, default="jpeg",
                                key="st_kind") or "jpeg"
    with c2:
        if kind == "jpeg":
            level = st.slider("JPEG quality (lower means more compression)", 10, 100, 50)
        elif kind == "downscale":
            level = st.slider("Share of the width and height kept", 0.1, 1.0, 0.5, 0.05)
        elif kind == "blur":
            level = st.slider("Blur radius in pixels", 0.0, 5.0, 2.0, 0.5)
        else:
            level = st.slider("Noise strength", 0.0, 0.2, 0.05, 0.01)
    p0 = ui.prob(pil, model)
    deg = perturb(pil, kind, level)
    p1 = ui.prob(deg, model)
    a, b, c = st.columns([1, 1, 1.2], gap="medium")
    a.image(pil, caption=f"Original: {ui.pct_text(p0)} AI", width="stretch")
    b.image(deg, caption=f"Damaged copy: {ui.pct_text(p1)} AI", width="stretch")
    same = verdict_from_prob(p0) == verdict_from_prob(p1)
    shift = (p1 - p0) * 100
    c.markdown(f'<p class="verdict-title {"v-real" if same else "v-unsure"}">'
               f'{"The verdict holds" if same else "The verdict changed"}</p>'
               f'<p class="muted">The AI probability moved by <b>{abs(shift):.0f} points</b>'
               f'{"" if abs(shift) < 1 else (" towards AI-generated" if shift > 0 else " towards real")}.</p>',
               unsafe_allow_html=True)
    st.markdown(f"**AI probability as {kinds[kind].lower()} gets stronger**")
    df = _sweep(img["hash"], img["data"], model, kind, tuple(config.ROBUSTNESS_LEVELS[kind]))
    band = pd.DataFrame({"y0": [0, .35, .65], "y1": [.35, .65, 1], "c": [ui.REAL, ui.UNSURE, ui.AI]})
    bands = alt.Chart(band).mark_rect(opacity=.10).encode(y=alt.Y("y0:Q", title="AI probability"), y2="y1:Q",
                                                          color=alt.Color("c:N", scale=None))
    line = alt.Chart(df).mark_line(point=True, color=ui.BLUE, strokeWidth=2).encode(
        x=alt.X("level:Q", title=kinds[kind], scale=alt.Scale(reverse=kind == "jpeg")),
        y=alt.Y("AI probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("level:Q"), alt.Tooltip("AI probability:Q", format=".0%")])
    st.altair_chart(ui.chart((bands + line).properties(height=260)), use_container_width=True)


@st.cache_data(max_entries=8, ttl=1800, show_spinner="Re-checking the picture at every damage level")
def _sweep(image_hash, data, model, kind, levels):
    pil = load_image(data)
    df = pd.DataFrame({"level": list(levels),
                       "AI probability": [ui.prob(perturb(pil, kind, lv), model) for lv in levels]})
    ui._trim()
    return df


def _compare(img: dict, res: dict):
    pred = ui.get_predictor()
    st.markdown("Every detector in the project on the same image. They were trained on different generators, so "
                "a disagreement tells you something.")
    names = ui.ordered_models(pred.available)
    big = [n for n in names if "clip" in n]  # 1.2 GB model: only on request, to keep memory low on free hosting
    if big and not st.session_state.get("cmp_big"):
        names = [n for n in names if n not in big]
    verdicts = []
    cols = [c for row in range(0, len(names), 2) for c in st.columns(2, gap="medium")]
    for col, name in zip(cols, names):
        with col, st.container(key=f"card_cmp_{name}"):
            with st.spinner(f"Running the {ui.model_title(name)}"):
                r = ui.analyse(img["hash"], img["data"], name)
            verdicts.append(r["label"])
            tag, cls, colour, title, _ = ui.VERDICT[r["label"]]
            st.markdown(f'<p class="meta">{ui.model_title(name)}</p><p class="verdict-title {cls}">{tag}</p>'
                        f'<p class="muted sm">{ui.pct_text(r["prob_ai"])} AI-generated, '
                        f'{ui.pct_text(r["prob_real"])} real</p>', unsafe_allow_html=True)
            st.caption(ui.MODEL_NOTES.get(name, ("", ""))[1])
    if big and not st.session_state.get("cmp_big"):
        if st.button("Also run the CLIP GenImage model (slower)", icon=":material/add:", key="cmp_big_btn"):
            st.session_state["cmp_big"] = True
            st.rerun()
    if len(set(verdicts)) == 1:
        st.success(f"All detectors agree: {ui.VERDICT[verdicts[0]][3].lower()}.", icon=":material/check_circle:")
    else:
        st.warning("The detectors disagree. Trust the 2025 detector most: it was tested on today's generators. "
                   "The GenImage models only know the older generators they were trained on.",
                   icon=":material/call_split:")


def _samples():
    st.markdown(ui.section_html("Samples", "Try a sample image",
                                "Test images from the GenImage benchmark. \"Never seen\" means that generator was "
                                "kept out of training of our first models. The portrait fooled our first CLIP "
                                "model; the 2025 detector catches it."),
                unsafe_allow_html=True)
    for start in range(0, len(ui.EXAMPLES), 5):  # row by row, so keyboard order follows reading order
        cols = st.columns(5)
        for col, ex in zip(cols, ui.EXAMPLES[start:start + 5]):
            with col, st.container(key=f"card_ex_{ex['file'].split('.')[0]}"):
                path = ui.APP_DIR / "examples" / ex["file"]
                st.image(ui.thumb(path), width="stretch")
                st.markdown(f'<p class="ex-name">{ex["name"]}</p><p class="ex-truth"><i style="background:'
                            f'{ui.truth_colour(ex["truth"])}"></i>{ex["origin"]}</p>', unsafe_allow_html=True)
                if st.button("Use this image", key=f"ex_{ex['file']}", width="stretch",
                             help=f"Load the {ex['name'].lower()} sample. Source: {ex['source']}"):
                    if ui.set_image(path.read_bytes(), ex["file"], f"sample: {ex['source']}"):
                        st.session_state["replacing"] = False
                        st.rerun()


# ================================================================== batch (list)
PAGE = 10
VERDICTS = {"all": "All", "AI-generated": "AI-generated", "Uncertain": "Uncertain", "Real": "Real"}


def _batch():
    model = _model()
    with st.container(key="card_batchup"):
        files = st.file_uploader("Upload up to 30 images", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                 accept_multiple_files=True, key="batch_files",
                                 help="Select several files at once. Each is checked with the CLIP detector.")
    items = [(f.name, f.getvalue()) for f in (files or [])[:30]]
    if files and len(files) > 30:
        st.warning(f"Only the first 30 of {len(files)} files are checked.", icon=":material/info:")
    if not items and st.session_state.get("_batch_samples"):
        items = [(e["file"], (ui.APP_DIR / "examples" / e["file"]).read_bytes()) for e in ui.EXAMPLES]
    df = _batch_rows(items, model) if items else pd.DataFrame(columns=["File", "Verdict", "AI probability", "Note"])
    counts = {k: (len(df) if k == "all" else int((df.Verdict == k).sum())) for k in VERDICTS}

    t1, t2, t3 = st.columns([4, 6, 2], gap="medium", vertical_alignment="bottom")
    query = t1.text_input("Search file names", placeholder="e.g. photo", icon=":material/search:", key="b_query")
    verdict = t2.segmented_control("Filter by verdict", list(VERDICTS), default="all", key="b_filter",
                                   format_func=lambda k: f"{VERDICTS[k]} ({counts[k]})") or "all"
    t3.download_button("Export CSV", df.to_csv(index=False), "real_or_ai_results.csv", "text/csv",
                       icon=":material/download:", disabled=df.empty, width="stretch")
    view = df
    if query:
        view = view[view.File.str.contains(query, case=False, regex=False)]
    if verdict != "all":
        view = view[view.Verdict == verdict]
    view = view.sort_values("AI probability", ascending=False, na_position="last")

    with st.container(key="card_table"):
        if df.empty:
            st.markdown(ui.empty_html("No images checked yet",
                                      "Upload images above and each one gets a verdict here. To see how the list "
                                      "works first, run the ten sample images.", "layers"), unsafe_allow_html=True)
            if st.button("Check the sample images", type="primary", key="batch_samples"):
                st.session_state["_batch_samples"] = True
                st.rerun()
        elif view.empty:
            st.markdown(ui.empty_html("No images match", "Nothing fits this search and filter. Clear them to see "
                                                          "every image again.", "help"), unsafe_allow_html=True)
            if st.button("Clear all filters", type="primary", key="b_clear"):
                st.session_state["b_query"] = ""
                st.session_state["b_filter"] = "all"
                st.rerun()
        else:
            pages = max(1, -(-len(view) // PAGE))
            page = min(st.session_state.get("b_page", 1), pages)
            st.dataframe(view.iloc[(page - 1) * PAGE: page * PAGE], hide_index=True, width="stretch",
                         column_config={"AI probability": st.column_config.ProgressColumn(
                             format="percent", min_value=0, max_value=1, width="medium"),
                             "Note": st.column_config.TextColumn(width="large")})
            p1, p2, p3 = st.columns([6, 2, 2], vertical_alignment="center")
            p1.markdown(f'<p class="sm muted">Showing {(page - 1) * PAGE + 1} to {min(page * PAGE, len(view))} of '
                        f'{len(view)} images, page {page} of {pages}</p>', unsafe_allow_html=True)
            if p2.button("Previous page", disabled=page <= 1, width="stretch", icon=":material/chevron_left:"):
                st.session_state["b_page"] = page - 1
                st.rerun()
            if p3.button("Next page", disabled=page >= pages, width="stretch", icon=":material/chevron_right:",
                         icon_position="right"):
                st.session_state["b_page"] = page + 1
                st.rerun()


def _batch_rows(items, model) -> pd.DataFrame:
    rows = []
    bar = st.progress(0.0, text="Checking images") if len(items) > 1 else None
    for i, (name, data) in enumerate(items):
        try:
            ui.validate(data)
            r = ui.analyse(ui.digest(data), data, model)
            rows.append({"File": name, "Verdict": r["label"], "AI probability": r["prob_ai"],
                         "Note": r["provenance"]["verdict"]})
        except ImageRejected as e:
            rows.append({"File": name, "Verdict": "Rejected", "AI probability": None, "Note": str(e)})
        except Exception as e:
            rows.append({"File": name, "Verdict": "Error", "AI probability": None,
                         "Note": f"Analysis failed ({type(e).__name__})"})
        if bar:
            bar.progress((i + 1) / len(items), text=f"Checked {i + 1} of {len(items)}")
    if bar:
        bar.empty()
    return pd.DataFrame(rows)
