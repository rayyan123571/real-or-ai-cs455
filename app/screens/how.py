"""How It Works: pipeline, model, data, how to read a result, evaluation charts."""

import altair as alt
import pandas as pd
import streamlit as st

import ui

SEEN = "#7C879E"


def render():
    R = ui.RESULTS
    st.markdown(ui.head_html("How It Works", "From pixels to a verdict",
                             "What happens to an image after you upload it, how the model was trained, and how "
                             "well it does on generators it has never seen.", "layers"), unsafe_allow_html=True)

    st.markdown(ui.tiles_html([
        ("file", "Check the file", "Only real JPG, PNG, WebP or BMP images of a sensible size get through; damaged "
                                   "files and decompression bombs are refused."),
        ("scan", "Resize and crop", "The short side is resized to 440 pixels and the centre 384 × 384 crop is kept, "
                                    "exactly as the backbone's authors evaluate it."),
        ("cpu", "Encode", "A ViT-S/16 vision transformer from Community Forensics (CVPR 2025), trained on 2.7M "
                          "images from 4,803 generators, turns the crop into 384 features."),
        ("gauge", "Classify and explain", "Our head, trained on 19 generators from 2025 and real photos, turns the "
                                          "features into a probability; Grad-CAM shows the regions behind it."),
    ], cols=4, numbered=True), unsafe_allow_html=True)

    st.markdown(ui.section_html("The model", "A strong backbone and a head trained for 2025",
                                "Our first detectors (trained on the 2023 GenImage benchmark) did well on older "
                                "generators but missed most images from 2025 generators and flagged many real "
                                "photos. Detectors generalise when they have seen many generators, so we kept the "
                                "Community Forensics backbone frozen and trained our own classifier on modern "
                                "generators."), unsafe_allow_html=True)
    MD = ui.RESULTS["modern"]
    a, b = st.columns(2, gap="large")
    with a, st.container(key="card_arch"):
        st.markdown(ui.facts_html({
            "Backbone": "ViT-S/16 at 384 px, Community Forensics (Park & Owens, CVPR 2025), frozen, MIT licence",
            "Backbone training": "2.7M images from 4,803 generators (by its authors)",
            "Our head": "Logistic regression on the 384-d embedding plus the backbone's own score",
            "Head training data": f"{MD['train_n']:,} images: AIGenImages2026 train split (19 generators of 2025), "
                                  "real photos from news sites and social media, web photos, GenImage",
            "Regularisation": "C chosen by 5-fold cross-validation on the training split only",
            "Output": "Probability of AI-generated; 35–65% reported as uncertain",
            "Explanations": "Grad-CAM on the last transformer block",
        }), unsafe_allow_html=True)
    with b, st.container(key="card_data"):
        H = MD["head"]
        st.markdown(f"""<h3 style="font-size:var(--t-h4);margin:0 0 8px">How it was tested</h3>
<p class="muted sm">The test images were never used for training: the official test split of AIGenImages2026
({H['AI 2025 test split']['n']} AI images from 19 generators released in 2025), {H['Real photos 2025']['n']} real
photos held out from the same source, {H['Real web 2010-19']['n']} everyday web images from before image
generators existed, half of our GenImage test set and screenshots. Thresholds were fixed before testing.</p>
<h3 style="font-size:var(--t-h4);margin:20px 0 8px">Generators it has never seen</h3>
<p class="muted sm">To check that the head learned what AI images have in common rather than memorising
19 generators, we retrained it 19 times, each time leaving one generator out completely, and tested on that
generator. It still caught {MD['logo_mean']:.0%} of the left-out generator's images on average.</p>""",
                    unsafe_allow_html=True)

    st.markdown(ui.section_html("Reading a result", "What the numbers mean"), unsafe_allow_html=True)
    st.markdown(ui.tiles_html([
        ("check", "Below 35%: likely real", "No strong generator traces. Still a likelihood: new generators and "
                                            "heavy editing can slip past."),
        ("alert", "35 to 65%: uncertain", "The evidence points both ways, so the app does not force a verdict. "
                                          "Check the image's source."),
        ("spark", "Above 65%: likely AI", "The pixel statistics match generator output. Look at the Grad-CAM "
                                          "view to see where."),
    ], cols=3), unsafe_allow_html=True)

    st.markdown(ui.section_html("Evaluation", "Every model on the same 2025 test images",
                                f"{MD['common_subset']['n']} held-out images (AI from 19 generators of 2025, real "
                                "photos and web images) scored by all four detectors in the project."),
                unsafe_allow_html=True)
    with st.container(key="card_modern_cmp"):
        cm = pd.DataFrame(MD["common_subset"]["models"])
        long = cm.melt(id_vars="name", value_vars=["accuracy", "ai_caught", "real_correct"], var_name="Measure",
                       value_name="Share")
        long["Measure"] = long["Measure"].map({"accuracy": "Overall accuracy", "ai_caught": "AI images caught",
                                               "real_correct": "Real images recognised"})
        st.altair_chart(ui.chart(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Share:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("name:N", title=None, sort=list(cm.name), axis=alt.Axis(labelLimit=320, labelFontSize=13)),
            yOffset=alt.YOffset("Measure:N", sort=["Overall accuracy", "AI images caught", "Real images recognised"]),
            color=alt.Color("Measure:N", sort=["Overall accuracy", "AI images caught", "Real images recognised"],
                            scale=alt.Scale(range=[ui.BLUE, ui.AI, ui.REAL]),
                            legend=alt.Legend(orient="top", title=None, labelFontSize=13)),
            tooltip=["name", "Measure", alt.Tooltip("Share:Q", format=".1%")]).properties(height=360)),
            use_container_width=True)

    a, b = st.columns([7, 5], gap="medium")
    with a, st.container(key="card_modern_gen"):
        st.markdown("**AI images caught, generator by generator (2025 test split)**")
        g = pd.DataFrame(MD["per_generator"]).melt(id_vars="generator", var_name="Model", value_name="Caught")
        order = list(pd.DataFrame(MD["per_generator"]).sort_values("Real or AI? 2025 detector").generator)
        st.altair_chart(ui.chart(alt.Chart(g).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Caught:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("generator:N", sort=order, title=None, axis=alt.Axis(labelFontSize=12)),
            yOffset="Model:N",
            color=alt.Color("Model:N", scale=alt.Scale(domain=["Real or AI? 2025 detector", "Community Forensics"],
                                                       range=[ui.BLUE, SEEN]),
                            legend=alt.Legend(orient="top", title=None, labelFontSize=13)),
            tooltip=["generator", "Model", alt.Tooltip("Caught:Q", format=".1%")]).properties(height=620)),
            use_container_width=True)
    with b, st.container(key="card_logo"):
        st.markdown("**Caught when the generator was left out of training**")
        lg = pd.DataFrame(MD["logo"])
        st.altair_chart(ui.chart(alt.Chart(lg).mark_bar(cornerRadiusEnd=3, color=ui.BLUE).encode(
            x=alt.X("recall:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("generator:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=12)),
            tooltip=["generator", alt.Tooltip("recall:Q", format=".1%")]).properties(height=520)),
            use_container_width=True)
        st.caption(f"Average {MD['logo_mean']:.1%}. Each bar is a separate model trained without that generator.")

    st.markdown(ui.section_html("Phase 1", "GenImage experiments: seen versus unseen generators",
                                "Our first study trained nine detectors on the GenImage benchmark (2023 "
                                "generators). Most score above 90% on the generator they were trained on and fall "
                                "towards chance on the others; the CLIP model trained on three generators "
                                "generalised best."), unsafe_allow_html=True)
    with st.container(key="card_seen"):
        m = pd.DataFrame(R["models"])
        long = m.melt(id_vars="run", value_vars=["seen", "unseen"], var_name="Test set", value_name="Accuracy")
        long["Test set"] = long["Test set"].map({"seen": "Generator seen in training",
                                                 "unseen": "Unseen generators"})
        order = list(m.sort_values("unseen").run)
        bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Accuracy:Q", title="Accuracy on held-out test images", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("run:N", sort=order, title=None, axis=alt.Axis(labelLimit=320, labelFontSize=13),
                    scale=alt.Scale(paddingInner=0.35)),
            yOffset="Test set:N",
            color=alt.Color("Test set:N", scale=alt.Scale(range=[SEEN, ui.BLUE]),
                            legend=alt.Legend(orient="top", title=None, labelLimit=300, labelFontSize=13)),
            tooltip=["run", "Test set", alt.Tooltip("Accuracy:Q", format=".1%")])
        chance = alt.Chart(pd.DataFrame({"x": [.5]})).mark_rule(strokeDash=[4, 4], color=ui.MUTED).encode(x="x:Q")
        st.altair_chart(ui.chart((bars + chance).properties(height=430)), use_container_width=True)
        st.caption("Dashed line: 50%, chance level. Accuracy on held-out test images; numbers from the project's "
                   "Colab evaluation runs.")

    a, b = st.columns([7, 5], gap="medium")
    with a, st.container(key="card_gen"):
        st.markdown("**CLIP GenImage model, generator by generator**")
        g = pd.DataFrame(R["per_generator_best"])
        g["Group"] = g.seen.map({True: "Seen in training", False: "Never seen"})
        st.altair_chart(ui.chart(alt.Chart(g).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("detected:Q", title="AI images detected", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%")),
            y=alt.Y("generator:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=13),
                    scale=alt.Scale(paddingInner=0.3)),
            color=alt.Color("Group:N", scale=alt.Scale(domain=["Seen in training", "Never seen"],
                                                       range=[SEEN, ui.BLUE]),
                            legend=alt.Legend(orient="top", title=None, labelFontSize=13)),
            tooltip=["generator", "Group", alt.Tooltip("detected:Q", format=".1%"),
                     alt.Tooltip("auc:Q", format=".3f")]).properties(height=280)), use_container_width=True)
        st.caption(f"Real photos correctly recognised: {R['real_photos_correct']:.1%}.")
    with b, st.container(key="card_robust"):
        st.markdown("**How damage affects accuracy**")
        names = {"jpeg": "JPEG quality", "downscale": "Size kept", "blur": "Blur radius", "noise": "Noise"}
        rows = [{"kind": names[k], "level": lv, "Accuracy": acc} for k, pts in R["robustness"].items()
                for lv, acc in pts]
        df = pd.DataFrame(rows)
        st.altair_chart(ui.chart(alt.Chart(df).mark_line(point=True, color=ui.BLUE).encode(
            x=alt.X("level:Q", title=None),
            y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[.4, 1]), axis=alt.Axis(format="%")),
            tooltip=["kind", "level", alt.Tooltip("Accuracy:Q", format=".1%")]).properties(height=110, width=150)
            .facet(facet=alt.Facet("kind:N", title=None), columns=2).resolve_scale(x="independent")),
            use_container_width=False)
        st.caption("Moderate JPEG compression costs a few points; strong blur or shrinking to a quarter of the "
                   "size pushes the detector towards guessing.")
