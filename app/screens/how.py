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
        ("file", "Normalise the file", "Non-JPEG uploads are re-saved as JPEG at quality 96, the treatment every "
                                       "training image had, so the file format can't give the answer away."),
        ("scan", "Resize and crop", "The short side is resized to 256 pixels and the centre 224 × 224 crop is "
                                    "kept, the same preprocessing used for evaluation."),
        ("cpu", "Encode and classify", "A frozen CLIP ViT-L/14 encoder turns the crop into 768 features; a "
                                       "linear head trained on our data turns them into a score."),
        ("gauge", "Calibrate and explain", "The score is calibrated into a probability, Grad-CAM traces the regions "
                                           "behind it, and the file's metadata is checked."),
    ], cols=4, numbered=True), unsafe_allow_html=True)

    st.markdown(ui.section_html("The model", "Why a frozen CLIP encoder",
                                "Detectors trained end to end on one generator learn that generator's quirks and "
                                "fail on others. A large pretrained encoder that is not fine-tuned keeps general "
                                "image features, so the small head on top transfers better (Ojha et al., CVPR "
                                "2023)."), unsafe_allow_html=True)
    a, b = st.columns(2, gap="large")
    with a, st.container(key="card_arch"):
        st.markdown(ui.facts_html({
            "Backbone": "CLIP ViT-L/14 (OpenAI weights), frozen",
            "Head": "Linear layer on the 768-dim image embedding",
            "Input": "224 × 224 RGB, CLIP mean/std normalisation",
            "Output": "Softmax over Real / AI-generated",
            "Calibration": "Platt scaling (a = 3.713, b = 0.379)",
            "Training generators": "Stable Diffusion 1.5, BigGAN, ADM",
            "Explanations": "Grad-CAM on the last transformer block",
        }), unsafe_allow_html=True)
    with b, st.container(key="card_data"):
        st.markdown(f"""<h3 style="font-size:var(--t-h4);margin:0 0 8px">The data</h3>
<p class="muted sm">{R['dataset']['name']}: {R['dataset']['total']:,} images, {R['dataset']['real']:,} real
ImageNet photos and {R['dataset']['per_generator']:,} from each of seven generators. The full GenImage
benchmark has {R['dataset']['full_genimage_images']:,} images (about 500 GB); the official subset keeps the
same generators at a size that trains on a free GPU.</p>
<h3 style="font-size:var(--t-h4);margin:20px 0 8px">A shortcut we removed</h3>
<p class="muted sm">Every real photo in GenImage is a {R['bias']['real_format']}; every AI image is a
{R['bias']['ai_format']}. A classifier that sees only the file type and size, never a pixel, scores
{R['bias']['metadata_only_before']:.0%} balanced accuracy. We re-save AI images as JPEG at the same quality and
resize both classes identically; after that the shortcut scores {R['bias']['metadata_only_after']:.0%}, chance
level.</p>""", unsafe_allow_html=True)

    st.markdown(ui.section_html("Reading a result", "What the numbers mean"), unsafe_allow_html=True)
    st.markdown(ui.tiles_html([
        ("check", "Below 35%: likely real", "No strong generator traces. Still a likelihood: new generators and "
                                            "heavy editing can slip past."),
        ("alert", "35 to 65%: uncertain", "The evidence points both ways, so the app does not force a verdict. "
                                          "Check the image's source."),
        ("spark", "Above 65%: likely AI", "The pixel statistics match generator output. Look at the Grad-CAM "
                                          "view to see where."),
    ], cols=3), unsafe_allow_html=True)

    st.markdown(ui.section_html("Evaluation", "Seen versus unseen generators",
                                "Most detectors score above 90% on the generator they were trained on and fall "
                                "towards chance on the others. Training the CLIP head on three different "
                                "generators is what made it generalise."), unsafe_allow_html=True)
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
        st.markdown("**The deployed detector, generator by generator**")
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
