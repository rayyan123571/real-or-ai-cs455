"""
Real or AI? - web app (Streamlit).

    streamlit run app/streamlit_app.py

Trained checkpoints are read from $MODEL_DIR (default ./models); if that folder
is empty they are downloaded from the Hugging Face model repo in $MODEL_REPO
(default rayyanch/real-or-ai-models), which is how the hosted version works.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

st.set_page_config(page_title="Real or AI?", page_icon=":material/center_focus_strong:", layout="wide")

import ui  # noqa: E402
import views  # noqa: E402

ui.apply_style()

pred = ui.get_predictor()
if not pred.available:
    st.title("Real or AI?")
    st.error("No trained model was found. Put a checkpoint (*.pt) in the models folder or set MODEL_REPO to "
             "the Hugging Face repo that holds them, then reload.")
    st.stop()

with st.sidebar:
    st.markdown("### Real or AI?")
    st.caption("AI-generated image detector. CS455 Deep Learning, Air University Multan.")
    names = pred.available
    default = names.index(pred.default) if pred.default in names else 0
    st.session_state["model"] = st.selectbox("Detector", names, index=default, format_func=ui.model_title)
    st.caption(ui.MODEL_NOTES.get(st.session_state["model"], ("", ""))[1])
    st.markdown("**Verdict scale**")
    st.caption("Below 35%: likely a real photo. 35 to 65%: unsure. Above 65%: likely AI-generated.")

nav = st.navigation([
    st.Page(views.check_page, title="Check an image", icon=":material/image_search:", url_path="check", default=True),
    st.Page(views.stress_page, title="Stress test", icon=":material/tune:", url_path="stress-test"),
    st.Page(views.compare_page, title="Compare detectors", icon=":material/compare:", url_path="compare"),
    st.Page(views.batch_page, title="Batch check", icon=":material/photo_library:", url_path="batch"),
    st.Page(views.research_page, title="Results", icon=":material/insights:", url_path="results"),
    st.Page(views.about_page, title="How it works", icon=":material/info:", url_path="how-it-works"),
], position="top")
nav.run()

# drawn after the page so the check that just ran is already in the list
hist = st.session_state.get("history", [])
if hist:
    with st.sidebar:
        st.markdown("**Recent checks**")
        for h in hist:
            st.markdown(f'<div class="hist"><span class="dot" style="background:{ui.colour(h["label"])}"></span>'
                        f'{h["name"][:30]}<br><span>{ui.pct_text(h["prob"])} AI, {h["label"].lower()}</span></div>',
                        unsafe_allow_html=True)
