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

st.set_page_config(page_title="Real or AI? | AI image detector", page_icon=":material/center_focus_strong:",
                   layout="wide", initial_sidebar_state="collapsed")

import ui  # noqa: E402
from screens import about, detect, home, how  # noqa: E402

ui.apply_style()

PAGES = {
    "home": st.Page(home.render, title="Home", icon=":material/home:", default=True),
    "detect": st.Page(detect.render, title="AI Detection", icon=":material/center_focus_strong:", url_path="detect"),
    "how": st.Page(how.render, title="How It Works", icon=":material/account_tree:", url_path="how-it-works"),
    "about": st.Page(about.render, title="About", icon=":material/info:", url_path="about"),
}
st.session_state["_pages"] = PAGES
nav = st.navigation(list(PAGES.values()), position="hidden")

# ---------------------------------------------------------------- navbar
with st.container(key="navbar"):
    c_brand, c_links, c_cta, c_menu = st.columns([3, 6, 2.2, 1.2], vertical_alignment="center")
    c_brand.markdown(f'<div class="brand"><div class="mark">{ui.icon("scan", 20)}</div>'
                     '<div><b>Real or AI?</b><span>AI image detector</span></div></div>', unsafe_allow_html=True)
    with c_links, st.container(horizontal=True, key="nav_links", gap="small", horizontal_alignment="center"):
        for p in PAGES.values():
            st.page_link(p, label=p.title)
    with c_cta, st.container(key="nav_cta"):
        if st.button("Analyze an image", type="primary", key="nav_analyze", icon=":material/arrow_forward:",
                     icon_position="right", width="stretch"):
            st.switch_page(PAGES["detect"])
    with c_menu, st.container(key="nav_menu"):
        with st.popover("Menu", icon=":material/menu:", width="stretch"):
            for p in PAGES.values():
                st.page_link(p, label=p.title, icon=p.icon, width="stretch")

nav.run()

# ---------------------------------------------------------------- footer
st.markdown(f"""
<footer class="footer">
  <div><div class="brand"><div class="mark">{ui.icon("scan", 20)}</div><div><b>Real or AI?</b>
  <span>AI image detector</span></div></div>
  <p class="sm" style="margin-top:12px;max-width:44ch">A deep-learning detector for AI-generated images. CS455 Deep
  Learning project, Air University Multan.</p></div>
  <div><h4>Product</h4><ul><li><a href="/detect" target="_self">AI Detection</a></li>
  <li><a href="/how-it-works" target="_self">How It Works</a></li><li><a href="/about" target="_self">About</a></li></ul></div>
  <div><h4>Project</h4><ul><li><a href="{ui.REPO_URL}" target="_blank" rel="noopener">Source code on GitHub</a></li>
  <li><a href="https://github.com/GenImage-Dataset/GenImage" target="_blank" rel="noopener">GenImage benchmark</a></li></ul></div>
  <div class="fine">Results are model assessments, not proof. Uploaded images are processed in memory for your
  session only and are not stored. © 2026 Real or AI? project.</div>
</footer>""", unsafe_allow_html=True)
