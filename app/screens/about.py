"""About: the project, how it was evaluated, what it is built on, limitations."""

import streamlit as st

import ui


def render():
    st.markdown(ui.head_html("About", "About the project",
                             "Real or AI? is the group project for CS455 Deep Learning at Air University, Multan: "
                             "a detector for AI-generated images that is tested the hard way, on generators it "
                             "never saw.", "help"), unsafe_allow_html=True)

    st.markdown(ui.kpis_html([("9", "detectors trained and compared"), ("7", "image generators in the benchmark"),
                              ("83.2%", "accuracy of the deployed model on unseen generators"),
                              ("0.926", "ROC-AUC on unseen generators")]), unsafe_allow_html=True)

    a, b = st.columns([7, 5], gap="large")
    with a, st.container(key="card_story"):
        st.markdown("""### What we set out to do
Image generators now produce pictures that people can't reliably tell from photographs. Most published
detectors look excellent on the generator they were trained on and fall apart on new ones. We wanted a detector
that is honest about that problem: trained on a few generators, judged on others.

### What we did
- Trained nine detectors, from a small CNN to ResNet-50, EfficientNet, ViT, Swin and a frozen CLIP encoder with
  a linear head, on the Tiny-GenImage subset of the GenImage benchmark (35,000 images).
- Found and removed a shortcut in the benchmark: real photos are JPEGs and AI images PNGs, so file format alone
  separated the classes perfectly. After the fix, format carries no signal.
- Held out four generators (GLIDE, VQDM, Wukong, Midjourney) for testing only. The CLIP detector trained on
  Stable Diffusion 1.5, BigGAN and ADM generalised best and is the one deployed here.
- Calibrated its scores, added Grad-CAM explanations, a robustness stress test and a provenance check, and
  deployed it on free hosting with half-precision weight storage that leaves predictions unchanged.

### What it can't do
It does not identify which generator made an image, does not handle partly edited photos, and is weaker on the
newest photorealistic generators. A result is a model assessment, not proof.""")
    with b:
        with st.container(key="card_refs"):
            st.markdown("""### Built on
- **GenImage** benchmark, Zhu et al., NeurIPS 2023
- **UnivFD**, CLIP features for detection, Ojha et al., CVPR 2023
- **NPR**, up-sampling artefacts, Tan et al., CVPR 2024
- **Fake or JPEG?**, dataset bias, Grommelt et al., 2024
- **Grad-CAM**, Selvaraju et al., ICCV 2017""")
        with st.container(key="card_stack"):
            st.markdown("""### Technology
PyTorch, OpenCLIP, timm, pytorch-grad-cam, Streamlit, FastAPI (REST API), trained on Google Colab GPUs.
Models are hosted on the Hugging Face Hub.""")
            st.link_button("View the source on GitHub", ui.REPO_URL, icon=":material/code:", width="stretch")
