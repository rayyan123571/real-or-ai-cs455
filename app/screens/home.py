"""Home: hero, how it works, why, results, limitations, FAQ, call to action."""

import streamlit as st

import ui

FAQ = [
    ("How accurate is it?", "ACCURACY_ANSWER"),
    ("What does the percentage mean?",
     "It is the model's estimated probability that the image is AI-generated, from a logistic-regression head, so "
     "80% should be right about 8 times in 10 on images like the test set. Scores between 35 and 65% are "
     "reported as uncertain instead of being forced into a yes or no."),
    ("Do you keep my images?",
     "No. An upload is held in memory for your browser session while you use the page and is not written to disk "
     "or shared with other visitors. Close the tab and it is gone."),
    ("Which images work best?",
     "Full-size originals in JPG, PNG or WebP, at least a few hundred pixels on each side. Screenshots, heavy "
     "compression, strong filters and tiny thumbnails remove the fine detail the detector relies on."),
    ("Can it tell which generator made an image?",
     "No. It answers one question, real photograph or AI-generated, and does not identify the generator. The "
     "file panel only reports what the file's own metadata and Content Credentials say."),
    ("Is the result proof?",
     "No. Treat it as one piece of evidence next to the image's source and context. Every detector makes "
     "mistakes, and new generators appear faster than detectors are retrained."),
]


@st.cache_data
def _hero_tiles() -> str:
    picks = [("photo_dog.jpg", "Camera photo", ui.REAL), ("glide_meerkat.png", "GLIDE", ui.AI),
             ("midjourney_sloth.png", "Midjourney", ui.AI), ("photo_car.jpg", "Camera photo", ui.REAL)]
    tiles = []
    for f, tag, c in picks:
        b64 = ui.image_b64(ui.thumb(ui.APP_DIR / "examples" / f, 360), "JPEG")
        tiles.append(f'<div class="hero-tile"><img src="data:image/jpeg;base64,{b64}" alt="Sample image: {tag}">'
                     f'<span class="tag"><i style="background:{c}"></i>{tag}</span></div>')
    return "".join(tiles)


def _accuracy_answer() -> str:
    M = ui.RESULTS["modern"]["head"]
    return (f"On {M['all test']['n']:,} held-out test images it was right {M['all test']['accuracy']:.1%} of the time: "
            f"it caught {M['AI 2025 test split']['recall_ai']:.1%} of AI images from 19 generators of 2025 (Gemini, "
            f"GPT Image, Flux, Midjourney v7 and others), recognised {M['Real photos 2025']['real_correct']:.1%} of "
            f"real 2025 photos and {M['Real web 2010-19']['real_correct']:.1%} of everyday web images, and "
            f"{M['GenImage (odd half)']['accuracy']:.1%} of the older GenImage benchmark. On a generator it never saw "
            f"in training it still catches {ui.RESULTS['modern']['logo_mean']:.0%} on average. It is weakest on "
            f"Flux Pro 1.1 and GPT Image 1.5.")


def render():
    pages = st.session_state["_pages"]
    left, right = st.columns([1.1, 0.9], gap="large", vertical_alignment="center")
    with left:
        st.markdown(f"""
<div class="fade-in">
  <span class="eyebrow">{ui.icon('spark', 16)}Deep-learning image forensics</span>
  <h1 style="font-size:var(--t-hero);line-height:1.08;margin:20px 0;letter-spacing:-.03em">Can You Tell <em style="font-style:normal;background:linear-gradient(90deg,#8FB0FF,#B49CFF);-webkit-background-clip:text;background-clip:text;color:transparent">What's Real?</em></h1>
  <p style="color:var(--muted);font-size:var(--t-lg);max-width:52ch;margin:0 0 32px">Discover the truth behind every
  image. Analyze photographs using machine learning and uncover whether an image is authentic or AI-generated.</p>
</div>""", unsafe_allow_html=True)
        with st.container(horizontal=True, gap="small"):
            if st.button("Analyze an Image", type="primary", icon=":material/arrow_forward:", icon_position="right",
                         key="hero_cta"):
                st.switch_page(pages["detect"])
            if st.button("See how it works", key="hero_how"):
                st.switch_page(pages["how"])
        st.markdown(f"""
<div class="tech">
  <span>{ui.icon('layers', 16)}Tested on 19 generators from 2025</span>
  <span>{ui.icon('cpu', 16)}Community Forensics backbone</span>
  <span>{ui.icon('eye', 16)}Grad-CAM explanations</span>
  <span>{ui.icon('gauge', 16)}Honest about uncertainty</span>
</div>""", unsafe_allow_html=True)
    with right:
        st.markdown(f"""
<div class="hero-visual fade-in" style="--h:100%">
  <div style="position:relative"><div class="hero-grid">{_hero_tiles()}</div><div class="scanline" style="--h:calc(100% - 2px)"></div></div>
  <div class="hero-caption"><span>Four GenImage test images</span><span>Labels show the true source</span></div>
</div>""", unsafe_allow_html=True)

    st.markdown(ui.section_html("How it works", "Three steps from upload to verdict",
                                "No account and nothing stored. The same pipeline the model was evaluated with "
                                "runs on your image."), unsafe_allow_html=True)
    st.markdown(ui.tiles_html([
        ("upload", "Upload an image", "Drop a JPG, PNG or WebP file up to 10 MB, or paste a link to one."),
        ("cpu", "The model analyzes it", "A vision transformer trained on thousands of generators describes the "
                                         "image, and our head trained on 2025 generators scores it."),
        ("eye", "Read the evidence", "Get a calibrated probability, the regions that drove it, a frequency view "
                                     "and what the file itself says about its origin."),
    ], cols=3, numbered=True), unsafe_allow_html=True)

    st.markdown(ui.section_html("Why Real or AI?", "Built to be trusted, not just to look confident"),
                unsafe_allow_html=True)
    st.markdown(ui.tiles_html([
        ("layers", "Built for today's generators", "Trained and tested on Gemini, GPT Image, Flux, Midjourney v7, "
                                                   "Imagen 4 and 14 more generators released in 2025."),
        ("shield", "Free of a known shortcut", "GenImage's real photos are JPEGs and its AI images PNGs. We "
                                               "removed that cue, so the model can't cheat on file format."),
        ("eye", "Explains itself", "Grad-CAM heat maps show which regions pushed the score, so you can judge the "
                                   "result instead of trusting a number."),
        ("gauge", "Honest about doubt", "Scores in the middle of the scale are reported as uncertain instead of "
                                        "being forced into a yes or no."),
    ], cols=4), unsafe_allow_html=True)

    M = ui.RESULTS["modern"]["head"]
    st.markdown(ui.section_html("Results", "Measured on images the model never saw",
                                f"{M['all test']['n']:,} held-out test images: AI images from 19 generators of 2025, "
                                "real photos, everyday web images, the GenImage benchmark and screenshots."),
                unsafe_allow_html=True)
    st.markdown(ui.kpis_html([(f"{M['all test']['accuracy']:.1%}", "overall accuracy on the held-out test set"),
                              (f"{M['AI 2025 test split']['recall_ai']:.1%}", "of AI images from 2025 generators caught"),
                              (f"{M['Real web 2010-19']['real_correct']:.1%}", "of everyday web photos recognised as real"),
                              (f"{ui.RESULTS['modern']['logo_mean']:.0%}", "caught on a generator never seen in training")]),
                unsafe_allow_html=True)

    st.markdown(ui.section_html("Limitations", "What AI detection can't do"), unsafe_allow_html=True)
    lim = ["Generators released after the training data (late 2025 onwards) may be caught less often.",
           "Flux Pro 1.1 and GPT Image 1.5 are the hardest generators in our tests.",
           "Some real photos, especially polished stock and news images, are flagged; check the source.",
           "Heavy blur, shrinking or repeated compression push the score towards the middle.",
           "Partly edited photos, such as one inpainted object, are out of scope.",
           "A score is a likelihood. Use it together with the image's source, never as proof on its own."]
    st.markdown('<ul class="list-check">' + "".join(f"<li>{ui.icon('alert', 18)}<span>{t}</span></li>" for t in lim)
                + "</ul>", unsafe_allow_html=True)

    st.markdown(ui.section_html("FAQ", "Frequently asked questions"), unsafe_allow_html=True)
    for q, a in FAQ:
        with st.expander(q):
            st.markdown(_accuracy_answer() if a == "ACCURACY_ANSWER" else a)

    with st.container(key="cta_band"):
        st.markdown('<h2>Check an image now</h2><p>Upload a picture and get a calibrated verdict with the evidence '
                    'behind it in a few seconds.</p>', unsafe_allow_html=True)
        if st.button("Analyze an Image", type="primary", icon=":material/arrow_forward:", icon_position="right",
                     key="band_cta"):
            st.switch_page(pages["detect"])
