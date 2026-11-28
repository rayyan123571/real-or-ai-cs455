# Real or AI? — Redesign, accuracy protection and deployment report

Date: 29 November 2026. Scope: the web app at
https://real-or-ai-cs455-dqhyzc6gieszqvzqs2cpcv.streamlit.app/ and the code in this repository.
The last version before this work is kept on the branch `v1-before-redesign` (commit `5bd153c`).

## A. Existing project audit

**Architecture.** `src/` holds the ML pipeline (data preparation, bias fix, seven model families, training,
evaluation, Grad-CAM, inference); `app/` holds a Streamlit web app and a FastAPI service; `notebooks/` run
data preparation, training, evaluation and deployment on Google Colab. Python 3.12, PyTorch 2.5.1 (CPU wheels
in deployment), Streamlit 1.67, OpenCLIP 3.3, Pillow 13.

**Deployed model.** `clip_vitl14.pt` (run `M5_clip_linear_mixed`): a frozen CLIP ViT-L/14 image encoder with a
linear head (dropout 0.2, BatchNorm), trained 8 epochs with AdamW (lr 1e-3, cosine schedule) on Tiny-GenImage
images from Stable Diffusion 1.5, BigGAN and ADM plus real ImageNet photos. A second checkpoint,
`efficientnet_b0.pt`, is kept for comparison. Both live in the Hugging Face model repo
`rayyanch/real-or-ai-models` (commit `38521cf6`).

**Pipeline, verified in code.**
- Decoding: Pillow, RGBA/LA/P images flattened on white, then RGB (no BGR anywhere: OpenCV is not used).
- Normalisation (`to_model_input`): non-JPEG uploads are re-encoded as JPEG quality 96, matching the bias fix
  applied to every training image; JPEG uploads are used as they are.
- Resize the short side to 256 (bicubic), centre-crop 224, CLIP mean/std normalisation.
- Output: softmax over `CLASS_NAMES = ["Real", "AI-generated"]`; index 1 is the AI probability.
- Calibration: Platt scaling `p' = σ(3.713·logit(p) + 0.379)`, fitted on held-out images of the training
  generators only. The decision point of the calibrated model is a raw score of 0.4745.
- App decision: AI-generated if p' ≥ 0.65, real if p' ≤ 0.35, uncertain in between.
- Memory: on CPU the CLIP weights are stored in float16 and computed in float32 (`src/lowmem.py`).

**Bugs and weaknesses found.**
1. Visual: after a Streamlit update the panel CSS selector no longer matched, so every card had the page
   background ("everything one colour"); no button was styled as primary; 40 px buttons (below the 44 px
   touch target); fonts up to weight 700.
2. A spinner and the stale empty state were shown together while a result loaded.
3. Every evidence view (Grad-CAM, an 8-level stress sweep, the second model) was computed on every result,
   costing CPU time and memory on free hosting.
4. Security: `load_image` let Pillow open any format it knows (EPS, TIFF, ...); decompression-bomb warnings
   were not treated as errors; the image-link feature fetched any URL from the server, including private and
   cloud-metadata addresses (SSRF).
5. Reliability: an unsupported file reached Pillow's opener lookup with a format name it does not register
   (`MPO`) and crashed with `KeyError` instead of a message (found by the new tests, fixed).
6. Model downloads were not pinned to a commit or verified, so a changed upload would have been loaded
   silently.
7. Caches of results and Grad-CAM arrays had no expiry.

**Deployment limits.** Streamlit Community Cloud gives about 2.7 GB per app and puts apps to sleep after
12 hours without visitors. The earlier version went over the limit (fixed on 28 November with float16
weight storage); see section E for alternatives.

## B. ML accuracy protection

ACCURACY_SECTION

## C. UI/UX improvements

**Design system.** Generated with the UI/UX Pro Max skill (`search.py --design-system "AI SaaS tool dark mode"`
plus colour, style and typography searches); its first suggestion (luxury serif + gold) was off-topic, so
the query was narrowed as the skill instructs. Applied:
- Style: Dark Mode (OLED) on deep navy `#070B16`, cards `#0E1628`/`#131D33` with 1 px borders, soft shadows.
- Accent: electric blue `#4C7DFF` with a purple partner `#7C4DFF`; gradients only on primary buttons and the
  hero word; glass (backdrop blur with a visible border and an opaque fallback) only on the navbar and the
  hero visual.
- Semantic colours: real `#34D399`, AI `#FB7185`, uncertain `#FBBF24` (all ≥ 6.7:1 on the cards).
- Type: Space Grotesk headings, DM Sans body (the skill's "Tech Startup" pairing for AI products),
  weights 400/500/600, body 16 px, nothing under 12 px.
- 8-point spacing scale, 44 px minimum touch targets, visible focus rings, 150–300 ms transitions on
  transform/opacity/colour only, `prefers-reduced-motion` turns all animation off.
- Text contrast checked: body 16.6:1, secondary 7.4:1, button text on blue 5.5:1.

**Pages.**
- Navbar: logo, Home, AI Detection, How It Works, About, "Analyze an image" button; collapses into a
  Menu button below 860 px. (No theme toggle: the product is designed dark-only.)
- Home: hero "Can You Tell What's Real?" with the requested text, "Analyze an Image" CTA, technology
  indicators and a glass panel of four benchmark images with a slow scan line (true sources labelled, no
  invented predictions); How it works; Why Real or AI?; measured results; limitations; FAQ; closing CTA.
- AI Detection: drag-and-drop upload (or image link), preview with file details, detector choice, Analyze
  image, Replace image, Remove image; an animated scan over the image while the model actually runs;
  result card with a confidence ring, both class probabilities, low-confidence warning, disclaimer and JSON
  report; lazy evidence tabs (analysis details incl. raw score, Grad-CAM, frequency view, stress test,
  detector comparison); ten samples; batch mode with search, verdict filter, pagination and CSV export.
- How It Works: pipeline, model, data and the bias fix, how to read a score, evaluation charts.
- About: the project, what was done, what it can't do, references, technology. Footer on every page.

**Responsive.** Checked at 375, 768 and 1280 px on every page: no horizontal overflow, the navbar becomes a
menu, grids stack, the result ring sits above the text on phones.

## D. Technical improvements

- Lazy evidence tabs: only the open tab computes (Grad-CAM, stress sweep, second model on demand).
- Upload validation in one place (`src/inference.load_image`, used by the app and the API): allowed formats
  only, 32 px minimum side, 40 MP maximum, decompression bombs and damaged files rejected with clear messages;
  10 MB limit in the app and the server config.
- Image links: public http(s) only, every redirect hop checked, private/loopback/link-local addresses
  refused, response must be an image, 10 MB cap.
- Model pinning: downloads use the repo commit `38521cf6` and are checked against SHA-256 values in
  `src/config.py`; a mismatch deletes the file and stops.
- Session isolation: images and results live in `st.session_state` (per browser session); shared caches are
  keyed by the SHA-256 of the image bytes, expire after 30–60 minutes and hold results, not uploads.
- Streamlit hardening: XSRF protection on, error details hidden from visitors.
- `prob_ai_raw` and `calibrated` are now part of the prediction output so the app can show both.
- Memory: the server stays near 1.4 GB in use with a 2.3 GB peak while both models are loaded (limit 2.7 GB).
- Dependencies: no new runtime dependencies. Docker image moved to Python 3.12 with pinned CPU PyTorch.

## E. Deployment

DEPLOY_SECTION

## F. Final testing

TEST_SECTION

## G. Running instructions (Windows)

```powershell
git clone https://github.com/rayyan123571/real-or-ai-cs455.git
cd real-or-ai-cs455
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-deploy.txt
streamlit run app/streamlit_app.py
```
The first start downloads and verifies the checkpoints (about 1.2 GB) into `models\`; then open
http://localhost:8501. Tests: `pip install pytest`, then `pytest -q`. Browser test (needs Playwright and
Chrome): `python scripts/browser_e2e.py http://localhost:8501 <fixtures folder>`.
