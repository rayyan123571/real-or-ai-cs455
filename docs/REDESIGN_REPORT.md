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

**Original evaluation (Colab, full held-out test sets, raw model, threshold 0.5).**

| Test set | n | Accuracy | Precision | Recall (AI) | F1 | ROC-AUC | Confusion [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|---|
| Seen generators (SD 1.5, BigGAN, ADM) | 1,500 | 88.3% | 89.2% | 87.2% | 0.882 | 0.952 | [[671, 79], [96, 654]] |
| Unseen generators (GLIDE, VQDM, Wukong, Midjourney) | 15,833 | 83.2% | 92.9% | 79.5% | 0.857 | 0.926 | [[5226, 607], [2049, 7951]] |

**Fixed test set for before/after checks.** 700 images drawn with a fixed seed from those held-out sets:
350 real photos and 50 from each of the seven generators (no training images). Training read the dataset
as a shuffled stream, so the file numbers in the Colab predictions do not equal row numbers on the Hub. The
shuffle order was reproduced from the dataset's label column (it matches all 17,333 Colab test rows) and the
700 images were fetched from their exact rows; size and format match the Colab records for every image.

**Results on the fixed set (deployed pipeline: CPU, float16 weight storage).**

| | Accuracy | Precision | Recall (AI) | F1 | Confusion [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|
| Original Colab scores (GPU) for these 700 images | 84.7% | 89.3% | 78.9% | 0.838 | [[317, 33], [74, 276]] |
| Deployed pipeline, raw model score (same before and after the redesign) | 84.6% | 89.3% | 78.6% | 0.836 | [[317, 33], [75, 275]] |

Per generator (after): BigGAN 100%, GLIDE 96%, real photos 90.6%, VQDM 88%, SD 1.5 82%, ADM 72%,
Wukong 68%, Midjourney 44%.

**Prediction consistency.**
- Before vs after the redesign: identical calibrated probability and identical verdict for all 700 images
  (largest difference 0.0000). The raw score matched too, apart from the rounding of the new `prob_ai_raw`
  field: one image with a raw score of 0.499986 was reported as 0.5000, which moved it across the 0.5 line
  in the table above. That field now keeps six decimals.
- Deployed CPU pipeline vs the original Colab GPU evaluation: mean absolute difference 0.0007, largest
  0.015; 699 of 700 images get the same 0.5 decision (the other sits right at the threshold).
- Float16 weight storage vs full float32 on CPU: largest difference 0.0001 in the probability, the same verdict and the same 0.5 decision
  for all 700 images, so the memory saving costs no accuracy.
- The app's three-way decision (real / uncertain / AI on the calibrated probability) gives an answer for
  89.3% of the images and is right on 88.6% of those; 75 images are reported as uncertain and 71 receive a
  confident but wrong verdict.

**Accuracy issues found (reported, not changed).**
- Midjourney is the weak spot (44% caught here, 56.6% on the full set), followed by Wukong (68%).
- Calibration makes scores more extreme (for example a raw 0.815 becomes 0.997). It was fitted on held-out
  images of the training generators, so on unseen generators some wrong answers are shown with high
  confidence (71 of 700). The app says this next to every result.
- Proposed separate plan: refit the calibration on a validation set that includes other generators, or
  retrain the head with more generators, as a new checkpoint compared on an independent test set. The
  production model was not modified.

**Original weights preserved.** No training or fine-tuning was run. The checkpoints in the Hugging Face repo
and the local copies have the same SHA-256 (`f252e105…` for CLIP, `c00ae807…` for EfficientNet), and the app
now refuses any file that does not match them. Preprocessing, resolution, normalisation and class mapping
are unchanged (the before/after test above confirms it).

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

**Platforms compared (checked November 2026).**

| Option | Free tier | Fits the 1.2 GB CLIP model? | Sleep / cold start | Cost to avoid limits |
|---|---|---|---|---|
| Streamlit Community Cloud | yes, ~2.7 GB per app | yes (1.4 GB steady, 2.3 GB peak) | sleeps after 12 h without visitors; ~1 min to wake | no paid tier |
| Hugging Face Spaces | CPU Basic (2 vCPU, 16 GB) is listed as free, but since mid-2026 running Docker/Streamlit Spaces needs PRO | yes | free hardware sleeps after 48 h | PRO $9/month |
| Render | 512 MB RAM, 0.1 CPU | no | spins down after 15 min, ~1 min to wake | Standard 2 GB: $25/month |
| Railway | $1/month credit, 0.5 GB per service | no | sleeps when idle | Hobby $5/month plus usage |
| VPS: Oracle Cloud Always Free | 2 Arm cores, 12 GB RAM (halved in June 2026) | yes | always on | free, card needed at sign-up; you manage the server |

**Decision: stay on Streamlit Community Cloud** and improve its configuration. It is the only free option
that fits the model without a card or subscription, the app now stays well inside its memory limit, and the
existing URL keeps working. The Docker image is ready for a move to an Oracle Always Free VM or a paid
plan if the 12-hour sleep becomes a problem.

**Files prepared.** `Dockerfile` (Python 3.12, CPU PyTorch 2.5.1, web app by default, API with one
command, health check, non-root user, models downloaded and verified at start), `.dockerignore`,
`.gitignore` (both exclude `.env`, keys and `.streamlit/secrets.toml`), `docker-compose.yml` (web + API
sharing one model volume), `app/requirements.txt` for Streamlit Cloud, `.streamlit/config.toml`, README
deployment section. Model files are not in Git; they come from the Hugging Face repo at a pinned commit
with SHA-256 checks.

**Actual deployment status.** Pushed to `main` (commit `5dde88f`); Streamlit Community Cloud rebuilt the
app automatically. Tested on the live URL after the push: the new interface loads, a sample Midjourney image
was analysed (scan animation, then "AI-generated, 99%"), no resource-limit error.
Live URL: https://real-or-ai-cs455-dqhyzc6gieszqvzqs2cpcv.streamlit.app/
Nothing was purchased and no other account or service was created.

## F. Final testing

**Automated tests (pytest, 44 passed).** Upload safety (JPG/PNG/WebP/BMP accepted; GIF, TIFF, PDF, empty,
truncated, 16 px and decompression-bomb files rejected with messages), class mapping and thresholds,
calibration, checksum refusal for a wrong model file, link safety (private, loopback and cloud-metadata
addresses refused), result card content, the 2025 model's architecture and pinned head checksum, plus the
original pipeline tests.

**Browser end-to-end test (`scripts/browser_e2e.py`, 32/32 passed, 4 Dec 2026):** app start; JPG, JPEG and
PNG uploads analysed with label and percentage equal to the model's own output; replace, repeat and remove;
a new image never shows the previous result; damaged, non-image, tiny, GIF and >10 MB files rejected;
two browser sessions isolated; every evidence tab renders; no horizontal overflow or error on Home, AI
Detection, How It Works and About at 375, 768 and 1280 px.

**Prediction consistency:** before/after the redesign identical on 700 GenImage test images (section B).
The 2025 model's output in the app equals the offline evaluation (largest difference 8e-8 on 21 images).

**Memory:** with the 2025 model as default the server peaks at 0.97 GB in a full session including Grad-CAM,
the stress test and the model comparison (limit about 2.7 GB). The 1.2 GB CLIP model loads only when chosen,
and alone.

**Accuracy of the deployed model:** see `docs/MODERN_MODEL.md` (92.1% on 1,525 held-out images).

**Remaining limitations:** stock-style real photos are the weakest group (84.8% recognised); Flux Pro 1.1 is
the hardest generator; newer generators may be caught less often.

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
