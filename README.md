# Real or AI? — Robust & Explainable Detection of AI-Generated Images

**CS455 Deep Learning · Fall 2026 · Air University Multan Campus**

A deep-learning system that decides whether an image is a **real photograph** or **AI-generated**,
explains its decision with **Grad-CAM**, checks **C2PA content credentials**, and is served as a
**REST API (FastAPI)** and a **web app (Streamlit)** deployable to Hugging Face Spaces.

The project goes beyond "train a classifier" on three points taken from recent research:

| Research gap | What this project does |
|---|---|
| **Dataset bias** – in GenImage, real photos are JPEG and AI images are PNG with fixed sizes, so detectors learn the file format instead of AI artifacts ([Fake or JPEG?, arXiv 2403.17608](https://arxiv.org/abs/2403.17608)) | Measures the bias with a *metadata-only shortcut test*, removes it (AI images → JPEG q96 like ImageNet, identical resize/crop for both classes) and runs a with/without ablation |
| **Generalisation** – detectors score ~99 % on the generator they were trained on and collapse on others ([GenImage, NeurIPS 2023](https://arxiv.org/abs/2306.08571)) | Cross-generator protocol: train on Stable Diffusion only (or 3 generators), report accuracy on every *unseen* generator |
| **Robustness & explainability** – real images are re-compressed, resized and blurred by social media; most detectors are black boxes | Robustness curves (JPEG / downscale / blur / noise), Grad-CAM for every architecture, provenance check |

---

## 1. Project structure

```
RealOrAI-CS455/
├── src/
│   ├── config.py         labels, generators, default hyper-parameters, robustness levels
│   ├── data_prep.py      download (Tiny-GenImage, CIFAKE, GenImage folders), EDA, shortcut test, splits
│   ├── transforms.py     bias fix, augmentation, robustness perturbations
│   ├── dataset.py        PyTorch Dataset / DataLoaders from a manifest CSV
│   ├── models.py         M1–M6 architectures + Grad-CAM target layers
│   ├── train.py          training engine (AMP, schedulers, early stopping, checkpoints, curves)
│   ├── experiments.py    experiment suites (lr, optimizer, batch size, regularisation, BN, augmentation, bias fix, generators, scheduler)
│   ├── tune.py           Optuna hyper-parameter search
│   ├── evaluate.py       metrics, per-generator table, ROC, confusion matrices, robustness, speed, model comparison
│   ├── gradcam.py        Grad-CAM overlays and galleries
│   ├── provenance.py     C2PA + metadata check
│   ├── inference.py      Predictor used by the API and the web app
│   ├── checkpoint.py     save / load trained models
│   └── colab.py          Google Colab + Drive helpers
├── app/
│   ├── api.py            FastAPI service
│   ├── streamlit_app.py  web app entry point: navbar, page routing, footer
│   ├── ui.py             design tokens, CSS, upload validation, result components
│   ├── screens/          home, detect (AI Detection), how (How It Works), about
│   ├── examples/         10 benchmark sample images
│   └── assets/results.json  evaluation numbers shown in the app
├── notebooks/            01 data & EDA · 02 training · 03 evaluation · 04 deployment (Google Colab)
├── deploy/prepare_space.py   builds Hugging Face Space folders
├── tests/                end-to-end tests (pytest, CPU, ~30 s)
├── scripts/              toy-data generator, notebook builder, prediction-consistency check, browser e2e test
├── docs/REDESIGN_REPORT.md  audit, accuracy protection, redesign, hosting and test report
├── models/               put trained checkpoints (*.pt) here for the app
├── .streamlit/config.toml   theme and server settings
├── Dockerfile, docker-compose.yml, .dockerignore
└── requirements.txt / requirements-deploy.txt
```

## 2. Models

| ID | Model | Idea | Trainable params |
|---|---|---|---|
| M1 | Custom CNN (`cnn`) | 4 VGG-style blocks, written from scratch; BN and dropout switchable | 1.2 M |
| M2 | ResNet-50 (`resnet50`) | ImageNet-pretrained, fine-tuned (CNNSpot-style) | 23.5 M |
| M3 | EfficientNet-B0 (`efficientnet_b0`) | light CNN, used for the experiment grid | 4.0 M |
| M4 | ViT-B/16 (`vit_b16`), Swin-T (`swin_t`) | Vision Transformers | 86 M / 27.5 M |
| M5 | CLIP ViT-L/14 + linear head (`clip_linear`) | frozen CLIP features (UnivFD, CVPR 2023) – best known cross-generator generaliser | 1.5 k |
| M6 | Dual-branch (`dual_branch`) — **ours** | EfficientNet RGB branch + frequency branch (FFT spectrum + up-sampling residual, after NPR CVPR 2024), gated fusion | 4.8 M |

## 3. Data

| Dataset | Size | Use |
|---|---|---|
| [Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) | 35,000 images (17,500 real ImageNet + 2,500 from each of ADM, BigGAN, GLIDE, Midjourney, SD v1.5, VQDM, Wukong), 8.4 GB | main dataset |
| [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | 120,000 images, 32×32 | optional second dataset |
| [GenImage](https://github.com/GenImage-Dataset/GenImage) official folders | up to 2.68 M images | optional scale-up (`python -m src.data_prep folder --root ...`) |
| Own test set | ~300 images | real phone photos + images from 2025-26 generators (`data/own_test/real`, `data/own_test/fake`) |

> Tiny-GenImage contains no SD v1.4 files, so the "train on SD v1.4" protocol automatically uses
> SD v1.5 (same architecture). Licence: CC BY-NC-SA 4.0 — academic, non-commercial use only.

**Splits (cross-generator protocol)** — `train / val / test_in` (80/10/10) contain the training
generator(s) plus an equal number of real photos; `test_cross` contains *only* generators never
seen in training plus held-out real photos.

## 4. Quick start on Google Colab (recommended)

1. Upload this whole folder to Google Drive as `MyDrive/RealOrAI-CS455`.
2. Open the notebooks from Drive with Google Colab, in order:

| Notebook | Runtime | Produces |
|---|---|---|
| `01_data_and_eda.ipynb` | CPU | dataset on Drive, EDA figures, shortcut test, splits (Phase 1) |
| `02_training.ipynb` | GPU | trained M1–M6, experiment suites, Optuna study |
| `03_evaluation.ipynb` | GPU | metrics, per-generator, robustness, Grad-CAM, model comparison; copies the best models to `models/` |
| `04_deployment.ipynb` | CPU | API test, Hugging Face Spaces deployment (PRO plan) |
| `05_free_deployment.ipynb` | CPU | free deployment: models to Hugging Face, web app on Streamlit Cloud, public API demo |

The first notebook downloads Tiny-GenImage once (~10 min) and keeps one archive on Drive; later
sessions unpack it to Colab's local disk in 1–2 minutes.

## 5. Command line (any machine)

```bash
pip install -r requirements.txt

# data
python -m src.data_prep tiny  --out data/tiny_genimage
python -m src.data_prep eda   --manifest data/tiny_genimage/manifest.csv --out outputs/eda
python -m src.data_prep split --manifest data/tiny_genimage/manifest.csv --train-generators SD14

# training (split file from the previous step)
python -m src.train --manifest data/tiny_genimage/manifest_split_SD14.csv --model resnet50 --epochs 10 --lr 1e-4
python -m src.experiments --suite lr --manifest data/tiny_genimage/manifest.csv --epochs 5
python -m src.tune --manifest data/tiny_genimage/manifest_split_SD14.csv --trials 20

# evaluation
python -m src.evaluate report --ckpt outputs/runs/<run>/best.pt --manifest outputs/runs/<run>/split.csv \
       --out outputs/eval/<run> --extra own=data/own_test
python -m src.evaluate compare --reports outputs/eval/* --out outputs/eval/_comparison
```

Every training run writes `best.pt`, `history.csv`, `curves.png`, `summary.json` and the exact `split.csv`.

## 6. API

```bash
cp outputs/runs/<run>/best.pt models/resnet50.pt
uvicorn app.api:app --port 8000          # docs: http://localhost:8000/docs
```

| Method | Path | Description |
|---|---|---|
| GET | `/health` | status, loaded models, device |
| GET | `/models` | metadata of each checkpoint |
| POST | `/predict?model=&explain=true` | image → `label` (Real / AI-generated / Uncertain), `prob_ai`, `prob_real`, `confidence`, `inference_ms`, `provenance`, optional Grad-CAM PNG (base64) |
| POST | `/predict/batch` | up to 32 images |
| POST | `/compare` | one image through every loaded model |
| POST | `/robustness?kind=jpeg` | AI-probability as the image is degraded |

```bash
curl -X POST "http://localhost:8000/predict?explain=false" -F "file=@photo.jpg;type=image/jpeg"
```

Uploads are limited to 10 MB and image types; non-images return 400/415; no model loaded returns 503.

## 7. Web app

Live: **https://real-or-ai-cs455-dqhyzc6gieszqvzqs2cpcv.streamlit.app/**

```bash
streamlit run app/streamlit_app.py
```
Dark interface built from a UI/UX Pro Max design system (Dark Mode OLED base, Space Grotesk + DM Sans,
electric-blue/purple accents, glass only on the navbar and hero), code in `app/ui.py` and `app/screens/`.

| Page | What it does |
|---|---|
| Home | hero, how it works, why it can be trusted, measured results, limitations, FAQ |
| AI Detection | drag-and-drop upload or image link → preview → **Analyze image** → verdict ring with calibrated probabilities for both classes, low-confidence warning, JSON report; lazy evidence tabs: analysis details, Grad-CAM, frequency view, stress test, detector comparison; 10 benchmark samples; batch mode (30 images, search, filter, pagination, CSV export) |
| How It Works | pipeline, model, data and bias fix, how to read a score, evaluation charts |
| About | the project, what it is built on, technology |

Inference matches training: non-JPEG uploads are saved as JPEG (quality 96) first, as every training
image was. The CLIP probe's probabilities are calibrated (Platt scaling fitted on training-generator
images only); the raw model score is shown next to it. On CPU the CLIP weights are stored in float16 and
computed in float32 (`src/lowmem.py`): about half the memory, same predictions (checked on 700 test
images, see `docs/REDESIGN_REPORT.md`). Uploads are validated before they reach the model: 10 MB limit,
JPG/PNG/WebP/BMP only (decoded with Pillow restricted to those formats), at least 32 px per side, no
decompression bombs, damaged files rejected with a clear message. Image links must be public http(s)
addresses that return an image (private/internal addresses are refused, also after redirects).

## 8. Deployment

**Current: Streamlit Community Cloud (free).** It gives each app about 2.7 GB of memory; this app runs at
about 1.3 GB with peaks near 2.3 GB while the model loads, so it fits. Apps sleep after 12 hours without
visitors and take about a minute to wake. Settings: main file `app/streamlit_app.py`, Python 3.12,
requirements in `app/requirements.txt`. The models are downloaded from the Hugging Face model repo
`rayyanch/real-or-ai-models` at a pinned commit and checked against their SHA-256 (`src/config.py`), so
a different file can never be loaded silently.

| Option (checked Nov 2026) | Free tier | Fits a 1.2 GB CLIP model? | Notes |
|---|---|---|---|
| Streamlit Community Cloud | yes | yes (~2.7 GB per app) | sleeps after 12 h idle; current host |
| Hugging Face Spaces | CPU Basic now needs PRO ($9/month) for Docker/Streamlit apps | yes (16 GB) | our Space creation failed with 402 |
| Render | 512 MB RAM, sleeps after 15 min | no | Standard plan (2 GB) is $25/month |
| Railway | $1/month credit, 0.5 GB per service | no | Hobby $5/month plus usage |
| Oracle Cloud Always Free VM | 2 Arm cores, 12 GB (since June 2026) | yes | needs a card for sign-up; you run the VM |

**Docker (any VM or paid platform):**
```bash
docker build -t real-or-ai .
docker run -p 8501:8501 -v realorai-models:/app/models real-or-ai      # web app
docker compose up --build                                               # web app :8501 + API :8000
```
The image does not contain the checkpoints; they are downloaded and verified on first start into the
`/app/models` volume. No secrets are needed for the public model repo; never commit tokens
(`.gitignore` and `.dockerignore` exclude `.env` and `.streamlit/secrets.toml`).

## 9. Run locally on Windows

```powershell
git clone https://github.com/rayyan123571/real-or-ai-cs455.git
cd real-or-ai-cs455
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-deploy.txt
streamlit run app/streamlit_app.py
```
The first start downloads the model files (about 1.4 GB) into `models\` and checks their SHA-256 hashes. Open http://localhost:8501.
Tests: `pip install pytest` then `pytest -q`.

## 10. Tests

```bash
python scripts/make_synthetic_data.py   # optional toy data
pytest -q                               # 44 tests: data, bias fix, all models, Grad-CAM, training,
                                        # evaluation, Optuna, provenance, API, upload safety
```
The toy dataset is only for testing the code paths — never for reported results.

## 11. Limitations

* Accuracy drops on generators the model never saw, especially 2025-26 commercial models.
* Partly edited (inpainted) photos are out of scope.
* Metadata/C2PA signals are easily stripped; their absence proves nothing.

## References

1. Zhu et al., *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*, NeurIPS 2023.
2. Grommelt et al., *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets*, arXiv 2403.17608.
3. Ojha, Li, Lee, *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (UnivFD), CVPR 2023.
4. Tan et al., *Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection* (NPR), CVPR 2024.
5. Wang et al., *CNN-generated images are surprisingly easy to spot... for now* (CNNSpot), CVPR 2020.
6. Yan et al., *A Sanity Check for AI-generated Image Detection* (AIDE / Chameleon), ICLR 2025.
7. Bird & Lotfi, *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*, IEEE Access 2024.
8. Selvaraju et al., *Grad-CAM*, ICCV 2017.
