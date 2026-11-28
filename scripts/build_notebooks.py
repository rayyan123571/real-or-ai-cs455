"""Generates the four Google Colab notebooks in notebooks/ (keeps them in sync
with the code). Run: python scripts/build_notebooks.py"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = """# --- Setup (run every session) ---------------------------------------------
from google.colab import drive
drive.mount('/content/drive')

PROJECT = '/content/drive/MyDrive/RealOrAI-CS455'   # <- the folder you uploaded to Drive
%cd $PROJECT
!pip install -q -r requirements.txt

import sys; sys.path.insert(0, PROJECT)
from src.colab import gpu_info, free_disk_gb
print('GPU:', gpu_info(), '| free local disk: %.0f GB' % free_disk_gb())"""

DATA = """# --- Dataset: Tiny-GenImage (35k images, ~8.4 GB) ---------------------------
# First session: downloads from Hugging Face (~10 min) and saves ONE archive to Drive.
# Later sessions: unpacks that archive to Colab's fast disk (~1-2 min).
from src.colab import prepare_dataset
from src.data_prep import export_tiny_genimage

DATA = '/content/data'
CACHE = f'{PROJECT}/data_cache'
OUT = f'{PROJECT}/outputs'
df = prepare_dataset('tiny_genimage', DATA, CACHE, lambda out: export_tiny_genimage(out))
df.groupby(['generator', 'format']).size()"""


def nb(cells):
    out = []
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}}}


def md(s):
    return ("markdown", s)


def code(s):
    return ("code", s)


NOTEBOOKS = {
    # ------------------------------------------------------------------ 01
    "01_data_and_eda.ipynb": [
        md("""# Real or AI? — 01 Data preparation & EDA (Phase 1)
**CS455 Deep Learning · Fall 2026**

This notebook produces everything the Phase 1 report needs about the data:
1. download Tiny-GenImage (real ImageNet photos + 7 generators) and, optionally, CIFAKE
2. exploratory data analysis (class balance, file formats, image sizes, JPEG quality, samples)
3. the **shortcut test** — proof that GenImage has a JPEG/size bias — and our fix
4. the cross-generator train / validation / test splits

Runtime: CPU is enough for this notebook (`Runtime > Change runtime type`)."""),
        code(SETUP),
        md("## 1. Download the dataset"),
        code(DATA),
        md("""### Optional: CIFAKE (120k images, 32×32) as a second, simpler dataset
Needs a Kaggle API token: kaggle.com → Settings → API → *Create New Token*, then upload `kaggle.json` when asked."""),
        code("""RUN_CIFAKE = False
if RUN_CIFAKE:
    import os
    from google.colab import files
    if not os.path.exists('/root/.kaggle/kaggle.json'):
        files.upload()  # choose kaggle.json
        !mkdir -p /root/.kaggle && mv kaggle.json /root/.kaggle/ && chmod 600 /root/.kaggle/kaggle.json
    from src.data_prep import download_cifake
    cifake = download_cifake(f'{DATA}/cifake')
    print(cifake.groupby(['orig_split', 'generator']).size())"""),
        md("## 2. Exploratory data analysis"),
        code("""from src.data_prep import run_eda
from IPython.display import Image, display
import json

summary = run_eda(df, out_dir=f'{OUT}/eda')
for f in ['01_counts', '02_format_by_class', '03_size_by_generator', '04_jpeg_quality', '05_samples']:
    display(Image(f'{OUT}/eda/{f}.png'))
print(json.dumps(summary['bias_report'], indent=2))"""),
        md("""## 3. The dataset bias (key Phase 1 finding)
* Every **real** photo is a JPEG (quality ≈ 96) of varying size; every **AI** image is a PNG with one fixed
  size per generator (BigGAN 128, ADM/GLIDE/VQDM 256, SD/Wukong 512, Midjourney 1024).
* The *shortcut test* trains a classifier on **file metadata only** (no pixels). Balanced accuracy ≈ 1.0
  ⇒ a CNN could “solve” the dataset without learning anything about AI generation.
* **Our fix** (in `src/transforms.py`): AI images are JPEG-compressed at quality 96 like the real ones and both
  classes get the same resize + crop. After the fix the metadata classifier drops to ≈ 0.5 (chance).

Below: the same image before/after the fix as the model sees it."""),
        code("""import matplotlib.pyplot as plt
from PIL import Image as PILImage
from src.transforms import BiasFix, build_eval_transform, denormalize

fix, tf = BiasFix(), build_eval_transform()
rows = df[df.label == 1].groupby('generator').head(1)
fig, axes = plt.subplots(2, len(rows), figsize=(2.4 * len(rows), 5))
for i, (_, r) in enumerate(rows.iterrows()):
    with PILImage.open(r.filepath) as im:
        fmt, im = im.format, im.convert('RGB')
    axes[0, i].imshow(im); axes[0, i].set_title(f'{r.generator}\\n{fmt} {im.size[0]}px', fontsize=8)
    axes[1, i].imshow(denormalize(tf(fix(im, 1, fmt)))); axes[1, i].set_title('after fix: JPEG q96, 224px', fontsize=8)
    for a in axes[:, i]: a.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/eda/06_bias_fix_examples.png', dpi=120); plt.show()"""),
        md("""## 4. Cross-generator splits
* **Protocol A (official GenImage style):** train on **one** generator (SD v1.4 → SD v1.5 here, since
  Tiny-GenImage ships no SD1.4 files; same architecture), test on all others.
* **Protocol B (mixed):** train on SD + BigGAN (GAN) + ADM, test on the 4 remaining generators.

In both, `test_cross` contains only generators the model never saw."""),
        code("""from src.data_prep import make_splits
from src import config
import os
os.makedirs(f'{OUT}/splits', exist_ok=True)

split_a = make_splits(df, config.DEFAULT_TRAIN_GENERATORS)
split_a.to_csv(f'{OUT}/splits/split_A_single.csv', index=False)

split_b = make_splits(df, config.MIXED_TRAIN_GENERATORS)
split_b.to_csv(f'{OUT}/splits/split_B_mixed.csv', index=False)"""),
        md("""## 5. Augmentation preview
Training uses the **strong** pipeline: random down-scaling, blur, JPEG (q 30–100), crop, flip, colour jitter —
so the detector survives social-media style processing."""),
        code("""from src.transforms import build_train_transform
aug = build_train_transform('strong')
r = df[df.label == 1].iloc[0]
img = fix(PILImage.open(r.filepath).convert('RGB'), 1, 'PNG')
fig, axes = plt.subplots(1, 6, figsize=(14, 2.6))
for a in axes:
    a.imshow(denormalize(aug(img))); a.axis('off')
plt.suptitle('Six random augmentations of one training image'); plt.tight_layout()
plt.savefig(f'{OUT}/eda/07_augmentation.png', dpi=120); plt.show()"""),
    ],
    # ------------------------------------------------------------------ 02
    "02_training.ipynb": [
        md("""# Real or AI? — 02 Model training & experiments (Phase 2)
Runtime: **GPU** (`Runtime > Change runtime type > T4 / L4 / A100`).

* Section 1 trains the six architectures (M1–M6).
* Section 2 runs the experiments the guidelines ask for (learning rate, optimizer, batch size,
  regularisation, batch norm, augmentation) plus our own (bias fix on/off, 1 vs 3 training generators).
* Section 3 tunes hyperparameters with Optuna.

Everything is saved under `outputs/` on Drive, so a disconnect loses at most one run."""),
        code(SETUP),
        code(DATA),
        code("""import pandas as pd
from src.train import train
from src.colab import relink
SPLIT_A = f'{OUT}/splits/split_A_single.csv'      # made in notebook 01
SPLIT_B = f'{OUT}/splits/split_B_mixed.csv'
split_a = relink(pd.read_csv(SPLIT_A), 'tiny_genimage', DATA)
split_b = relink(pd.read_csv(SPLIT_B), 'tiny_genimage', DATA)
split_a.groupby(['split', 'label']).size().unstack()"""),
        md("""## 1. The six models
Approximate time per epoch on a T4 (≈5k training images): CNN 1 min · EfficientNet 1.5 min ·
ResNet-50 2 min · Swin-T 3 min · ViT-B/16 4 min · CLIP ViT-L/14 probe 5 min · dual-branch 2 min.
On an A100 roughly 3× faster. Run the cells you need; each saves `outputs/runs/<name>/best.pt`."""),
        code("""RUNS = f'{OUT}/runs'
MODELS = {
    'M1_cnn':          dict(model='cnn', pretrained=False, lr=1e-3, epochs=20, batch_size=64),
    'M2_resnet50':     dict(model='resnet50', lr=1e-4, epochs=10, batch_size=64),
    'M3_efficientnet': dict(model='efficientnet_b0', lr=3e-4, epochs=10, batch_size=64),
    'M4_vit_b16':      dict(model='vit_b16', lr=3e-5, epochs=8, batch_size=32),
    'M4b_swin_t':      dict(model='swin_t', lr=5e-5, epochs=8, batch_size=32),
    'M5_clip_linear':  dict(model='clip_linear', clip_arch='ViT-L-14', lr=1e-3, epochs=8, batch_size=64, augment='basic'),
    'M6_dual_branch':  dict(model='dual_branch', lr=3e-4, epochs=10, batch_size=64),
}
results = {}"""),
        code("""# Train one model at a time (change the name), or loop over all of them:
for name in ['M1_cnn', 'M3_efficientnet', 'M2_resnet50']:
    results[name] = train(MODELS[name], split_a, out_dir=RUNS, run_name=name)"""),
        code("""for name in ['M4_vit_b16', 'M4b_swin_t', 'M5_clip_linear', 'M6_dual_branch']:
    results[name] = train(MODELS[name], split_a, out_dir=RUNS, run_name=name)"""),
        code("""import glob, json
from IPython.display import Image, display
rows = []
for f in sorted(glob.glob(f'{RUNS}/*/summary.json')):
    s = json.load(open(f))
    rows.append({'run': s['run_name'], 'val_auc': s['best_val_auc'],
                 'seen_acc': s['test'].get('test_in', {}).get('acc'),
                 'unseen_acc': s['test'].get('test_cross', {}).get('acc'),
                 'unseen_auc': s['test'].get('test_cross', {}).get('auc'),
                 'params_M': s['params_total'] / 1e6, 'sec/epoch': s['mean_epoch_time_s']})
pd.DataFrame(rows).round(4)"""),
        code("""for f in sorted(glob.glob(f'{RUNS}/*/curves.png')):
    display(Image(f))"""),
        md("""## 2. Experiments
Each suite trains EfficientNet-B0 (or the custom CNN for the CNN-specific suites) with ONE setting changed.
`epochs=5` keeps a suite to ~20–40 min on a T4. When the work is done, use
`Runtime > Disconnect and delete runtime` so the GPU does not sit idle and use up your quota. Results: `outputs/experiments/<suite>/results.csv/.png`."""),
        code("""from IPython.display import Image, display
from src.experiments import run_suite
EXP = f'{OUT}/experiments'
# finished runs are skipped automatically, so this cell can be re-run after a disconnect
SUITES = ['lr', 'optimizer', 'batch_size', 'regularization', 'batchnorm', 'augmentation', 'bias_fix']
for suite in SUITES:
    run_suite(suite, split_a, epochs=5, out_root=EXP)
    display(Image(f'{EXP}/{suite}/results.png'))"""),
        md("""### Protocol B: does training on more generators help on unseen ones?
(The `generators` suite builds its own splits from the full manifest.)"""),
        code("""from IPython.display import Image, display
run_suite('generators', df, epochs=5, out_root=EXP)
display(Image(f'{EXP}/generators/results.png'))"""),
        md("""### Best model on Protocol B
Train the strongest architecture from Section 1 on the mixed split too (used in the app)."""),
        code("""best_arch = 'M5_clip_linear'   # <- set to the best model from the table above
results[best_arch + '_mixed'] = train(MODELS[best_arch], split_b, out_dir=RUNS, run_name=best_arch + '_mixed')"""),
        md("## 3. Hyperparameter tuning (Optuna)"),
        code("""from IPython.display import Image, display
from src.tune import tune
# 10 trials x 3 epochs (~1 hour on a T4); bad trials are stopped early by the pruner
study = tune(split_a, model='efficientnet_b0', n_trials=10, epochs=3, out_root=f'{OUT}/tuning')
display(Image(f'{OUT}/tuning/efficientnet_b0/optimization_history.png'))
display(Image(f'{OUT}/tuning/efficientnet_b0/param_importances.png'))
study.best_params"""),
        code("""# Retrain with the best parameters for the full number of epochs
best = dict(model='efficientnet_b0', epochs=12, **study.best_params)
if best['optimizer'] == 'sgd':
    best['lr'] = min(best['lr'] * 30, 0.1)
results['M3_efficientnet_tuned'] = train(best, split_a, out_dir=RUNS, run_name='M3_efficientnet_tuned')"""),
    ],
    # ------------------------------------------------------------------ 03
    "03_evaluation.ipynb": [
        md("""# Real or AI? — 03 Evaluation, robustness & explainability (Phase 2)
For every trained model: accuracy / precision / recall / F1 / ROC-AUC, confusion matrices, accuracy per
generator (seen vs unseen), robustness to JPEG / downscaling / blur / noise, inference speed, Grad-CAM."""),
        code(SETUP),
        code(DATA),
        code("""import glob, os, pandas as pd
from IPython.display import Image, display
from src.evaluate import full_report, compare_reports
from src.colab import relink

RUNS, EVAL = f'{OUT}/runs', f'{OUT}/eval'
runs = sorted(d for d in glob.glob(f'{RUNS}/*') if os.path.exists(f'{d}/best.pt'))
print('\\n'.join(runs))"""),
        md("""### Extra test sets (optional)
* **Own test set** — our original contribution: put ~150 real phone photos in `data/own_test/real/` and
  ~150 images from 2025–26 generators (ChatGPT / Gemini / Flux / Midjourney v7…) in `data/own_test/fake/`
  inside the project folder on Drive.
* **Chameleon** (AIDE, ICLR 2025): if you obtain it, point to its folder (`0_real` / `1_fake`)."""),
        code("""EXTRA = {}
if os.path.isdir(f'{PROJECT}/data/own_test'):
    EXTRA['own_2026'] = f'{PROJECT}/data/own_test'
# EXTRA['chameleon'] = '/content/Chameleon'
EXTRA"""),
        code("""# evaluates every trained model; models already evaluated are skipped (safe to re-run)
for run in runs:
    name = os.path.basename(run)
    if os.path.exists(f'{EVAL}/{name}/metrics.json'):
        print(f'===== {name}: already evaluated'); continue
    split = relink(pd.read_csv(f'{run}/split.csv'), 'tiny_genimage', DATA)
    print(f'===== {name}')
    full_report(f'{run}/best.pt', split, f'{EVAL}/{name}', extra_sets=EXTRA, max_robust_images=600)"""),
        md("## Comparison of all models"),
        code("""from IPython.display import Image, display
table = compare_reports(sorted(glob.glob(f'{EVAL}/*')), f'{EVAL}/_comparison')
display(Image(f'{EVAL}/_comparison/comparison.png'))
display(Image(f'{EVAL}/_comparison/robustness_comparison.png'))
table.round(4)"""),
        md("## Per-generator results, ROC and confusion matrices of one model"),
        code("""from IPython.display import Image, display
MODEL = 'M5_clip_linear_mixed'   # best model: CLIP trained on 3 generators (Protocol B)
for f in ['per_generator', 'roc', 'confusion_test_in', 'confusion_test_cross', 'robustness']:
    p = f'{EVAL}/{MODEL}/{f}.png'
    if os.path.exists(p): display(Image(p))
pd.read_csv(f'{EVAL}/{MODEL}/per_generator.csv').round(4)"""),
        md("## Grad-CAM: what does the model look at?"),
        code("""from IPython.display import Image, display
from src.checkpoint import load_checkpoint
from src.gradcam import gradcam_gallery
from src.utils import get_device
model, ckpt = load_checkpoint(f'{RUNS}/{MODEL}/best.pt', get_device())
split = relink(pd.read_csv(f'{RUNS}/{MODEL}/split.csv'), 'tiny_genimage', DATA)
for s in ['test_in', 'test_cross']:
    out = gradcam_gallery(model, split[split.split == s], f'{EVAL}/{MODEL}/gradcam_{s}.png', n=8,
                          img_size=ckpt['config'].get('img_size', 224), title=f'{MODEL} - {s}')
    display(Image(out))"""),
        md("""## Error analysis
The most confident mistakes are the most informative ones for the report."""),
        code("""pred = pd.read_csv(f'{EVAL}/{MODEL}/predictions.csv')
wrong = pred[pred.pred != pred.label].copy()
wrong['confidence'] = (wrong.prob_ai - 0.5).abs()
print(wrong.groupby(['set', 'generator']).size())
import matplotlib.pyplot as plt
from PIL import Image as PILImage
top = wrong.sort_values('confidence', ascending=False).head(8)
fig, axes = plt.subplots(1, len(top), figsize=(2.3 * len(top), 2.8))
for a, (_, r) in zip(axes, top.iterrows()):
    a.imshow(PILImage.open(r.filepath).convert('RGB')); a.axis('off')
    a.set_title(f'{r.generator}\\nP(AI)={r.prob_ai:.2f}', fontsize=8)
plt.tight_layout(); plt.savefig(f'{EVAL}/{MODEL}/worst_errors.png', dpi=120); plt.show()"""),
        md("## Pick the models for the app\nCopies checkpoints into `models/`, which the API and the web app load."),
        code("""import shutil
os.makedirs(f'{PROJECT}/models', exist_ok=True)
for run, ship_name in [('M5_clip_linear_mixed', 'clip_vitl14'), ('M3_efficientnet', 'efficientnet_b0')]:
    if os.path.exists(f'{RUNS}/{run}/best.pt'):
        shutil.copy(f'{RUNS}/{run}/best.pt', f'{PROJECT}/models/{ship_name}.pt')
!ls -lh $PROJECT/models"""),
    ],
    # ------------------------------------------------------------------ 04
    "04_deployment.ipynb": [
        md("""# Real or AI? — 04 API & deployment (Phase 2)
1. test the FastAPI service inside Colab
2. publish the web app and the API as two free **Hugging Face Spaces**

Runtime: CPU is enough."""),
        code(SETUP),
        md("## 1. Test the REST API"),
        code("""import os, glob
os.environ['MODEL_DIR'] = f'{PROJECT}/models'
from fastapi.testclient import TestClient
import app.api as api
client = TestClient(api.app)
print(client.get('/health').json())

sample = glob.glob('/content/data/tiny_genimage/**/*.png', recursive=True)[:1] or \\
         glob.glob(f'{PROJECT}/data/**/*.jp*g', recursive=True)[:1]
if sample:
    r = client.post('/predict', files={'file': ('img.png', open(sample[0], 'rb').read(), 'image/png')})
    body = r.json(); body.pop('heatmap_png_base64', None); body"""),
        code("""# Response time of /predict for the default model (for the report)
import time
if sample:
    t = time.time()
    for _ in range(10):
        client.post('/predict?provenance=false', files={'file': ('img.png', open(sample[0], 'rb').read(), 'image/png')})
    print(f'{(time.time() - t) / 10 * 1000:.0f} ms per request (incl. upload + preprocessing)')
else:
    print('No sample image found - run notebook 01 first or upload a test image.')"""),
        md("""## 2. Deploy to Hugging Face Spaces
1. Create a free account on huggingface.co and an **access token with write permission**
   (Settings → Access Tokens).
2. Run the cells below. They build `deploy/space_web` and `deploy/space_api` and upload them.
3. Each Space builds for ~5–10 min; then the app is live at `https://huggingface.co/spaces/<user>/<name>`."""),
        code("""# build the two Space folders on Colab's local disk (fast; nothing is written to Drive)
!rm -rf /content/deploy
!python deploy/prepare_space.py --models models/*.pt --out /content/deploy
!ls -la /content/deploy/space_web /content/deploy/space_web/models"""),
        code("""# paste your Hugging Face WRITE token in the box that appears and press Enter
from getpass import getpass
from huggingface_hub import login, HfApi
login(token=getpass('Hugging Face token: ').strip())
print('Logged in as', HfApi().whoami()['name'])"""),
        code("""api_hf = HfApi()
user = api_hf.whoami()['name']
for folder, space in [('/content/deploy/space_web', 'real-or-ai'), ('/content/deploy/space_api', 'real-or-ai-api')]:
    repo = f'{user}/{space}'
    api_hf.create_repo(repo, repo_type='space', space_sdk='docker', exist_ok=True)
    print('uploading', folder, '->', repo, '(the 1.2 GB model takes ~5-10 min)')
    api_hf.upload_folder(folder_path=folder, repo_id=repo, repo_type='space',
                         commit_message='Deploy Real-or-AI detector')
    print('done: https://huggingface.co/spaces/' + repo)"""),
        md("""## 3. Call the deployed API (works from anywhere)
```bash
curl -X POST "https://<user>-real-or-ai-api.hf.space/predict" -F "file=@photo.jpg;type=image/jpeg"
```
Interactive documentation: `https://<user>-real-or-ai-api.hf.space/docs`"""),
    ],

    # ------------------------------------------------------------------ 05
    "05_free_deployment.ipynb": [
        md("""# Real or AI? — 05 Free deployment (no paid plan needed)
Hugging Face now charges for Docker/Gradio *Spaces*, so we deploy for free like this:

| Part | Where | Cost |
|---|---|---|
| Trained models (1.2 GB CLIP + EfficientNet) | Hugging Face **model** repo | free |
| Web app | **Streamlit Community Cloud** (from GitHub) | free, permanent link |
| REST API (live demo) | this notebook + a public Cloudflare tunnel | free, link works while this notebook runs |
| REST API (any machine) | `Dockerfile` / `docker compose up` in the project | free |

Runtime: **CPU** is enough."""),
        code(SETUP),
        md("## 1. Use the latest code (copies the update folder into the project)"),
        code("""!cp -r $PROJECT/_update_v3/src/. $PROJECT/src/
!cp -r $PROJECT/_update_v3/app/. $PROJECT/app/
!ls $PROJECT/src $PROJECT/app"""),
        md("## 2. Upload the trained models to a free Hugging Face model repo"),
        code("""# paste your Hugging Face WRITE token in the box that appears and press Enter
from getpass import getpass
from huggingface_hub import login, HfApi
login(token=getpass('Hugging Face token: ').strip())
api_hf = HfApi()
user = api_hf.whoami()['name']
print('Logged in as', user)"""),
        code("""import glob, os
repo = f'{user}/real-or-ai-models'
api_hf.create_repo(repo, repo_type='model', exist_ok=True)   # public, so the web app can download it
for f in sorted(glob.glob(f'{PROJECT}/models/*.pt')):
    print('uploading', os.path.basename(f), f'{os.path.getsize(f)/1e6:.0f} MB ...')
    api_hf.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=repo, repo_type='model')
print('Models are at https://huggingface.co/' + repo)
if user != 'rayyanch':
    print('NOTE: your username is not rayyanch -> in Streamlit Cloud add the secret  MODEL_REPO = "' + repo + '"')"""),
        md("""## 3. Web app on Streamlit Community Cloud
Done outside this notebook (see PROJECT_PLAN.md, "Free deployment"):
1. Put the project code on GitHub (no data / models needed).
2. share.streamlit.io → *Create app* → repository → main file `app/streamlit_app.py` →
   *Advanced settings* → **Python 3.12** → *Deploy*.
3. The first start downloads the models from the repo above (~2 min)."""),
        md("""## 4. Live REST API with a public link
Starts the FastAPI service here and opens a free Cloudflare tunnel. The link works while this
notebook is running — use it for the demo / screenshots of `/docs`."""),
        code("""import subprocess, time, re, os
os.environ['MODEL_DIR'] = f'{PROJECT}/models'
api = subprocess.Popen(['python', '-m', 'uvicorn', 'app.api:app', '--host', '0.0.0.0', '--port', '8000'],
                       cwd=PROJECT, stdout=open('/content/api.log', 'w'), stderr=subprocess.STDOUT)
if not os.path.exists('/content/cloudflared'):
    import urllib.request
    urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/'
                               'cloudflared-linux-amd64', '/content/cloudflared')
    os.chmod('/content/cloudflared', 0o755)
tunnel = subprocess.Popen(['/content/cloudflared', 'tunnel', '--url', 'http://localhost:8000', '--no-autoupdate'],
                          stdout=open('/content/tunnel.log', 'w'), stderr=subprocess.STDOUT)
url = None
for _ in range(60):
    time.sleep(2)
    m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', open('/content/tunnel.log').read())
    if m:
        url = m.group(0); break
print('API base URL :', url)
print('Swagger docs :', f'{url}/docs')
print('Health check :', f'{url}/health')"""),
        code("""# wait until the models are loaded, then call the public API like any client would
import requests, glob
for _ in range(60):
    try:
        if requests.get(f'{url}/health', timeout=10).json()['status'] == 'ok': break
    except Exception: pass
    time.sleep(5)
print(requests.get(f'{url}/health').json())
sample = (glob.glob('/content/data/tiny_genimage/**/*.png', recursive=True) +
          glob.glob(f'{PROJECT}/outputs/eda/*.png'))[:1]
r = requests.post(f'{url}/predict?explain=false', files={'file': ('img.png', open(sample[0], 'rb'), 'image/png')})
body = r.json(); body.pop('heatmap_png_base64', None); body"""),
        md("When finished: `Runtime > Disconnect and delete runtime` (the API link stops working)."),
    ],
}


def main():
    NB_DIR.mkdir(exist_ok=True)
    for old in NB_DIR.glob("*.ipynb"):
        if old.name not in NOTEBOOKS:
            old.unlink()
    for name, cells in NOTEBOOKS.items():
        (NB_DIR / name).write_text(json.dumps(nb(cells), indent=1), encoding="utf-8")
        print("wrote", NB_DIR / name)


if __name__ == "__main__":
    main()
