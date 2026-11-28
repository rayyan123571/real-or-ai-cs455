# Project Plan — Real ya AI? (Team ke liye)

Code poora likha hua aur test kiya hua hai. Ab sirf **Colab par chalana** hai, results lene hain,
aur unhe reports mein dalna hai.

## Phase-wise kaam

| Phase | Kya hai | Kahan | Status |
|---|---|---|---|
| A. Data pipeline | download, EDA, bias test + fix, splits, augmentation | `src/data_prep.py`, `src/transforms.py`, `src/dataset.py`, notebook 01 | code ready ✅ |
| B. Models + training | 7 models (M1–M6), training engine, experiments, Optuna | `src/models.py`, `src/train.py`, `src/experiments.py`, `src/tune.py`, notebook 02 | code ready ✅ |
| C. Evaluation | metrics, per-generator, robustness, Grad-CAM, comparison | `src/evaluate.py`, `src/gradcam.py`, notebook 03 | code ready ✅ |
| D. API + App | FastAPI, Streamlit, C2PA check, Docker, HF Spaces | `app/`, `deploy/`, notebook 04 | code ready ✅ |
| E. Tests | 20 automatic tests | `tests/` | sab pass ✅ |

## Chalane ka tareeqa (step by step)

1. Ye poora folder Google Drive mein upload karo: `MyDrive/RealOrAI-CS455`
   (drive.google.com → New → Folder upload).
2. Drive mein `notebooks/01_data_and_eda.ipynb` par right-click → Open with → Google Colaboratory.
3. **Runtime → Run all.** Pehli dafa dataset download hoga (~10 min). Figures `outputs/eda/` mein.
   → Ye **Phase 1 report** ke EDA / preprocessing section ka material hai.
4. `02_training.ipynb` → Runtime type **GPU** → Run all (ya model-wise cells). ~3–5 ghante total
   (sab models + sab experiments). Disconnect ho to dobara chalao, jo runs ho chuke wo `outputs/runs/` mein save hain.
5. `03_evaluation.ipynb` → sab results, graphs, Grad-CAM, comparison table.
6. `04_deployment.ipynb` → Hugging Face token se app live.

## Team division (3 members)

| Member | Phase 1 (7 Dec) | Phase 2 (21 Dec) |
|---|---|---|
| A — Data | notebook 01 chalana, EDA figures, bias test, own test set (150 real phone photos + 150 naye AI images) | robustness results, own test set evaluation |
| B — Models | literature review (README references), model choices likhna | notebook 02 + 03 chalana, results tables |
| C — App/Report | proposal draft, objectives | notebook 04, app screenshots, API testing evidence, final report |

## Report ke liye kahan kya milega

| Report section | File |
|---|---|
| Dataset + EDA | `outputs/eda/*.png`, `outputs/eda/eda_summary.json` |
| Bias finding | `eda_summary.json → bias_report`, `06_bias_fix_examples.png`, `outputs/experiments/bias_fix/` |
| Training curves | `outputs/runs/<model>/curves.png` |
| Experiments | `outputs/experiments/<suite>/results.csv/.png` |
| Hyperparameter tuning | `outputs/tuning/efficientnet_b0/` |
| Model comparison | `outputs/eval/_comparison/comparison.csv/.png` |
| Per-generator | `outputs/eval/<model>/per_generator.csv/.png` |
| Robustness | `outputs/eval/<model>/robustness.png` |
| Explainability | `outputs/eval/<model>/gradcam_*.png` |

## Note

`tests/` aur `scripts/make_synthetic_data.py` sirf code check karne ke liye toy data banate hain —
un ke numbers report mein **kabhi** na daalein. Asli numbers Colab par asli dataset se aayenge.

## Free deployment (Hugging Face Spaces ab paid hain)

| Hissa | Kahan | Kharcha |
|---|---|---|
| Trained models | Hugging Face **model** repo (`<username>/real-or-ai-models`) | free |
| Web app | **Streamlit Community Cloud** (GitHub se) | free, permanent link |
| REST API (live demo) | notebook 05 + Cloudflare tunnel | free, jab tak notebook chal rahi hai |
| REST API (kisi bhi machine par) | `docker compose up` | free |

Steps:
1. `notebooks/05_free_deployment.ipynb` (CPU) → section 1 + 2 chalayein → models Hugging Face par upload.
2. GitHub par naya **public** repo `real-or-ai-cs455` banayein → is folder ki saari files upload karein
   (data / outputs / models / `_to_delete` ki zaroorat nahi).
3. share.streamlit.io → **Continue with GitHub** → **Create app** → repo `real-or-ai-cs455`,
   branch `main`, main file `app/streamlit_app.py` → **Advanced settings → Python 3.12** → **Deploy**.
4. API demo: notebook 05 section 4 → public link + `/docs`.
