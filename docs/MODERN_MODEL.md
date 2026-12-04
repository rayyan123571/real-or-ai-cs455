# 2025 detector: evaluation

Date: 4 December 2026. Scripts: `scripts/eval_models.py`, `scripts/extract_features.py`,
`scripts/train_modern_head.py`, `scripts/final_modern_eval.py`. Full numbers: `docs/modern_head_report.json`.

## Why
Tested on images from 19 generators released in 2025 (AIGenImages2026, Pantsios et al., MAD '26) and real
photos, the project's GenImage models failed: the CLIP model was right on 58% of a common test subset and
flagged 45% of real photos as AI; EfficientNet-B0 caught 15% of AI images. Community Forensics (Park & Owens,
CVPR 2025, MIT licence), used as published, rarely flags real photos but caught only 44% of 2025 AI images.

## What we built
The Community Forensics ViT-S/16 backbone (weights unchanged, pinned commit, SHA-256 checked) plus our own
head on its 384-d embedding and original logit. Training data (9,116 images): the AIGenImages2026
train split (AI, 19 generators) and its real photos from news sites and social media, real web photos
(2010-2019, before image generators) and half of our GenImage test set. The head type was chosen among six
pre-declared candidates by 5-fold cross-validation on the training data only: MLP (alpha
0.1). The test split was never used for a choice.

## Results on held-out test images (threshold 0.5)

| Test group | n | Accuracy |
|---|---|---|
| all test | 1525 | 92.1% |
| AI 2025 test split | 559 | 92.1% |
| Real photos 2025 | 400 | 84.8% |
| Real web 2010-19 | 199 | 95.5% |
| GenImage (odd half) | 356 | 98.3% |
| Screenshots | 11 | 100.0% |

Overall: precision 90.1%, recall (AI) 93.6%,
F1 0.918, ROC-AUC 0.978, confusion [[TN, FP], [FN, TP]] =
[[731, 74], [46, 674]].

**Leave-one-generator-out** (head retrained 19 times without one generator, tested on it): average
88.9% of that generator's images caught.

**All four detectors on a common subset** (562 held-out images):

| Model | Accuracy | AI caught | Real recognised |
|---|---|---|---|
| Real or AI? 2025 detector | 92.7% | 93.9% | 90.3% |
| Community Forensics (as published) | 61.6% | 43.5% | 98.4% |
| CLIP ViT-L/14 (our GenImage model) | 58.2% | 59.7% | 55.1% |
| EfficientNet-B0 (our GenImage model) | 38.6% | 14.8% | 87.0% |

**Per generator** (2025 test split, AI images caught):

| Generator | Real or AI? 2025 | Community Forensics as published |
|---|---|---|
| Adobe Firefly | 100% | 53% |
| Seedream 4.5 | 97% | 48% |
| SDXL | 97% | 100% |
| Flux 2 | 100% | 68% |
| Flux 2 Max | 96% | 17% |
| Flux 2 Pro | 94% | 23% |
| Flux Pro 1.1 | 61% | 6% |
| Flux Dev | 96% | 35% |
| Gemini 2.5 Flash | 97% | 48% |
| Gemini 3 Pro | 90% | 16% |
| GPT Image 1.5 | 90% | 6% |
| GPT Image 1 | 100% | 52% |
| HiDream I1 | 97% | 42% |
| Ideogram 3 | 97% | 68% |
| Imagen 4 | 97% | 39% |
| Midjourney v7 | 90% | 58% |
| Reve | 87% | 55% |
| SD 3.5 Medium | 84% | 45% |
| Z-Image Turbo | 87% | 45% |

## Limitations
- Stock-style real photos are the weakest group (84.8% recognised); the app
  reports 35-65% as uncertain and says so next to every result.
- Flux Pro 1.1 is the hardest generator. Generators released after 2025 may be caught less often.
- The 2025 generators in the test split were also in training (different images); the leave-one-generator-out
  figure is the estimate for unseen generators.
