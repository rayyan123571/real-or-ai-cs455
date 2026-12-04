"""
Project-wide constants and default settings.

Label convention used everywhere in this project:
    0 = REAL (camera photo)
    1 = AI   (AI-generated / synthetic)
"""

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------------------- labels
CLASS_NAMES = ["Real", "AI-generated"]
REAL, AI = 0, 1

# GenImage generators (names as used in Tiny-GenImage / our manifests).
# "Real" is used as the generator name of real photos.
GENERATORS = ["ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]

# Native output size of each GenImage generator (from the GenImage paper /
# "Fake or JPEG?" analysis). Real ImageNet photos are JPEGs of mixed sizes.
GENERATOR_NATIVE_SIZE = {
    "BigGAN": 128,
    "ADM": 256,
    "GLIDE": 256,
    "VQDM": 256,
    "SD14": 512,
    "SD15": 512,
    "Wukong": 512,
    "Midjourney": 1024,
}

# Official GenImage protocol: train on SD v1.4, test on all generators.
DEFAULT_TRAIN_GENERATORS = ["SD14"]
# Alternative protocol: mix a GAN + two diffusion models for training,
# keep the other five generators completely unseen.
MIXED_TRAIN_GENERATORS = ["SD14", "BigGAN", "ADM"]

# ---------------------------------------------------------------- images
IMG_SIZE = 224
RESIZE_SIZE = 256  # shorter side is resized to this before cropping
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# ImageNet photos are mostly JPEG quality ~96; used by the bias fix to
# compress AI images the same way (see "Fake or JPEG?", arXiv 2403.17608).
REAL_JPEG_QUALITY = 96

# ---------------------------------------------------------------- training
SEED = 42

DEFAULT_TRAIN_CONFIG = {
    "model": "resnet50",
    "pretrained": True,
    "img_size": IMG_SIZE,
    "epochs": 10,
    "batch_size": 64,
    "optimizer": "adamw",       # sgd | adam | adamw
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "momentum": 0.9,            # only for sgd
    "scheduler": "cosine",      # cosine | step | plateau | none
    "warmup_epochs": 1,
    "dropout": 0.2,
    "use_bn": True,             # only affects the custom CNN
    "label_smoothing": 0.0,
    "augment": "strong",        # none | basic | strong
    "bias_fix": True,           # JPEG + size alignment between classes
    "amp": True,                # mixed precision on GPU
    "early_stopping_patience": 4,
    "num_workers": min(8, os.cpu_count() or 2),  # Colab: 2 (standard) to 8 (high-RAM)
    "freeze_backbone": False,   # True = linear probe on top of a frozen backbone
    "seed": SEED,
}

# Robustness test levels (Phase 2 evaluation)
ROBUSTNESS_LEVELS = {
    "jpeg": [100, 90, 75, 60, 50, 30],
    "downscale": [1.0, 0.75, 0.5, 0.25],
    "blur": [0.0, 1.0, 2.0, 3.0],
    "noise": [0.0, 0.02, 0.05, 0.1],
}

# Probability calibration (Platt scaling: p' = sigmoid(a * logit(p) + b)) for
# shipped checkpoints, fitted on held-out images of the TRAINING generators
# only (real photos + SD 1.5 / BigGAN / ADM), so the unseen generators stay
# untouched. The raw CLIP probe squeezes its outputs into ~0.2-0.8; this
# spreads them without changing which side of the threshold most images fall.
# The exact deployed checkpoints: Hugging Face repo commit and SHA-256 of each
# file. download_models() refuses anything that doesn't match, so a changed or
# corrupted upload can never silently replace the evaluated model.
MODEL_REPO_REVISION = "38521cf61d2da557c89f9661b640990b9f48cfeb"
MODEL_SHA256 = {
    "clip_vitl14.pt": "f252e105b89eedce7830feeaa5d152f777c25e15672ff8f06b032ae1c74d56c8",
    "efficientnet_b0.pt": "c00ae807f9b2496a17a710f290951219abe7580718d86d43231f2b4f1ac518c3",
}

# Detectors published by other authors, used unchanged as an extra model.
# Community Forensics (Park & Owens, CVPR 2025, MIT licence): ViT-S/16 at 384 px
# trained on 2.7M images from 4,803 generators. Preprocessing as in the authors'
# eval code: resize 440, centre-crop 384, ImageNet mean/std, sigmoid = P(fake).
EXTRA_MODELS = {
    "commfor_vits384.pt": {
        "repo": "OwensLab/commfor-model-384",
        "revision": "6076002bf0d9dd37537f965ee2f06f826c333b61",
        "file": "model.safetensors",
        "sha256": "b89f36275f3bf5e2b040eee36597a8f19db051bff9a473a9cf7b2466284fb387",
        "arch": "commfor_vit",
        "config": {"img_size": 384, "resize_size": 440, "commfor_size": 384, "input_jpeg_normalize": False,
                   "source": "Community Forensics (Park & Owens, CVPR 2025), OwensLab/commfor-model-384",
                   "trained_on": ["Community Forensics: 4,803 generators"]},
    },
}

# Model the app uses unless the visitor picks another one (env DEFAULT_MODEL overrides).
DEFAULT_MODEL = "realorai_modern"

# The project's own 2025-generator head on top of Community Forensics
# (trained by scripts/train_modern_head.py; small JSON kept in the repo).
MODERN_HEAD = {
    "file": "realorai_modern.pt",
    "base": "commfor_vits384.pt",
    "head_json": str(Path(__file__).resolve().parent / "assets" / "modern_head.json"),
    "sha256": "b74db7675006d6d47e61515e05e9c260838ff82a5319fd1bfb14b1087526a66b",
    "config": {"source": "Real-or-AI modern head on Community Forensics ViT-S/16",
               "trained_on": ["AIGenImages2026 train split (19 generators, 2025)", "real photos 2010-2025"]},
}

CALIBRATION = {
    "clip_vitl14": (3.713, 0.379),
}
