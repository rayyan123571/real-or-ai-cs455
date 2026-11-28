"""
Experiment suites required by the CS455 Phase 2 guidelines, plus the
project-specific ones. Each suite trains a set of models that differ in ONE
setting and writes a results table + chart.

    python -m src.experiments --suite lr --manifest data/tiny_genimage/manifest.csv --epochs 5
    python -m src.experiments --suite all --manifest ... --epochs 5

Suites
------
  models         M1-M6 architectures (CNN, ResNet-50, EfficientNet, ViT, Swin, CLIP, dual-branch)
  lr             learning rate 1e-2 / 1e-3 / 1e-4 / 1e-5
  optimizer      SGD vs Adam vs AdamW
  batch_size     16 / 32 / 64 / 128
  regularization dropout 0 / 0.3 / 0.5 and weight decay 0 / 1e-3 (custom CNN)
  batchnorm      custom CNN with vs without batch normalisation
  augmentation   none / basic / strong
  bias_fix       with vs without the JPEG/size bias fix (tested on a fair test set)
  generators     train on SD v1.4 only vs SD1.4 + BigGAN + ADM
  scheduler      cosine / step / plateau / none

The "base" setting for every suite is EfficientNet-B0 (fast), except the
CNN-specific suites. Results: outputs/experiments/<suite>/results.csv/.png
"""

import argparse
from pathlib import Path

import pandas as pd

from . import config
from .train import train

BASE = {"model": "efficientnet_b0", "lr": 3e-4, "optimizer": "adamw", "batch_size": 64}
CNN_BASE = {"model": "cnn", "lr": 1e-3, "optimizer": "adamw", "batch_size": 64, "pretrained": False}

SUITES = {
    "models": ("model", [
        {**CNN_BASE},
        {"model": "resnet50", "lr": 1e-4},
        {"model": "efficientnet_b0", "lr": 3e-4},
        {"model": "vit_b16", "lr": 3e-5, "batch_size": 32},
        {"model": "swin_t", "lr": 5e-5, "batch_size": 32},
        {"model": "clip_linear", "lr": 1e-3, "augment": "basic"},
        {"model": "dual_branch", "lr": 3e-4},
    ]),
    "lr": ("lr", [{**BASE, "lr": v} for v in (1e-2, 1e-3, 1e-4, 1e-5)]),
    "optimizer": ("optimizer", [{**BASE, "optimizer": "sgd", "lr": 1e-2},
                                {**BASE, "optimizer": "adam", "lr": 3e-4},
                                {**BASE, "optimizer": "adamw", "lr": 3e-4}]),
    "batch_size": ("batch_size", [{**BASE, "batch_size": v} for v in (16, 32, 64, 128)]),
    "regularization": ("dropout/weight_decay", [
        {**CNN_BASE, "dropout": 0.0, "weight_decay": 1e-4},
        {**CNN_BASE, "dropout": 0.3, "weight_decay": 1e-4},
        {**CNN_BASE, "dropout": 0.5, "weight_decay": 1e-4},
        {**CNN_BASE, "dropout": 0.3, "weight_decay": 0.0},
        {**CNN_BASE, "dropout": 0.3, "weight_decay": 1e-3},
    ]),
    "batchnorm": ("use_bn", [{**CNN_BASE, "use_bn": True}, {**CNN_BASE, "use_bn": False}]),
    "augmentation": ("augment", [{**BASE, "augment": v} for v in ("none", "basic", "strong")]),
    "bias_fix": ("bias_fix", [{**BASE, "bias_fix": True}, {**BASE, "bias_fix": False}]),
    "generators": ("train_generators", [{**BASE, "train_generators": config.DEFAULT_TRAIN_GENERATORS},
                                        {**BASE, "train_generators": config.MIXED_TRAIN_GENERATORS}]),
    "scheduler": ("scheduler", [{**BASE, "scheduler": v} for v in ("cosine", "step", "plateau", "none")]),
}


def _label(cfg, key):
    if key == "dropout/weight_decay":
        return f"do={cfg['dropout']} wd={cfg['weight_decay']}"
    v = cfg.get(key)
    return "+".join(v) if isinstance(v, list) else str(v)


def run_suite(suite: str, manifest, epochs: int = 5, out_root="outputs/experiments",
              overrides: dict | None = None, max_eval_images: int | None = 4000,
              num_workers: int | None = None) -> pd.DataFrame:
    """max_eval_images: quick test on a balanced 4,000-image sample of each test
    split (much faster; the full test sets are used in notebook 03)."""
    from .evaluate import compute_metrics, predict_df
    from .checkpoint import load_checkpoint
    from .utils import get_device

    key, runs = SUITES[suite]
    out = Path(out_root) / suite
    rows = []
    for i, run_cfg in enumerate(runs):
        cfg = {**run_cfg, "epochs": epochs, "max_eval_images": max_eval_images, **(overrides or {})}
        if num_workers is not None:
            cfg["num_workers"] = num_workers
        name = f"{i:02d}_{_label(cfg, key).replace(' ', '_').replace('/', '-')}"
        s = train(cfg, manifest, out_dir=out, run_name=name)
        row = {"suite": suite, "setting": _label(cfg, key), "model": cfg["model"],
               "diverged": bool(s.get("diverged")),
               "best_val_auc": s["best_val_auc"], "best_val_acc": s["best_val_acc"],
               "epochs_run": s["epochs_run"], "sec_per_epoch": s["mean_epoch_time_s"],
               "params_m": s["params_total"] / 1e6}
        for split, m in s["test"].items():
            row[f"{split}_acc"], row[f"{split}_auc"] = m["acc"], m["auc"]

        # fair test: unseen generators WITH the bias fix, whatever the model
        # was trained with -> shows if a model relied on the JPEG shortcut
        if suite == "bias_fix" and s.get("checkpoint"):
            model, ckpt = load_checkpoint(s["checkpoint"], get_device())
            split_df = pd.read_csv(Path(out) / name / "split.csv") if (Path(out) / name / "split.csv").exists() \
                else pd.read_csv(manifest)
            for split in ("test_in", "test_cross"):
                sub = split_df[split_df.split == split]
                if len(sub):
                    if max_eval_images and len(sub) > max_eval_images:
                        sub = pd.concat([g.sample(min(len(g), max_eval_images // 2), random_state=config.SEED)
                                         for _, g in sub.groupby("label")])
                    p = predict_df(model, sub, cfg.get("img_size", config.IMG_SIZE), bias_fix=True,
                                   num_workers=cfg.get("num_workers", 2))
                    m = compute_metrics(p.label, p.prob_ai)
                    row[f"{split}_acc_fair"], row[f"{split}_auc_fair"] = m["accuracy"], m["roc_auc"]
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)

    df = pd.DataFrame(rows)
    plot_suite(df, out / "results.png", f"{suite}: effect of {key}")
    print(df.round(4).to_string(index=False))
    return df


def plot_suite(df, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cols = [c for c in ("best_val_acc", "test_in_acc", "test_cross_acc", "test_cross_acc_fair") if c in df]
    names = {"best_val_acc": "validation", "test_in_acc": "test (seen gen.)",
             "test_cross_acc": "test (unseen gen.)", "test_cross_acc_fair": "unseen, fair test"}
    x = np.arange(len(df))
    w = 0.8 / max(1, len(cols))
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(df)), 3.8))
    for j, c in enumerate(cols):
        ax.bar(x + (j - (len(cols) - 1) / 2) * w, df[c].fillna(0) * 100, w, label=names[c])
    labels = [f"{st}\n(diverged)" if d else st for st, d in zip(df.setting, df.get("diverged", [False] * len(df)))]
    ax.set_xticks(x, labels, rotation=15)
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.axhline(50, ls="--", color="grey", lw=1)
    ax.legend(fontsize=8, ncol=len(cols), loc="upper center", frameon=False)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True, choices=list(SUITES) + ["all"])
    p.add_argument("--manifest", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--out", default="outputs/experiments")
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--max-train-per-class", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--max-eval-images", type=int, default=4000)
    a = p.parse_args()
    overrides = {}
    if a.img_size:
        overrides["img_size"] = a.img_size
    if a.max_train_per_class:
        overrides["max_train_per_class"] = a.max_train_per_class
    suites = list(SUITES) if a.suite == "all" else [a.suite]
    for s in suites:
        run_suite(s, a.manifest, a.epochs, a.out, overrides, a.max_eval_images, a.num_workers)


if __name__ == "__main__":
    main()
