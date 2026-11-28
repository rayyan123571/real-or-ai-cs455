"""
Evaluation: everything the Phase 2 report needs from a trained checkpoint.

    python -m src.evaluate report --ckpt outputs/runs/resnet50_x/best.pt \
        --manifest outputs/runs/resnet50_x/split.csv --out outputs/eval/resnet50

    # extra test sets (e.g. Chameleon, our own self-made set) as folders with
    # real/ and fake/ (or 0_real/1_fake) sub-folders:
    python -m src.evaluate report ... --extra chameleon=/content/Chameleon own=data/own_test

    # side-by-side comparison of several evaluated models
    python -m src.evaluate compare --reports outputs/eval/* --out outputs/eval/comparison

Produces in --out:
    metrics.json            all numbers below
    predictions.csv         one row per test image (prob, prediction, generator)
    per_generator.csv/.png  accuracy on every generator (seen vs unseen)
    confusion_*.png         confusion matrices
    roc.png                 ROC curves, in-domain vs unseen generators
    robustness.csv/.png     accuracy vs JPEG quality / downscaling / blur / noise
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from . import config
from .checkpoint import load_checkpoint
from .dataset import ManifestDataset
from .transforms import build_eval_transform
from .utils import count_parameters, get_device, model_size_mb, save_json

SPLIT_LABELS = {"test_in": "Seen generator(s)", "test_cross": "Unseen generators"}


# ================================================================ prediction
@torch.no_grad()
def predict_df(model, df: pd.DataFrame, img_size=config.IMG_SIZE, bias_fix=True,
               perturbation=None, batch_size=64, num_workers=2, device=None) -> pd.DataFrame:
    """Run the model over every image of df; returns df + prob_ai + pred."""
    device = device or next(model.parameters()).device
    tf = build_eval_transform(img_size, model.norm_mean, model.norm_std)
    ds = ManifestDataset(df, tf, bias_fix=bias_fix, perturbation=perturbation)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    probs = np.zeros(len(ds), dtype=np.float32)
    for x, _, idx in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device))
        probs[idx.numpy()] = torch.softmax(logits.float(), 1)[:, 1].cpu().numpy()
    out = ds.df.copy()
    out["prob_ai"] = probs
    out["pred"] = (probs >= 0.5).astype(int)
    return out


def compute_metrics(labels, probs, threshold=0.5) -> dict:
    labels = np.asarray(labels)
    probs = np.nan_to_num(np.asarray(probs, dtype=float), nan=0.5, posinf=1.0, neginf=0.0)
    preds = (probs >= threshold).astype(int)
    both = len(np.unique(labels)) > 1
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)) if both else float("nan"),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall_ai": float(recall_score(labels, preds, zero_division=0)),
        "specificity_real": float(cm[0, 0] / cm[0].sum()) if cm[0].sum() else float("nan"),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)) if both else float("nan"),
        "avg_precision": float(average_precision_score(labels, probs)) if both else float("nan"),
        "confusion_matrix": cm.tolist(),
    }


def per_generator_table(preds: pd.DataFrame, train_generators=()) -> pd.DataFrame:
    """
    GenImage-style table. For each generator G:
      ai_acc   = share of G's images flagged as AI (detection rate)
      bal_acc  = (ai_acc + real_acc) / 2, real_acc measured on all test reals
      auc      = ROC-AUC of G's images vs all real test photos
    """
    real = preds[preds.label == config.REAL]
    real_acc = float((real.pred == 0).mean()) if len(real) else float("nan")
    rows = []
    for gen in sorted(preds[preds.label == config.AI].generator.unique()):
        g = preds[(preds.label == config.AI) & (preds.generator == gen)]
        sub = pd.concat([g, real])
        auc = roc_auc_score(sub.label, sub.prob_ai) if len(real) and len(g) else float("nan")
        ai_acc = float((g.pred == 1).mean())
        rows.append({"generator": gen, "seen_in_training": gen in train_generators, "n": len(g),
                     "ai_acc": ai_acc, "real_acc": real_acc, "bal_acc": (ai_acc + real_acc) / 2,
                     "auc": float(auc)})
    tab = pd.DataFrame(rows)
    if len(tab):
        mean = {"generator": "MEAN", "seen_in_training": None, "n": int(tab.n.sum()),
                "ai_acc": tab.ai_acc.mean(), "real_acc": real_acc, "bal_acc": tab.bal_acc.mean(),
                "auc": tab.auc.mean()}
        tab = pd.concat([tab, pd.DataFrame([mean])], ignore_index=True)
    return tab


# ================================================================ plots
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_confusion(cm, path, title):
    import seaborn as sns
    plt = _plt()
    cm = np.asarray(cm)
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    annot = np.array([[f"{cm[i, j]}\n{pct[i, j]:.0%}" for j in range(2)] for i in range(2)])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(curves: dict, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for name, (labels, probs) in curves.items():
        if len(np.unique(labels)) < 2:
            continue
        fpr, tpr, _ = roc_curve(labels, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(labels, probs):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate (real flagged as AI)")
    ax.set_ylabel("True positive rate (AI caught)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_generator(tab: pd.DataFrame, path, title):
    plt = _plt()
    t = tab[tab.generator != "MEAN"].sort_values("bal_acc", ascending=False)
    colors = ["#2b6cb0" if s else "#a0aec0" for s in t.seen_in_training]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(t.generator, t.bal_acc * 100, color=colors)
    ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.axhline(50, ls="--", color="#c53030", lw=1)
    ax.text(len(t) - 0.5, 51, "chance", color="#c53030", fontsize=8, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("balanced accuracy (%)")
    ax.set_title(title + "   (dark = seen in training, grey = unseen)")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_robustness(rob: pd.DataFrame, path, title=""):
    plt = _plt()
    kinds = list(rob.kind.unique())
    names = {"jpeg": "JPEG quality", "downscale": "scale factor", "blur": "blur sigma", "noise": "noise std"}
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.6 * len(kinds), 3.2), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        sub = rob[rob.kind == kind]
        for model_name, s in sub.groupby("model") if "model" in sub else [("", sub)]:
            ax.plot(s.level, s.accuracy * 100, marker="o", label=model_name or None)
        ax.set_xlabel(names.get(kind, kind))
        ax.set_ylim(40, 101)
        ax.axhline(50, ls="--", color="grey", lw=1)
        ax.grid(alpha=0.3)
        if kind == "jpeg":
            ax.invert_xaxis()
    axes[0][0].set_ylabel("accuracy (%)")
    if "model" in rob and rob.model.nunique() > 1:
        axes[0][-1].legend(fontsize=7)
    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ================================================================ robustness / speed
def robustness_eval(model, df, img_size, bias_fix=True, levels=None, max_images=1000,
                    seed=config.SEED, **kw) -> pd.DataFrame:
    """Accuracy of the model when test images are degraded the way social
    media / screenshots / re-uploads degrade them."""
    levels = levels or config.ROBUSTNESS_LEVELS
    if len(df) > max_images:  # keep classes balanced in the subsample
        df = pd.concat([g.sample(min(len(g), max_images // 2), random_state=seed)
                        for _, g in df.groupby("label")])
    rows = []
    for kind, values in levels.items():
        for level in values:
            p = predict_df(model, df, img_size, bias_fix, perturbation=(kind, level), **kw)
            m = compute_metrics(p.label, p.prob_ai)
            rows.append({"kind": kind, "level": level, "accuracy": m["accuracy"], "roc_auc": m["roc_auc"]})
    return pd.DataFrame(rows)


@torch.no_grad()
def efficiency(model, img_size=config.IMG_SIZE, n=30) -> dict:
    device = next(model.parameters()).device
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(3):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {"ms_per_image": (time.perf_counter() - t) / n * 1000, "device": device.type,
            "params_m": count_parameters(model)["total"] / 1e6, "size_mb": model_size_mb(model)}


# ================================================================ full report
def full_report(ckpt_path, manifest, out_dir, extra_sets: dict | None = None,
                robustness=True, max_robust_images=1000, bias_fix=None,
                batch_size=64, num_workers=2) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    model, ckpt = load_checkpoint(ckpt_path, device)
    cfg = ckpt["config"]
    img_size = cfg.get("img_size", config.IMG_SIZE)
    bias_fix = cfg.get("bias_fix", True) if bias_fix is None else bias_fix
    train_gens = cfg.get("train_generators", config.DEFAULT_TRAIN_GENERATORS)
    kw = dict(batch_size=batch_size, num_workers=num_workers, device=device)

    df = pd.read_csv(manifest) if isinstance(manifest, (str, Path)) else manifest
    if "split" in df.columns:
        seen = df[df.split == "train"]
        if len(seen):
            train_gens = sorted(seen[seen.label == config.AI].generator.unique())

    report = {"checkpoint": str(ckpt_path), "model": ckpt["arch"], "config": cfg,
              "train_generators": list(train_gens), "eval_bias_fix": bias_fix, "sets": {}}
    all_preds, curves = [], {}

    sets = {s: df[df.split == s] for s in ("test_in", "test_cross") if "split" in df and (df.split == s).any()}
    for name, path in (extra_sets or {}).items():
        if str(path).endswith(".csv"):
            sets[name] = pd.read_csv(path)
        else:
            from .data_prep import manifest_from_folders
            sets[name] = manifest_from_folders(path, source=name)

    for name, sub in sets.items():
        p = predict_df(model, sub, img_size, bias_fix, **kw)
        p["set"] = name
        all_preds.append(p)
        m = compute_metrics(p.label, p.prob_ai)
        report["sets"][name] = m
        curves[SPLIT_LABELS.get(name, name)] = (p.label.values, p.prob_ai.values)
        plot_confusion(m["confusion_matrix"], out / f"confusion_{name}.png",
                       f"{ckpt['arch']} - {SPLIT_LABELS.get(name, name)}")
        print(f"{name:12s} acc {m['accuracy']:.4f}  auc {m['roc_auc']:.4f}  f1 {m['f1']:.4f}  (n={m['n']})")

    preds = pd.concat(all_preds, ignore_index=True)
    preds.to_csv(out / "predictions.csv", index=False)
    plot_roc(curves, out / "roc.png")

    # per-generator table on the GenImage test sets (seen + unseen)
    gi = preds[preds.set.isin(["test_in", "test_cross"])]
    if len(gi):
        tab = per_generator_table(gi, train_gens)
        tab.to_csv(out / "per_generator.csv", index=False)
        plot_per_generator(tab, out / "per_generator.png", ckpt["arch"])
        report["per_generator"] = tab.to_dict(orient="records")
        print(tab.round(4).to_string(index=False))

    if robustness and len(gi):
        rob = robustness_eval(model, gi, img_size, bias_fix, max_images=max_robust_images, **kw)
        rob["model"] = ckpt["arch"]
        rob.to_csv(out / "robustness.csv", index=False)
        plot_robustness(rob, out / "robustness.png", f"Robustness - {ckpt['arch']}")
        report["robustness"] = rob.to_dict(orient="records")

    report["efficiency"] = efficiency(model, img_size)
    save_json(report, out / "metrics.json")
    print(f"Report written to {out}")
    return report


def compare_reports(report_dirs, out_dir) -> pd.DataFrame:
    """One table + charts comparing several evaluated models."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, robs = [], []
    for d in report_dirs:
        f = Path(d) / "metrics.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        row = {"model": Path(d).name, "arch": r["model"], "report": str(d)}
        for s, m in r["sets"].items():
            row[f"{s}_acc"] = m["accuracy"]
            row[f"{s}_auc"] = m["roc_auc"]
            row[f"{s}_f1"] = m["f1"]
        if "per_generator" in r:
            mean = [x for x in r["per_generator"] if x["generator"] == "MEAN"]
            if mean:
                row["mean_generator_bal_acc"] = mean[0]["bal_acc"]
        row.update({f"eff_{k}": v for k, v in r.get("efficiency", {}).items()})
        rows.append(row)
        if "robustness" in r:
            rb = pd.DataFrame(r["robustness"])
            rb["model"] = Path(d).name
            robs.append(rb)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "comparison.csv", index=False)
    if len(tab) and "test_cross_acc" in tab:
        plt = _plt()
        t = tab.sort_values("test_cross_acc")
        fig, ax = plt.subplots(figsize=(7, 0.5 * len(t) + 1.5))
        y = np.arange(len(t))
        if "test_in_acc" in t:
            ax.barh(y + 0.2, t.test_in_acc * 100, 0.4, label="seen generator", color="#2b6cb0")
        ax.barh(y - 0.2, t.test_cross_acc * 100, 0.4, label="unseen generators", color="#ed8936")
        ax.set_yticks(y, t.model)
        ax.set_xlabel("accuracy (%)")
        ax.axvline(50, ls="--", color="grey", lw=1)
        ax.legend(fontsize=8)
        ax.set_title("Seen vs unseen generator accuracy")
        plt.tight_layout()
        fig.savefig(out / "comparison.png", dpi=150)
        plt.close(fig)
    if robs:
        rob = pd.concat(robs, ignore_index=True)
        plot_robustness(rob, out / "robustness_comparison.png", "Robustness - all models")
    print(tab.round(4).to_string(index=False))
    return tab


# ================================================================ CLI
def main():
    p = argparse.ArgumentParser(description="Evaluate Real-or-AI detectors")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--ckpt", required=True)
    r.add_argument("--manifest", required=True, help="split manifest (e.g. the run's split.csv)")
    r.add_argument("--out", required=True)
    r.add_argument("--extra", nargs="*", default=[], help="name=folder_or_csv")
    r.add_argument("--no-robustness", action="store_true")
    r.add_argument("--max-robust-images", type=int, default=1000)
    r.add_argument("--bias-fix", choices=["auto", "on", "off"], default="auto")
    r.add_argument("--batch-size", type=int, default=64)
    r.add_argument("--num-workers", type=int, default=2)
    c = sub.add_parser("compare")
    c.add_argument("--reports", nargs="+", required=True)
    c.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "report":
        extra = dict(e.split("=", 1) for e in a.extra)
        bf = None if a.bias_fix == "auto" else a.bias_fix == "on"
        full_report(a.ckpt, a.manifest, a.out, extra, not a.no_robustness, a.max_robust_images, bf,
                    a.batch_size, a.num_workers)
    else:
        compare_reports(a.reports, a.out)


if __name__ == "__main__":
    main()
