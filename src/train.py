"""
Training engine.

From Python / a notebook:
    from src.train import train
    result = train({"model": "resnet50", "epochs": 8, "lr": 1e-4},
                   manifest="data/tiny_genimage/manifest_split_SD14.csv",
                   out_dir="outputs/runs")

From the command line:
    python -m src.train --manifest data/tiny_genimage/manifest_split_SD14.csv \
        --model resnet50 --epochs 8 --lr 1e-4 --batch-size 64

Each run writes to <out_dir>/<run_name>/:
    best.pt          best checkpoint (highest validation ROC-AUC)
    history.csv      per-epoch loss / accuracy / AUC / learning rate / time
    curves.png       training curves
    summary.json     config + best validation + quick test results
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from . import config
from .checkpoint import model_kwargs, save_checkpoint
from .dataset import build_loaders
from .models import build_model
from .utils import count_parameters, get_device, load_json, save_json, set_seed


# ================================================================ builders
def build_optimizer(model, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    name, lr, wd = cfg["optimizer"].lower(), cfg["lr"], cfg["weight_decay"]
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=cfg.get("momentum", 0.9),
                               weight_decay=wd, nesterov=True)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(f"Unknown optimizer {name}")


def build_scheduler(opt, cfg):
    """Stepped once per epoch."""
    kind, epochs = cfg.get("scheduler", "cosine"), cfg["epochs"]
    warm = cfg.get("warmup_epochs", 0)
    if kind == "cosine":
        def f(e):
            if e < warm:
                return (e + 1) / (warm + 1)
            prog = (e - warm) / max(1, epochs - warm)
            return 0.5 * (1 + math.cos(math.pi * prog))
        return torch.optim.lr_scheduler.LambdaLR(opt, f)
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3), gamma=0.1)
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.3, patience=1)
    return None


class TrainingDiverged(RuntimeError):
    """Loss turned into NaN/inf: the run is recorded as diverged, not crashed."""


# ================================================================ one epoch
def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False):
    """Train (optimizer given) or evaluate (optimizer None) for one pass.
    Returns loss, accuracy, ROC-AUC and the raw AI-probabilities."""
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    probs, labels = [], []
    use_amp = amp and device.type == "cuda"
    with torch.set_grad_enabled(training):
        for x, y, _ in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training and not torch.isfinite(loss):
                raise TrainingDiverged(f"loss became {loss.item()} - learning rate too high?")
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            probs.append(torch.softmax(logits.float(), 1)[:, 1].detach().cpu())
            labels.append(y.cpu())
    probs = np.nan_to_num(torch.cat(probs).numpy(), nan=0.5, posinf=1.0, neginf=0.0)
    labels = torch.cat(labels).numpy()
    acc = float(((probs >= 0.5).astype(int) == labels).mean())
    auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else float("nan")
    return {"loss": total_loss / max(n, 1), "acc": acc, "auc": auc}, probs, labels


# ================================================================ splits
def _ensure_split(manifest, cfg, run_dir):
    """Accept an already split manifest, or split an unsplit one using
    cfg['train_generators'] (cross-generator protocol)."""
    df = pd.read_csv(manifest) if isinstance(manifest, (str, Path)) else manifest
    resplit = ("split" not in df.columns or cfg.get("train_generators") is not None
               or cfg.get("max_train_per_class") is not None)
    if resplit:
        from .data_prep import make_splits

        gens = cfg.get("train_generators") or config.DEFAULT_TRAIN_GENERATORS
        df = make_splits(df.drop(columns=["split"], errors="ignore"), gens, seed=cfg["seed"],
                         max_train_per_class=cfg.get("max_train_per_class"))
    # keep the exact split next to the checkpoint (evaluation reuses it)
    df.to_csv(Path(run_dir) / "split.csv", index=False)
    return df


# ================================================================ main loop
def train(cfg: dict, manifest, out_dir="outputs/runs", run_name: str | None = None,
          on_epoch_end=None, verbose: bool = True, skip_existing: bool = True) -> dict:
    """
    Train one model. `cfg` overrides DEFAULT_TRAIN_CONFIG.
    on_epoch_end(epoch, val_metrics) is called after every epoch (Optuna
    uses it for pruning); it may raise to stop training.
    skip_existing: a run whose folder already has summary.json with the same
    config is not trained again (so a crashed/disconnected notebook resumes).
    """
    cfg = {**config.DEFAULT_TRAIN_CONFIG, **cfg}
    set_seed(cfg["seed"])
    device = get_device()
    run_name = run_name or f"{cfg['model']}_{cfg['optimizer']}_lr{cfg['lr']:g}_bs{cfg['batch_size']}"
    run_dir = Path(out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    done = run_dir / "summary.json"
    if skip_existing and done.exists():
        old = load_json(done)
        if _same_config(old.get("config", {}), cfg):
            if verbose:
                print(f"[{run_name}] already finished - loading saved result (delete the folder to retrain)")
            return old

    model = build_model(cfg["model"], pretrained=cfg["pretrained"], dropout=cfg["dropout"],
                        use_bn=cfg["use_bn"], freeze_backbone=cfg["freeze_backbone"], **model_kwargs(cfg))
    model.to(device)
    manifest = _ensure_split(manifest, cfg, run_dir)
    loaders = build_loaders(manifest, cfg, model.norm_mean, model.norm_std)
    tr_df = manifest[manifest.split == "train"]
    trained_on = sorted(tr_df[tr_df.label == config.AI].generator.unique().tolist())
    if "train" not in loaders or "val" not in loaders:
        raise ValueError("Manifest needs 'train' and 'val' splits")

    params = count_parameters(model)
    if verbose:
        print(f"[{run_name}] device={device} params={params['total']/1e6:.2f}M "
              f"(trainable {params['trainable']/1e6:.2f}M) train={len(loaders['train'].dataset)} "
              f"val={len(loaders['val'].dataset)}")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and device.type == "cuda")

    history, best_score, best_epoch, bad_epochs = [], (-1.0, -1.0, -1e9), -1, 0
    diverged = None
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        try:
            tr, _, _ = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler, cfg["amp"])
        except TrainingDiverged as e:
            diverged = f"epoch {epoch}: {e}"
            if verbose:
                print(f"  DIVERGED at epoch {epoch} ({e}); keeping the best earlier epoch")
            break
        va, _, _ = run_epoch(model, loaders["val"], criterion, device, amp=cfg["amp"])
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(va["auc"])
            else:
                scheduler.step()
        row = {"epoch": epoch, "lr": lr_now,
               "train_loss": tr["loss"], "train_acc": tr["acc"], "train_auc": tr["auc"],
               "val_loss": va["loss"], "val_acc": va["acc"], "val_auc": va["auc"],
               "epoch_time_s": round(time.time() - t0, 1)}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if verbose:
            print(f"  ep {epoch:02d} | train loss {tr['loss']:.4f} acc {tr['acc']:.3f} | "
                  f"val loss {va['loss']:.4f} acc {va['acc']:.3f} auc {va['auc']:.3f} | "
                  f"lr {lr_now:.2e} | {row['epoch_time_s']}s")

        # model selection: highest val AUC, ties broken by accuracy then loss
        auc = va["auc"] if not np.isnan(va["auc"]) else va["acc"]
        score = (round(auc, 4), round(va["acc"], 4), -va["loss"])
        if score > best_score:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            save_checkpoint(run_dir / "best.pt", model, {**cfg, "trained_on": trained_on}, epoch, va)
        else:
            bad_epochs += 1
        if on_epoch_end is not None:
            on_epoch_end(epoch, va)
        if bad_epochs >= cfg["early_stopping_patience"]:
            if verbose:
                print(f"  early stop at epoch {epoch} (best epoch {best_epoch})")
            break

    if history:
        plot_history(pd.DataFrame(history), run_dir / "curves.png", title=run_name)

    # quick test with the best weights (full analysis lives in evaluate.py)
    tests = {}
    if best_epoch > 0:
        state = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        for split in ("test_in", "test_cross"):
            if split in loaders:
                m, _, _ = run_epoch(model, loaders[split], criterion, device, amp=cfg["amp"])
                tests[split] = m

    nan = float("nan")
    best_row = history[best_epoch - 1] if best_epoch > 0 else {"val_auc": nan, "val_acc": nan}
    summary = {
        "run_name": run_name,
        "config": cfg,
        "params_total": params["total"],
        "params_trainable": params["trainable"],
        "epochs_run": len(history),
        "diverged": diverged,
        "best_epoch": best_epoch,
        "best_val_auc": best_row["val_auc"],
        "best_val_acc": best_row["val_acc"],
        "mean_epoch_time_s": float(np.mean([h["epoch_time_s"] for h in history])) if history else nan,
        "test": tests,
        "checkpoint": str(run_dir / "best.pt") if best_epoch > 0 else None,
    }
    save_json(summary, run_dir / "summary.json")
    if verbose and tests:
        print("  test:", {k: {m: round(v, 4) for m, v in d.items()} for k, d in tests.items()})
    return summary


def _same_config(a: dict, b: dict) -> bool:
    """Configs equal on everything that changes the result (worker count does not)."""
    ignore = {"num_workers", "max_eval_images", "trained_on"}
    norm = lambda d: {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items() if k not in ignore}
    return norm(a) == norm(b)


def plot_history(hist: pd.DataFrame, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, key, name in zip(axes, ("loss", "acc", "auc"), ("Loss", "Accuracy", "ROC-AUC")):
        ax.plot(hist.epoch, hist[f"train_{key}"], marker="o", label="train")
        ax.plot(hist.epoch, hist[f"val_{key}"], marker="o", label="validation")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ================================================================ CLI
def _parse():
    p = argparse.ArgumentParser(description="Train a Real-or-AI detector")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", default="outputs/runs")
    p.add_argument("--run-name", default=None)
    d = config.DEFAULT_TRAIN_CONFIG
    p.add_argument("--model", default=d["model"])
    p.add_argument("--epochs", type=int, default=d["epochs"])
    p.add_argument("--batch-size", type=int, default=d["batch_size"])
    p.add_argument("--lr", type=float, default=d["lr"])
    p.add_argument("--optimizer", default=d["optimizer"], choices=["sgd", "adam", "adamw"])
    p.add_argument("--weight-decay", type=float, default=d["weight_decay"])
    p.add_argument("--scheduler", default=d["scheduler"], choices=["cosine", "step", "plateau", "none"])
    p.add_argument("--dropout", type=float, default=d["dropout"])
    p.add_argument("--no-bn", action="store_true", help="custom CNN without batch norm")
    p.add_argument("--augment", default=d["augment"], choices=["none", "basic", "strong"])
    p.add_argument("--no-bias-fix", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--label-smoothing", type=float, default=d["label_smoothing"])
    p.add_argument("--img-size", type=int, default=d["img_size"])
    p.add_argument("--num-workers", type=int, default=d["num_workers"])
    p.add_argument("--patience", type=int, default=d["early_stopping_patience"])
    p.add_argument("--clip-arch", default="ViT-L-14")
    p.add_argument("--seed", type=int, default=d["seed"])
    return p.parse_args()


def main():
    a = _parse()
    cfg = {
        "model": a.model, "epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr,
        "optimizer": a.optimizer, "weight_decay": a.weight_decay, "scheduler": a.scheduler,
        "dropout": a.dropout, "use_bn": not a.no_bn, "augment": a.augment,
        "bias_fix": not a.no_bias_fix, "pretrained": not a.no_pretrained,
        "freeze_backbone": a.freeze_backbone, "label_smoothing": a.label_smoothing,
        "img_size": a.img_size, "num_workers": a.num_workers,
        "early_stopping_patience": a.patience, "clip_arch": a.clip_arch, "seed": a.seed,
    }
    train(cfg, a.manifest, a.out_dir, a.run_name)


if __name__ == "__main__":
    main()
