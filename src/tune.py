"""
Hyperparameter tuning with Optuna (TPE sampler + median pruning).

    python -m src.tune --manifest outputs/runs/x/split.csv --model efficientnet_b0 \
        --trials 20 --epochs 4

Searches: learning rate, weight decay, dropout, optimizer, batch size,
augmentation level, label smoothing. Objective = best validation ROC-AUC.
Bad trials are stopped early (pruned) after a couple of epochs.

Writes outputs/tuning/<model>/: trials.csv, best_params.json,
optimization_history.png, param_importances.png
"""

import argparse
from pathlib import Path

from .train import train
from .utils import save_json


def tune(manifest, model="efficientnet_b0", n_trials=20, epochs=4, out_root="outputs/tuning",
         seed=42, num_workers=2, extra_cfg=None):
    import optuna

    out = Path(out_root) / model
    out.mkdir(parents=True, exist_ok=True)

    def objective(trial):
        cfg = {
            "model": model,
            "epochs": epochs,
            "lr": trial.suggest_float("lr", 1e-5, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "optimizer": trial.suggest_categorical("optimizer", ["sgd", "adam", "adamw"]),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
            "augment": trial.suggest_categorical("augment", ["basic", "strong"]),
            "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.15),
            "early_stopping_patience": epochs,
            "num_workers": num_workers,
            "seed": seed,
            **(extra_cfg or {}),
        }
        if cfg["optimizer"] == "sgd":  # SGD needs a larger step size
            cfg["lr"] = min(cfg["lr"] * 30, 0.1)

        def report(epoch, val):
            trial.report(val["auc"], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        s = train(cfg, manifest, out_dir=out / "trials", run_name=f"trial_{trial.number:03d}",
                  on_epoch_end=report, verbose=False)
        trial.set_user_attr("val_acc", s["best_val_acc"])
        print(f"trial {trial.number}: val AUC {s['best_val_auc']:.4f} | {trial.params}")
        return s["best_val_auc"]

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1))
    study.optimize(objective, n_trials=n_trials, gc_after_trial=True)

    study.trials_dataframe().to_csv(out / "trials.csv", index=False)
    best = {"best_val_auc": study.best_value, "params": study.best_params,
            "n_trials": len(study.trials),
            "n_pruned": sum(t.state.name == "PRUNED" for t in study.trials)}
    save_json(best, out / "best_params.json")
    print("Best:", best)

    try:
        import warnings

        import matplotlib
        matplotlib.use("Agg")
        warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
        import matplotlib.pyplot as plt
        from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances

        plot_optimization_history(study)
        plt.tight_layout()
        plt.savefig(out / "optimization_history.png", dpi=130)
        plt.close("all")
        completed = [t for t in study.trials if t.state.name == "COMPLETE"]
        if len(completed) >= 3:
            plot_param_importances(study)
            plt.tight_layout()
            plt.savefig(out / "param_importances.png", dpi=130)
            plt.close("all")
    except Exception as e:  # plots are a bonus, never fail the run for them
        print("Could not draw Optuna plots:", e)
    finally:
        try:
            import matplotlib.pyplot as plt
            plt.style.use("default")  # optuna switches to ggplot globally; undo it
        except Exception:
            pass
    return study


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--model", default="efficientnet_b0")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--out", default="outputs/tuning")
    p.add_argument("--img-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=2)
    a = p.parse_args()
    extra = {"img_size": a.img_size} if a.img_size else {}
    tune(a.manifest, a.model, a.trials, a.epochs, a.out, num_workers=a.num_workers, extra_cfg=extra)


if __name__ == "__main__":
    main()
