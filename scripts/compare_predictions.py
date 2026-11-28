"""
Compare prediction files written by scripts/check_predictions.py and print
metrics for the fixed test set.

    python scripts/compare_predictions.py outputs/v1_fp16.csv outputs/new_fp16.csv [outputs/new_fp32.csv]

Reports, for every file: accuracy / precision / recall / F1 / confusion matrix
of the raw model at threshold 0.5 (the definition used in the Colab
evaluation), agreement with the Colab scores, and the app's 3-way decision
(real <= 0.35 < uncertain < 0.65 <= AI on the calibrated probability).
"""

import json
import sys

import numpy as np
import pandas as pd


def binary(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(y), "accuracy": round((tp + tn) / len(y), 4), "precision": round(prec, 4),
            "recall_ai": round(rec, 4), "specificity_real": round(tn / (tn + fp), 4) if tn + fp else None,
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "confusion [[TN, FP], [FN, TP]]": [[tn, fp], [fn, tp]]}


def app_decisions(df):
    lab = df.label_app
    covered = lab != "Uncertain"
    correct = ((lab == "AI-generated") & (df.label == 1)) | ((lab == "Real") & (df.label == 0))
    return {"answered (not uncertain)": round(covered.mean(), 4),
            "accuracy when answered": round(correct[covered].mean(), 4),
            "uncertain": int((~covered).sum()), "wrong but confident": int((covered & ~correct).sum())}


def report(path):
    df = pd.read_csv(path)
    out = {"file": path}
    for name, part in [("all", df), ("seen generators (test_in)", df[df.set == "test_in"]),
                       ("unseen generators (test_cross)", df[df.set == "test_cross"])]:
        out[name] = {"raw model @0.5": binary(part.label.values, part.prob_ai_raw.values),
                     "colab scores @0.5": binary(part.label.values, part.colab_prob_ai.values),
                     "app decision": app_decisions(part)}
    d = (df.prob_ai_raw - df.colab_prob_ai).abs()
    out["vs colab (fp32 GPU)"] = {"max |diff|": round(float(d.max()), 4), "mean |diff|": round(float(d.mean()), 5),
                                  "same 0.5 decision": round(float(((df.prob_ai_raw >= .5) ==
                                                                    (df.colab_prob_ai >= .5)).mean()), 4)}
    out["per generator, raw @0.5 accuracy"] = {g: round(float(((p.prob_ai_raw >= .5).astype(int) == p.label).mean()), 3)
                                               for g, p in df.groupby("generator")}
    return df, out


def main(paths):
    frames = []
    for p in paths:
        df, out = report(p)
        frames.append(df)
        print(json.dumps(out, indent=1))
    base = frames[0]
    for p, df in zip(paths[1:], frames[1:]):
        m = base.merge(df, on="file", suffixes=("_a", "_b"))
        print(f"\n{paths[0]}  vs  {p}  ({len(m)} images)")
        for col in ["prob_ai", "prob_ai_raw"]:
            d = (m[f"{col}_a"] - m[f"{col}_b"]).abs()
            print(f"  {col}: max |diff| {d.max():.6f}, mean {d.mean():.7f}")
        print(f"  identical app labels: {(m.label_app_a == m.label_app_b).mean():.4f}"
              f" ({int((m.label_app_a != m.label_app_b).sum())} differ)")
        print(f"  identical raw 0.5 decisions: {((m.prob_ai_raw_a >= .5) == (m.prob_ai_raw_b >= .5)).mean():.4f}")
    _ = np


if __name__ == "__main__":
    main(sys.argv[1:])
