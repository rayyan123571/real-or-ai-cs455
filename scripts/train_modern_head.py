"""
Train the project's "modern" detector head on frozen Community Forensics
features (see scripts/extract_features.py) and evaluate it without leakage.

    python scripts/train_modern_head.py feats.npz --out app/assets/modern_head.json

Splits (decided before looking at any test score):
  train: AIGenImages2026 train split (AI, 19 generators of 2025) + its real
         2025 news photos marked "train" + real web photos not in the eval
         subset + the GenImage fixed-set images whose file index is even
  test:  AIGenImages2026 test split (different images, same generators) +
         its real photos marked "val" + the web-photo eval subset + GenImage
         odd-index images + screenshots
Also reported: leave-one-generator-out (train without generator g, test on g).
Model: on [384-d CLS embedding, original logit], standardised, the best of
six pre-declared heads (logistic regression C in {0.01, 0.03, 0.1}; MLP with
256 hidden units, alpha in {0.01, 0.1, 1.0}) by 5-fold cross-validated
balanced accuracy on the training split only. The test split is not used for
any choice.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def split_of(r, web_eval):
    if r.folder == "aigen2":  # second download: training split images only
        return "train"
    if r.folder == "aigen":
        return "train" if r.split == "train" else "test"  # AI: train/test; real: train/val
    if r.folder == "webreal":
        return "test" if r.file in web_eval else "train"
    if r.folder == "testset":
        return "train" if int(r.file.split("_")[-1].split(".")[0]) % 2 == 0 else "test"
    return "test"  # screenshots


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {"n": int(len(y)), "accuracy": round((tp + tn) / len(y), 4), "precision": round(prec, 4),
           "recall_ai": round(rec, 4), "real_correct": round(tn / (tn + fp), 4) if tn + fp else None,
           "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
           "confusion": [[tn, fp], [fn, tp]]}
    if len(set(y)) > 1:
        out["auc"] = round(float(roc_auc_score(y, p)), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feats", nargs="+", help="one or more .npz files from extract_features.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--web-eval", default="/home/claude/modern/webreal_sub/manifest.csv")
    a = ap.parse_args()

    zs = [np.load(f) for f in a.feats]
    z = {"feats": np.vstack([q["feats"] for q in zs]), "logits": np.concatenate([q["logits"] for q in zs])}
    meta = pd.concat([pd.read_csv(f.replace(".npz", ".csv")) for f in a.feats], ignore_index=True)
    web_eval = set(pd.read_csv(a.web_eval).file)
    meta["part"] = [split_of(r, web_eval) for r in meta.itertuples()]
    X = np.hstack([z["feats"], z["logits"][:, None]])
    y = meta.label.values.astype(int)
    orig = 1 / (1 + np.exp(-z["logits"]))
    tr, te = (meta.part == "train").values, (meta.part == "test").values

    def make(kind, v):
        if kind == "lr":
            return make_pipeline(StandardScaler(), LogisticRegression(C=v, max_iter=5000, class_weight="balanced"))
        return make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=v, max_iter=300, early_stopping=True,
                                                             random_state=0))

    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = {}
    for kind, v in [("lr", 0.01), ("lr", 0.03), ("lr", 0.1), ("mlp", 0.01), ("mlp", 0.1), ("mlp", 1.0)]:
        scores[(kind, v)] = cross_val_score(make(kind, v), X[tr], y[tr], cv=cv, scoring="balanced_accuracy").mean()
        print(f"{kind} {v}: CV balanced accuracy {scores[(kind, v)]:.4f}", flush=True)
    kind, C = max(scores, key=scores.get)
    clf = make(kind, C)
    clf.fit(X[tr], y[tr])
    p = clf.predict_proba(X)[:, 1]

    def group(m):
        out = {}
        for name, mask in [("all test", te),
                           ("AI 2025 test split", te & (meta.folder == "aigen").values & (y == 1)),
                           ("Real photos 2025", te & (meta.folder == "aigen").values & (y == 0)),
                           ("Real web 2010-19", te & (meta.folder == "webreal").values),
                           ("GenImage (odd half)", te & (meta.folder == "testset").values),
                           ("Screenshots", te & (meta.folder == "shots_folder").values)]:
            out[name] = metrics(y[mask], m[mask])
        return out

    report = {"head": kind, "C": C, "cv_scores": {f"{k} {v}": round(s_, 4) for (k, v), s_ in scores.items()},
              "train_n": int(tr.sum()), "test_n": int(te.sum()),
              "modern_head": group(p), "community_forensics_original": group(orig)}
    ai_te = te & (y == 1) & (meta.folder == "aigen").values
    report["per_generator_test"] = {
        g: {"modern_head": round(float((p[ai_te & (meta.generator == g).values] >= .5).mean()), 3),
            "original": round(float((orig[ai_te & (meta.generator == g).values] >= .5).mean()), 3)}
        for g in sorted(meta.generator[ai_te].unique())}

    # leave-one-generator-out: the generator is never seen in training
    logo = {}
    for g in sorted(meta.generator[(meta.folder == "aigen") & (y == 1)].unique()):
        trg = tr & ~((meta.generator == g).values & (y == 1))
        tst = te & (meta.generator == g).values & (y == 1)
        if tst.sum() == 0:
            continue
        c2 = make(kind, C)
        c2.fit(X[trg], y[trg])
        logo[g] = round(float((c2.predict_proba(X[tst])[:, 1] >= .5).mean()), 3)
    report["leave_one_generator_out_recall"] = logo
    report["leave_one_generator_out_mean"] = round(float(np.mean(list(logo.values()))), 4)

    sc = clf.named_steps["standardscaler"]
    head = {"description": "Real-or-AI modern head on frozen Community Forensics ViT-S/16 features [384-d CLS "
                           "embedding, original logit], trained on AIGenImages2026 train split + real photos "
                           "(see scripts/train_modern_head.py).",
            "type": kind, "param": C, "feature_dim": int(X.shape[1]), "mean": sc.mean_.tolist(),
            "scale": sc.scale_.tolist()}
    if kind == "lr":
        lr = clf.named_steps["logisticregression"]
        head["layers"] = [{"weight": lr.coef_.tolist(), "bias": lr.intercept_.tolist()}]
    else:
        mlp = clf.named_steps["mlpclassifier"]
        head["layers"] = [{"weight": W.T.tolist(), "bias": b.tolist()} for W, b in zip(mlp.coefs_, mlp.intercepts_)]
    Path(a.out).write_text(json.dumps(head))
    Path(a.report or a.out.replace(".json", "_report.json")).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
