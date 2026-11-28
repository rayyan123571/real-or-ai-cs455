"""
Run the deployed inference pipeline on a fixed test set and record every
prediction, so two versions of the code can be compared image by image.

    python scripts/check_predictions.py --code . --models models \
        --images data/fixed_testset --out outputs/predictions_new.csv

--code points at the project root whose src/ should be used (e.g. a git
worktree of an older commit), which makes before/after comparisons exact.
The manifest (images/manifest.csv) needs: file, label (0 real / 1 AI),
generator, set, colab_prob_ai (score from the original Colab evaluation).
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=".")
    ap.add_argument("--models", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="clip_vitl14")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    sys.path.insert(0, str(Path(a.code).resolve()))
    import torch
    from src import inference

    torch.set_num_threads(4)
    pred = inference.Predictor(a.models)
    man = pd.read_csv(Path(a.images) / "manifest.csv")
    if a.limit:
        man = man.head(a.limit)
    rows, t0 = [], time.time()
    for i, r in man.iterrows():
        data = (Path(a.images) / r.file).read_bytes()
        out = pred.predict(data, a.model, provenance=False)
        raw = out.get("prob_ai_raw")
        if raw is None:  # older code: recompute the uncalibrated score the same way
            img = inference.load_image(data)
            _, model, meta = pred._get(a.model)
            tf = inference.build_eval_transform(meta["img_size"], model.norm_mean, model.norm_std)
            with torch.no_grad():
                x = tf(inference.to_model_input(img)).unsqueeze(0)
                raw = float(torch.softmax(model(x).float(), 1)[0, 1])
        rows.append({**r.to_dict(), "prob_ai": out["prob_ai"], "prob_ai_raw": raw, "label_app": out["label"]})
        if i % 50 == 0:
            print(f"{i + 1}/{len(man)}  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
