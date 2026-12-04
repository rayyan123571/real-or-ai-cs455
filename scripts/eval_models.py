"""
Score every available model on one or more image folders through the exact
app pipeline (load_image -> model-specific input step -> model -> calibration).

    python scripts/eval_models.py --models models --out outputs/modern_scores.csv \
        data/modern/aigen data/modern/webreal

Each folder needs manifest.csv with columns: file, label (0 real / 1 AI),
generator (and optionally split). Images the app would reject are recorded
with status "rejected" instead of a score.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", help="model names to score (default: all)")
    ap.add_argument("--code", default=str(Path(__file__).resolve().parents[1]))
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import torch
    from src.inference import ImageRejected, Predictor, load_image

    import os
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    pred = Predictor(a.models, max_loaded=3)
    names = a.only or pred.available
    rows, t0 = [], time.time()
    for folder in a.folders:
        man = pd.read_csv(Path(folder) / "manifest.csv")
        for i, r in man.iterrows():
            row = {**r.to_dict(), "folder": Path(folder).name}
            data = (Path(folder) / r.file).read_bytes()
            try:
                img = load_image(data)
                row["status"] = "ok"
                row["format"], row["width"], row["height"] = img.format, *img.size
                for n in names:
                    raw = pred.raw_prob_ai(img, n)
                    row[f"{n}_raw"], row[f"{n}"] = raw, pred.calibrate(raw, n)
            except ImageRejected as e:
                row["status"] = f"rejected: {e}"
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"{len(rows)} images, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("saved", a.out, len(rows))


if __name__ == "__main__":
    main()
