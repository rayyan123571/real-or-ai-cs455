"""
Extract frozen Community Forensics ViT-S/16 features (384-d CLS embedding
before the classifier) plus the original logit, for training our modern
head. Uses the app's own loading and preprocessing.

    python scripts/extract_features.py --models models --out feats.npz data/modern/aigen data/modern/webreal ...
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="commfor_vits384")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from src.inference import ImageRejected, Predictor, load_image
    from src.transforms import build_eval_transform

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    pred = Predictor(a.models)
    _, model, meta = pred._get(a.model)
    tf = build_eval_transform(meta["img_size"], model.norm_mean, model.norm_std, meta.get("resize"))
    feats, logits, rows, t0 = [], [], [], time.time()
    for folder in a.folders:
        man = pd.read_csv(Path(folder) / "manifest.csv")
        part = os.environ.get("PART")  # e.g. "0/2": every second row, for parallel workers
        if part:
            i, n = map(int, part.split("/"))
            man = man.iloc[i::n]
        for _, r in man.iterrows():
            try:
                img = pred._input(load_image((Path(folder) / r.file).read_bytes()), meta)
            except ImageRejected:
                continue
            with torch.no_grad():
                x = tf(img).unsqueeze(0)
                f = model.vit.forward_head(model.vit.forward_features(x), pre_logits=True)
                z = model.vit.head(f)
            feats.append(f[0].numpy().astype(np.float32))
            logits.append(float(z[0, 0]))
            rows.append({**r.to_dict(), "folder": Path(folder).name})
            if len(rows) % 200 == 0:
                print(len(rows), f"{time.time() - t0:.0f}s", flush=True)
    meta_df = pd.DataFrame(rows)
    np.savez_compressed(a.out, feats=np.stack(feats), logits=np.array(logits))
    meta_df.to_csv(a.out.replace(".npz", ".csv"), index=False)
    print("saved", a.out, len(rows))


if __name__ == "__main__":
    main()
