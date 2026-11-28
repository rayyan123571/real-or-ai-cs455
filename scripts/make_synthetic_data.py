"""
Generate a tiny *toy* dataset that mimics the structure of GenImage, so the
whole pipeline (data -> training -> evaluation -> app) can be tested in a
few minutes without downloading anything. NOT for reported results.

  real  : smooth random textures, JPEG, mixed sizes        (like ImageNet)
  AI    : textures built by 2x/4x nearest up-sampling (leaves a periodic
          artifact like real generators do), PNG, fixed size per "generator"

    python scripts/make_synthetic_data.py --out data/synthetic --n 120
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.data_prep import add_image_info  # noqa: E402

FAKE_GENS = {"SD14": (256, 4), "BigGAN": (128, 2), "ADM": (256, 2), "Midjourney": (320, 8)}


def real_image(rng):
    w, h = rng.randint(180, 400), rng.randint(180, 400)
    base = rng.rand(h // 8 + 1, w // 8 + 1, 3)
    img = Image.fromarray((base * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(1.5))
    arr = np.asarray(img).astype(np.float32) + rng.normal(0, 6, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def fake_image(rng, size, up):
    small = rng.rand(size // up, size // up, 3)
    arr = np.kron(small, np.ones((up, up, 1)))  # nearest up-sampling artifact
    img = Image.fromarray((arr * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    return img


def main():
    import pandas as pd

    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n", type=int, default=120, help="images per generator (and real photos x len(gens))")
    a = p.parse_args()
    rng = np.random.RandomState(0)
    out = Path(a.out)
    rows = []
    for i in range(a.n * len(FAKE_GENS)):
        fp = out / "Real" / f"real_{i:05d}.jpg"
        fp.parent.mkdir(parents=True, exist_ok=True)
        real_image(rng).save(fp, quality=int(rng.randint(85, 98)))
        rows.append({"filepath": str(fp), "label": config.REAL, "generator": "Real",
                     "source": "synthetic", "orig_split": "train"})
    for gen, (size, up) in FAKE_GENS.items():
        for i in range(a.n):
            fp = out / gen / f"{gen}_{i:05d}.png"
            fp.parent.mkdir(parents=True, exist_ok=True)
            fake_image(rng, size, up).save(fp)
            rows.append({"filepath": str(fp), "label": config.AI, "generator": gen,
                         "source": "synthetic", "orig_split": "train"})
    df = add_image_info(pd.DataFrame(rows))
    df.to_csv(out / "manifest.csv", index=False)
    print(f"{len(df)} toy images -> {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
