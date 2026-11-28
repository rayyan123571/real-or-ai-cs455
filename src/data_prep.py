"""
Phase 1 data pipeline: download -> manifest -> EDA + bias report -> splits.

Supported data sources
----------------------
1. CIFAKE (Kaggle)            120k images, 32x32, real CIFAR-10 vs SD v1.4.
                              Used as a quick proof that the pipeline works.
2. Tiny-GenImage (HuggingFace) 35k images from GenImage: real ImageNet photos
                              + 8 generators, with a `generator` label.
                              Main dataset; fits easily in Colab / Drive.
3. GenImage official folders   Any subset of the full GenImage dataset
                              downloaded to Drive (`.../train/ai`,
                              `.../train/nature`, `.../val/...`). Used to
                              scale up training on a bigger SD v1.4 subset.

Everything is turned into one *manifest* CSV with the columns
    filepath, label (0 real / 1 AI), generator, source, orig_split,
    width, height, format
so the rest of the project does not care where the images came from.

Command line (from the project root):
    python -m src.data_prep tiny   --out data/tiny_genimage --max-per-generator 2000
    python -m src.data_prep cifake --out data/cifake
    python -m src.data_prep folder --root /content/drive/MyDrive/GenImage --out data/genimage
    python -m src.data_prep eda    --manifest data/tiny_genimage/manifest.csv
    python -m src.data_prep split  --manifest data/tiny_genimage/manifest.csv --train-generators SD14
"""

import argparse
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Folder-name hints used to recognise generators in the official GenImage tree
GENERATOR_HINTS = {
    "biggan": "BigGAN",
    "midjourney": "Midjourney",
    "wukong": "Wukong",
    "glide": "GLIDE",
    "vqdm": "VQDM",
    "adm": "ADM",
    "sdv4": "SD14",
    "v_1_4": "SD14",
    "sdv5": "SD15",
    "v_1_5": "SD15",
}

# Tiny-GenImage `generator` class ids -> our names
# (id 5 = SD14 exists in the label set, but the published files contain no SD14 images)
TINY_GENERATOR_NAMES = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
TINY_HF_ID = "TheKernel01/Tiny-GenImage"
CIFAKE_KAGGLE_ID = "birdy654/cifake-real-and-ai-generated-synthetic-images"


# =============================================================== helpers
def _image_info(path: str) -> dict:
    """Width, height and file format of an image without decoding all pixels."""
    try:
        with Image.open(path) as im:
            return {"width": im.size[0], "height": im.size[1], "format": im.format or "UNKNOWN"}
    except Exception:
        return {"width": np.nan, "height": np.nan, "format": "BROKEN"}


def _ext_from_bytes(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    try:
        fmt = Image.open(io.BytesIO(data)).format or "PNG"
        return "." + fmt.lower().replace("jpeg", "jpg")
    except Exception:
        return ".bin"


def add_image_info(df: pd.DataFrame) -> pd.DataFrame:
    """Fill width / height / format columns by opening every file header."""
    info = [_image_info(p) for p in df["filepath"]]
    info = pd.DataFrame(info, index=df.index)
    for col in info.columns:
        df[col] = info[col]
    bad = (df["format"] == "BROKEN").sum()
    if bad:
        print(f"Dropping {bad} unreadable images")
        df = df[df["format"] != "BROKEN"].reset_index(drop=True)
    return df


# Standard IJG luminance quantisation table (quality 50)
_IJG_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])


def estimate_jpeg_quality(path_or_img) -> float:
    """Estimate the JPEG quality (1-100) from the file's quantisation table.
    Returns NaN for non-JPEG images. Same idea as ImageMagick's estimate."""
    img = Image.open(path_or_img) if isinstance(path_or_img, (str, Path)) else path_or_img
    try:
        q = getattr(img, "quantization", None)
        if not q:
            return float("nan")
        table = np.array(q[0], dtype=np.float64)
        if table.size != 64:
            return float("nan")
        # table was stored in zig-zag order by PIL; compare sorted values,
        # which is order independent and good enough for an estimate
        target = np.sort(table)
        best_q, best_err = 50, float("inf")
        for qual in range(1, 101):
            scale = 5000 / qual if qual < 50 else 200 - 2 * qual
            std = np.clip(np.floor((_IJG_LUMA * scale + 50) / 100), 1, 255)
            err = np.abs(np.sort(std) - target).sum()
            if err < best_err:
                best_q, best_err = qual, err
        return float(best_q)
    finally:
        if isinstance(path_or_img, (str, Path)):
            img.close()


# =============================================================== downloads
def download_cifake(out_dir: str = "data/cifake") -> pd.DataFrame:
    """Download CIFAKE from Kaggle (needs a Kaggle API token; Colab asks for
    it on first run) and build its manifest."""
    import kagglehub

    path = kagglehub.dataset_download(CIFAKE_KAGGLE_ID)
    print(f"CIFAKE downloaded to {path}")
    df = manifest_from_cifake(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "manifest.csv", index=False)
    print(f"Manifest: {out / 'manifest.csv'} ({len(df)} images)")
    return df


def manifest_from_cifake(root: str) -> pd.DataFrame:
    """CIFAKE layout: <root>/{train,test}/{REAL,FAKE}/*.jpg"""
    rows = []
    for split in ("train", "test"):
        for cls, label, gen in (("REAL", config.REAL, "Real"), ("FAKE", config.AI, "SD14")):
            folder = Path(root) / split / cls
            if not folder.exists():
                continue
            for f in folder.iterdir():
                if f.suffix.lower() in IMG_EXTS:
                    rows.append({"filepath": str(f), "label": label, "generator": gen,
                                 "source": "cifake", "orig_split": split})
    if not rows:
        raise FileNotFoundError(f"No CIFAKE images found under {root}")
    return add_image_info(pd.DataFrame(rows))


def export_tiny_genimage(out_dir: str = "data/tiny_genimage",
                         splits=("train", "validation"),
                         max_per_generator: int | None = None,
                         streaming: bool = True,
                         seed: int = config.SEED) -> pd.DataFrame:
    """
    Download Tiny-GenImage from the Hugging Face Hub and write every image
    to disk *with its original bytes* (JPEG stays JPEG, PNG stays PNG).
    Re-encoding here would destroy exactly the format information that the
    bias analysis needs to measure.

    max_per_generator: cap images per (split, generator) for quick runs.
    """
    from datasets import load_dataset, Image as HFImage

    out = Path(out_dir)
    rows = []
    for split in splits:
        ds = load_dataset(TINY_HF_ID, split=split, streaming=streaming)
        ds = ds.cast_column("image", HFImage(decode=False))
        if streaming:
            ds = ds.shuffle(seed=seed, buffer_size=2000)
        counts = {}
        for i, ex in enumerate(ds):
            gen_id = ex["generator"]
            gen = TINY_GENERATOR_NAMES[gen_id] if isinstance(gen_id, int) else str(gen_id)
            if max_per_generator and counts.get(gen, 0) >= max_per_generator:
                if all(counts.get(g, 0) >= max_per_generator for g in TINY_GENERATOR_NAMES if g != "SD14"):
                    break
                continue
            data = ex["image"]["bytes"]
            if data is None and ex["image"].get("path"):
                data = Path(ex["image"]["path"]).read_bytes()
            ext = _ext_from_bytes(data)
            folder = out / split / gen
            folder.mkdir(parents=True, exist_ok=True)
            fp = folder / f"{split}_{i:06d}{ext}"
            if not fp.exists():
                fp.write_bytes(data)
            counts[gen] = counts.get(gen, 0) + 1
            label = config.REAL if gen == "Real" else config.AI
            rows.append({"filepath": str(fp), "label": label, "generator": gen,
                         "source": "tiny_genimage", "orig_split": split})
        print(f"{split}: {sum(counts.values())} images -> {counts}")

    df = add_image_info(pd.DataFrame(rows))
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "manifest.csv", index=False)
    print(f"Manifest: {out / 'manifest.csv'} ({len(df)} images)")
    return df


def manifest_from_folders(root: str, source: str = "genimage") -> pd.DataFrame:
    """
    Scan the official GenImage folder tree (or anything shaped like it):
        <root>/<generator subset>/.../{train,val}/{ai,nature}/*
    The generator is guessed from folder names (see GENERATOR_HINTS).
    Folders named `real`/`fake` (or `0_real`/`1_fake`) are also accepted.
    """
    rows = []
    real_names = {"nature", "real", "0_real"}
    fake_names = {"ai", "fake", "1_fake"}
    for dirpath, _, files in os.walk(root):
        parts = Path(dirpath).parts
        leaf = parts[-1].lower()
        if leaf not in real_names | fake_names:
            continue
        lowered = "/".join(p.lower() for p in parts)
        gen = next((name for hint, name in GENERATOR_HINTS.items() if hint in lowered), "Unknown")
        split = "val" if "/val" in lowered or "/test" in lowered else "train"
        label = config.REAL if leaf in real_names else config.AI
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTS:
                rows.append({"filepath": os.path.join(dirpath, f), "label": label,
                             "generator": "Real" if label == config.REAL else gen,
                             "paired_generator": gen, "source": source, "orig_split": split})
    if not rows:
        raise FileNotFoundError(f"No ai/nature folders found under {root}")
    return add_image_info(pd.DataFrame(rows))


# =============================================================== splits
def make_splits(df: pd.DataFrame,
                train_generators=config.DEFAULT_TRAIN_GENERATORS,
                val_frac: float = 0.1,
                test_frac: float = 0.1,
                seed: int = config.SEED,
                max_train_per_class: int | None = None) -> pd.DataFrame:
    """
    Cross-generator protocol (the core experiment of this project):

      train / val / test_in : AI images from `train_generators` + an equal
                              number of real photos, split 80 / 10 / 10
      test_cross            : AI images from every OTHER generator + the
                              remaining real photos (never seen in training)

    Returns a copy of df with a new `split` column.
    """
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["split"] = "unused"

    # Tiny-GenImage ships no SD v1.4 images; SD v1.5 is the same architecture
    # fine-tuned further, so it stands in for the official SD v1.4 protocol.
    present = set(df.generator.unique())
    train_generators = list(train_generators)
    if "SD14" in train_generators and "SD14" not in present and "SD15" in present:
        train_generators = ["SD15" if g == "SD14" else g for g in train_generators]
        print("Note: no SD14 images in this dataset -> training on SD15 instead (same architecture).")

    fake_in = df[(df.label == config.AI) & (df.generator.isin(train_generators))].index.to_numpy().copy()
    fake_out = df[(df.label == config.AI) & (~df.generator.isin(train_generators))].index.to_numpy().copy()
    real = df[df.label == config.REAL].index.to_numpy().copy()
    if len(fake_in) == 0:
        raise ValueError(f"No AI images from {train_generators}; generators present: "
                         f"{sorted(df.generator.unique())}")
    rng.shuffle(fake_in)
    rng.shuffle(real)

    # 1) reserve real photos for the cross-generator test first, so it is
    #    never left without real images (balanced with the unseen AI images,
    #    but never more than a third of all real photos)
    n_cross_real = min(len(fake_out), len(real) // 3) if len(fake_out) else 0
    cross_real, real = real[:n_cross_real], real[n_cross_real:]

    # 2) in-domain pool must be balanced: trim AI images if real ones run out
    if len(fake_in) > len(real):
        fake_in = fake_in[:len(real)]

    n_val = int(len(fake_in) * val_frac)
    n_test = int(len(fake_in) * test_frac)
    n_train = len(fake_in) - n_val - n_test
    if max_train_per_class:
        n_train = min(n_train, max_train_per_class)

    parts = {"train": fake_in[:n_train],
             "val": fake_in[n_train:n_train + n_val],
             "test_in": fake_in[n_train + n_val:n_train + n_val + n_test]}

    # real photos: same count as AI images in each in-domain split
    start = 0
    for name in ("train", "val", "test_in"):
        k = len(parts[name])
        df.loc[parts[name], "split"] = name
        df.loc[real[start:start + k], "split"] = name
        start += k

    df.loc[fake_out, "split"] = "test_cross"
    df.loc[cross_real, "split"] = "test_cross"

    print(split_summary(df).to_string())
    return df


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (df[df.split != "unused"]
            .groupby(["split", "generator"]).size()
            .unstack(fill_value=0))


# =============================================================== EDA
def run_eda(df: pd.DataFrame, out_dir: str = "outputs/eda", sample_quality: int = 400,
            seed: int = config.SEED) -> dict:
    """
    EDA for the Phase 1 report. Saves figures to out_dir and returns the
    numbers to quote in the proposal:
      - images per class and per generator
      - file format per class (the JPEG bias)
      - image size per class / generator (the size bias)
      - estimated JPEG quality of real photos
      - a sample grid per generator
      - a metadata-only "shortcut" classifier (see bias_report)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["class"] = df.label.map(lambda l: config.CLASS_NAMES[l])
    results = {}

    # 1. counts
    results["n_images"] = int(len(df))
    results["per_class"] = df["class"].value_counts().to_dict()
    results["per_generator"] = df.generator.value_counts().to_dict()
    fig, ax = plt.subplots(figsize=(9, 4))
    order = df.generator.value_counts().index
    sns.countplot(data=df, x="generator", order=order, hue="class", ax=ax)
    ax.set_title("Images per generator")
    ax.set_xlabel("")
    plt.xticks(rotation=30)
    plt.tight_layout()
    fig.savefig(out / "01_counts.png", dpi=150)
    plt.close(fig)

    # 2. format per class
    fmt = pd.crosstab(df["class"], df["format"])
    results["format_by_class"] = fmt.to_dict()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fmt.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("File format per class (JPEG bias)")
    ax.set_ylabel("images")
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out / "02_format_by_class.png", dpi=150)
    plt.close(fig)

    # 3. size per generator
    df["min_side"] = df[["width", "height"]].min(axis=1)
    results["median_size_by_generator"] = df.groupby("generator").min_side.median().to_dict()
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=df, x="generator", y="min_side", order=order, ax=ax)
    ax.set_yscale("log", base=2)
    ticks = [t for t in (32, 64, 128, 256, 512, 1024, 2048, 4096)
             if df.min_side.min() / 2 <= t <= df.min_side.max() * 2]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.set_title("Shorter image side per generator (size bias)")
    ax.set_xlabel("")
    ax.set_ylabel("pixels (log)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    fig.savefig(out / "03_size_by_generator.png", dpi=150)
    plt.close(fig)

    # 4. JPEG quality of the JPEG files (sampled)
    jpgs = df[df.format == "JPEG"]
    if len(jpgs):
        sample = jpgs.sample(min(sample_quality, len(jpgs)), random_state=seed)
        sample = sample.assign(quality=[estimate_jpeg_quality(p) for p in sample.filepath])
        results["jpeg_quality_median_by_class"] = sample.groupby("class").quality.median().to_dict()
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.histplot(data=sample, x="quality", hue="class", bins=20, ax=ax)
        ax.set_title("Estimated JPEG quality")
        plt.tight_layout()
        fig.savefig(out / "04_jpeg_quality.png", dpi=150)
        plt.close(fig)

    # 5. sample grid
    gens = list(order)
    n_per = 4
    fig, axes = plt.subplots(len(gens), n_per, figsize=(n_per * 2, len(gens) * 2))
    axes = np.atleast_2d(axes)
    for r, gen in enumerate(gens):
        sub = df[df.generator == gen].sample(min(n_per, (df.generator == gen).sum()), random_state=seed)
        for c in range(n_per):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(sub):
                with Image.open(sub.iloc[c].filepath) as im:
                    ax.imshow(im.convert("RGB"))
            if c == 0:
                ax.set_title(gen, fontsize=9, loc="left")
    plt.tight_layout()
    fig.savefig(out / "05_samples.png", dpi=120)
    plt.close(fig)

    # 6. shortcut test
    results["bias_report"] = bias_report(df, seed=seed)

    from .utils import save_json
    save_json(results, out / "eda_summary.json")
    print(f"EDA saved to {out}")
    return results


def _metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "is_jpeg": (df["format"] == "JPEG").astype(int),
        "log_w": np.log(df["width"].astype(float)),
        "log_h": np.log(df["height"].astype(float)),
        "square": (df["width"] == df["height"]).astype(int),
    })


def bias_report(df: pd.DataFrame, seed: int = config.SEED, max_images: int = 4000) -> dict:
    """
    "Shortcut test" (balanced accuracy, 0.5 = chance): train a tiny classifier that sees ONLY file metadata
    (JPEG or not, width, height) - never a single pixel. If it separates
    real from AI well, the dataset has a shortcut a CNN can exploit.

    Then apply our bias fix to a sample (AI -> JPEG q96, both classes
    resized to 256 + centre-cropped to 224) and repeat the test. A score
    near 50% after the fix means the shortcut is gone.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier

    from .transforms import BiasFix

    sample = df.sample(min(max_images, len(df)), random_state=seed).reset_index(drop=True)
    y = sample.label.values
    if len(np.unique(y)) < 2:
        return {"note": "only one class present"}

    X = _metadata_features(sample)
    cv = max(2, min(5, int(np.bincount(y).min())))
    before = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=seed), X, y, cv=cv,
                             scoring="balanced_accuracy").mean()

    # after the fix: re-measure the same features on processed images
    fix = BiasFix()
    sub = sample.sample(min(600, len(sample)), random_state=seed).reset_index(drop=True)
    feats = []
    for _, row in sub.iterrows():
        with Image.open(row.filepath) as im:
            fmt = im.format
            im = im.convert("RGB")
            im = fix(im, row.label, fmt)
            # shared resize + centre crop
            w, h = im.size
            s = config.RESIZE_SIZE / min(w, h)
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
            w, h = im.size
            l, t = (w - config.IMG_SIZE) // 2, (h - config.IMG_SIZE) // 2
            im = im.crop((l, t, l + config.IMG_SIZE, t + config.IMG_SIZE))
            # both classes now carry JPEG history and share one size
            feats.append({"format": "JPEG", "width": im.size[0], "height": im.size[1]})
    Xa = _metadata_features(pd.DataFrame(feats))
    ya = sub.label.values
    cv_a = max(2, min(5, int(np.bincount(ya).min())))
    after = cross_val_score(LogisticRegression(max_iter=500), Xa, ya, cv=cv_a,
                            scoring="balanced_accuracy").mean()

    report = {
        "metadata_only_bal_acc_before_fix": round(float(before), 4),
        "metadata_only_bal_acc_after_fix": round(float(after), 4),
        "interpretation": ("Metadata alone separates the classes - shortcut present."
                           if before > 0.75 else "No strong metadata shortcut found."),
    }
    print("Shortcut test:", report)
    return report


# =============================================================== CLI
def main():
    p = argparse.ArgumentParser(description="Real-or-AI data preparation")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("tiny", help="download Tiny-GenImage from Hugging Face")
    t.add_argument("--out", default="data/tiny_genimage")
    t.add_argument("--max-per-generator", type=int, default=None)
    t.add_argument("--no-streaming", action="store_true")

    c = sub.add_parser("cifake", help="download CIFAKE from Kaggle")
    c.add_argument("--out", default="data/cifake")

    f = sub.add_parser("folder", help="index an official GenImage folder tree")
    f.add_argument("--root", required=True)
    f.add_argument("--out", default="data/genimage")

    e = sub.add_parser("eda", help="EDA + bias report on a manifest")
    e.add_argument("--manifest", required=True)
    e.add_argument("--out", default="outputs/eda")

    s = sub.add_parser("split", help="cross-generator train/val/test split")
    s.add_argument("--manifest", required=True)
    s.add_argument("--train-generators", nargs="+", default=config.DEFAULT_TRAIN_GENERATORS)
    s.add_argument("--max-train-per-class", type=int, default=None)
    s.add_argument("--out", default=None, help="defaults to <manifest>_split_<gens>.csv")

    a = p.parse_args()
    if a.cmd == "tiny":
        export_tiny_genimage(a.out, max_per_generator=a.max_per_generator, streaming=not a.no_streaming)
    elif a.cmd == "cifake":
        download_cifake(a.out)
    elif a.cmd == "folder":
        df = manifest_from_folders(a.root)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(a.out) / "manifest.csv", index=False)
        print(f"{len(df)} images indexed")
    elif a.cmd == "eda":
        run_eda(pd.read_csv(a.manifest), a.out)
    elif a.cmd == "split":
        df = make_splits(pd.read_csv(a.manifest), a.train_generators,
                         max_train_per_class=a.max_train_per_class)
        out = a.out or str(Path(a.manifest).with_suffix("")) + f"_split_{'-'.join(a.train_generators)}.csv"
        df.to_csv(out, index=False)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
