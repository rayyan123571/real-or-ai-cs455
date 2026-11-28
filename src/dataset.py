"""PyTorch datasets and data loaders built from a split manifest CSV."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from . import config
from .transforms import BiasFix, build_eval_transform, build_train_transform, perturb


class ManifestDataset(Dataset):
    """
    Reads images listed in a manifest dataframe.

    Each item: (image_tensor, label, index). The index lets evaluation code
    look up the generator / filepath of every prediction afterwards.

    bias_fix:     apply the JPEG alignment (AI images -> JPEG q96) before the
                  shared resize/crop. Must be the same for train and test.
    perturbation: optional ("jpeg", 50)-style tuple for robustness tests,
                  applied after the bias fix and before the transform.
    """

    def __init__(self, df: pd.DataFrame, transform, bias_fix: bool = True,
                 perturbation: tuple | None = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.fix = BiasFix() if bias_fix else None
        self.perturbation = perturbation

    def __len__(self):
        return len(self.df)

    def load_pil(self, idx: int) -> Image.Image:
        row = self.df.iloc[idx]
        with Image.open(row.filepath) as im:
            fmt = im.format
            img = im.convert("RGB")
        if self.fix is not None:
            img = self.fix(img, int(row.label), fmt)
        if self.perturbation is not None:
            img = perturb(img, *self.perturbation)
        return img

    def __getitem__(self, idx):
        img = self.load_pil(idx)
        return self.transform(img), int(self.df.iloc[idx].label), idx


def load_manifest(manifest) -> pd.DataFrame:
    df = pd.read_csv(manifest) if isinstance(manifest, (str, Path)) else manifest.copy()
    missing = {"filepath", "label", "generator", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns {missing}. "
                         "Run `python -m src.data_prep split ...` first.")
    return df


def build_loaders(manifest, cfg: dict, mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD,
                  splits=("train", "val", "test_in", "test_cross")) -> dict:
    """Return {split_name: DataLoader} for the requested splits."""
    df = load_manifest(manifest)
    img_size = cfg.get("img_size", config.IMG_SIZE)
    train_tf = build_train_transform(cfg.get("augment", "strong"), img_size, mean, std)
    eval_tf = build_eval_transform(img_size, mean, std)
    pin = torch.cuda.is_available()
    loaders = {}
    for split in splits:
        sub = df[df.split == split]
        if len(sub) == 0:
            continue
        cap = cfg.get("max_eval_images")
        if split.startswith("test") and cap and len(sub) > cap:
            # balanced, fixed subsample: quick tests during experiment suites
            sub = pd.concat([g.sample(min(len(g), cap // 2), random_state=cfg.get("seed", config.SEED))
                             for _, g in sub.groupby("label")])
        is_train = split == "train"
        ds = ManifestDataset(sub, train_tf if is_train else eval_tf, bias_fix=cfg.get("bias_fix", True))
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg.get("batch_size", 64),
            shuffle=is_train,
            num_workers=cfg.get("num_workers", 2),
            pin_memory=pin,
            drop_last=is_train and len(ds) > cfg.get("batch_size", 64),
            persistent_workers=cfg.get("num_workers", 2) > 0,
        )
    return loaders
