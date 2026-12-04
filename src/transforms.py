"""
Image transforms: bias fix, training augmentation, evaluation preprocessing
and the perturbations used for robustness testing.

Why the bias fix matters
------------------------
In GenImage the real photos come from ImageNet: JPEG files of many sizes.
The AI images are PNG files at one fixed size per generator. A detector can
reach high accuracy just by learning "JPEG = real, PNG = AI" or "512x512 =
AI", which is useless in the real world (arXiv 2403.17608, "Fake or JPEG?").
We remove both shortcuts:
  1. AI images are JPEG-compressed with the same quality as the real
     photos (ImageNet ~ q96), so both classes carry JPEG traces.
  2. Both classes go through the same resize + crop, so the image size no
     longer tells the class apart.
"""

import io
import random

import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms as T

from . import config


# ----------------------------------------------------------------- primitives
def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    """Re-encode a PIL image as JPEG at the given quality (1-100)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out


def downscale(img: Image.Image, factor: float) -> Image.Image:
    """Shrink by `factor` (e.g. 0.5) and keep that smaller size,
    imitating a platform that serves a reduced-resolution copy."""
    if factor >= 1.0:
        return img
    w, h = img.size
    new = (max(8, int(w * factor)), max(8, int(h * factor)))
    return img.resize(new, Image.BICUBIC)


def gaussian_blur(img: Image.Image, sigma: float) -> Image.Image:
    if sigma <= 0:
        return img
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def gaussian_noise(img: Image.Image, std: float) -> Image.Image:
    """Add zero-mean Gaussian noise; `std` is relative to the 0-1 range."""
    if std <= 0:
        return img
    arr = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    arr = arr + np.random.normal(0, std, arr.shape).astype(np.float32)
    arr = np.clip(arr, 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8))


def perturb(img: Image.Image, kind: str, level) -> Image.Image:
    """Apply one robustness perturbation (used in evaluation and the app)."""
    if kind == "jpeg":
        return jpeg_compress(img, level) if level < 100 else img
    if kind == "downscale":
        return downscale(img, level)
    if kind == "blur":
        return gaussian_blur(img, level)
    if kind == "noise":
        return gaussian_noise(img, level)
    if kind in (None, "none"):
        return img
    raise ValueError(f"Unknown perturbation: {kind}")


# ----------------------------------------------------------------- bias fix
class BiasFix:
    """Removes the JPEG-format shortcut from GenImage-style data.

    Applied to *AI* images only: they are saved as JPEG with the quality the
    real photos have. Real photos are already JPEG, so they are left alone.
    Size alignment is done by the shared resize/crop that follows.
    """

    def __init__(self, quality: int = config.REAL_JPEG_QUALITY, jitter: int = 0):
        self.quality = quality
        self.jitter = jitter

    def __call__(self, img: Image.Image, label: int, src_format: str | None = None) -> Image.Image:
        if label != config.AI:
            return img
        if src_format and src_format.upper() in ("JPEG", "JPG"):
            return img  # already JPEG, nothing to align
        q = self.quality + (random.randint(-self.jitter, self.jitter) if self.jitter else 0)
        return jpeg_compress(img, max(1, min(100, q)))


# ----------------------------------------------------------------- augmentation
class RandomJPEG:
    """JPEG compression with a random quality, applied with probability p.
    Teaches the model to survive social-media style re-compression
    (same idea as the CNNSpot blur+JPEG augmentation)."""

    def __init__(self, p: float = 0.5, quality=(30, 100)):
        self.p, self.quality = p, quality

    def __call__(self, img):
        if random.random() < self.p:
            return jpeg_compress(img, random.randint(*self.quality))
        return img


class RandomGaussianBlur:
    def __init__(self, p: float = 0.3, sigma=(0.1, 3.0)):
        self.p, self.sigma = p, sigma

    def __call__(self, img):
        if random.random() < self.p:
            return gaussian_blur(img, random.uniform(*self.sigma))
        return img


class RandomDownscale:
    """Shrink then let the following resize bring it back up: simulates
    low-resolution copies without changing the final tensor size."""

    def __init__(self, p: float = 0.2, factor=(0.4, 0.9)):
        self.p, self.factor = p, factor

    def __call__(self, img):
        if random.random() < self.p:
            return downscale(img, random.uniform(*self.factor))
        return img


def _normalize(mean, std):
    return T.Normalize(mean=mean, std=std)


def build_train_transform(level: str = "strong", img_size: int = config.IMG_SIZE,
                          mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD):
    """
    level:
      none   -> resize + center crop only
      basic  -> random crop + horizontal flip
      strong -> basic + random JPEG + blur + downscale + light colour jitter
    """
    resize = int(img_size * config.RESIZE_SIZE / config.IMG_SIZE)
    to_tensor = [T.ToTensor(), _normalize(mean, std)]

    if level == "none":
        return T.Compose([T.Resize(resize), T.CenterCrop(img_size), *to_tensor])
    if level == "basic":
        return T.Compose([T.Resize(resize), T.RandomCrop(img_size),
                          T.RandomHorizontalFlip(), *to_tensor])
    if level == "strong":
        return T.Compose([
            RandomDownscale(p=0.2),
            RandomGaussianBlur(p=0.3),
            RandomJPEG(p=0.5, quality=(30, 100)),
            T.Resize(resize),
            T.RandomCrop(img_size),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            *to_tensor,
        ])
    raise ValueError(f"Unknown augmentation level: {level}")


def build_eval_transform(img_size: int = config.IMG_SIZE,
                         mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD, resize: int | None = None):
    resize = resize or int(img_size * config.RESIZE_SIZE / config.IMG_SIZE)
    return T.Compose([T.Resize(resize), T.CenterCrop(img_size),
                      T.ToTensor(), _normalize(mean, std)])


def denormalize(tensor, mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD) -> np.ndarray:
    """CHW normalised tensor -> HWC float image in [0, 1] (for plots/Grad-CAM)."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * np.array(std) + np.array(mean)
    return np.clip(arr, 0, 1)
