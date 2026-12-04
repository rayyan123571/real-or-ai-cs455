"""
Grad-CAM explanations: which part of the image pushed the model towards
"AI-generated"? Works for every model in models.py (CNNs, ViT, Swin, CLIP).

    from src.gradcam import explain, gradcam_gallery
    overlay, heat = explain(model, pil_image)
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config
from .models import gradcam_layer
from .transforms import build_eval_transform, denormalize


def explain(model, img: Image.Image, img_size: int = config.IMG_SIZE, target_class: int = config.AI,
            alpha: float = 0.45, resize: int | None = None):
    """
    Returns (overlay PIL image, heatmap array in [0,1] of shape img_size x img_size).
    The overlay is drawn on the exact crop the model saw.
    """
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    device = next(model.parameters()).device
    tf = build_eval_transform(img_size, model.norm_mean, model.norm_std, resize)
    dtype = torch.float32
    x = tf(img.convert("RGB")).unsqueeze(0).to(device, dtype=dtype)
    handles = []
    blocks = getattr(getattr(getattr(model, "visual", None), "transformer", None), "resblocks", None)
    if getattr(model, "arch", "") == "clip_linear" and blocks is not None and len(blocks) > 1:
        # frozen CLIP backbone: start the gradient graph just before the last
        # block (the Grad-CAM layer). The result is identical, but memory and
        # time drop a lot because the first 23 blocks need no backward pass.
        handles.append(blocks[-2].register_forward_hook(
            lambda m, i, o: o.detach().requires_grad_(True)))
    else:
        x.requires_grad_(True)  # frozen backbones without blocks

    layer, reshape = gradcam_layer(model)
    was_training = model.training
    model.eval()
    try:
        with GradCAM(model=model, target_layers=[layer], reshape_transform=reshape) as cam:
            heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(target_class)])[0]
    finally:
        for h in handles:
            h.remove()
    model.train(was_training)

    rgb = denormalize(x[0].float(), model.norm_mean, model.norm_std).astype(np.float32)
    overlay = show_cam_on_image(rgb, heat, use_rgb=True, image_weight=1 - alpha)
    return Image.fromarray(overlay), heat


def gradcam_gallery(model, df, out_path, img_size=config.IMG_SIZE, n=8, seed=config.SEED,
                    bias_fix=True, title=""):
    """Grid of originals + Grad-CAM overlays for n test images (half real,
    half AI), each titled with the true label and predicted AI-probability."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .dataset import ManifestDataset

    half = max(1, n // 2)
    picks = [g.sample(min(len(g), half), random_state=seed) for _, g in df.groupby("label")]
    sub = df.loc[[i for p in picks for i in p.index]]
    ds = ManifestDataset(sub, transform=lambda im: im, bias_fix=bias_fix)
    fig, axes = plt.subplots(2, len(ds), figsize=(2.3 * len(ds), 5), squeeze=False)
    tf = build_eval_transform(img_size, model.norm_mean, model.norm_std)
    device = next(model.parameters()).device
    for i in range(len(ds)):
        img = ds.load_pil(i)
        row = ds.df.iloc[i]
        with torch.no_grad():
            p = torch.softmax(model(tf(img).unsqueeze(0).to(device)).float(), 1)[0, 1].item()
        overlay, _ = explain(model, img, img_size)
        axes[0, i].imshow(img.resize((img_size, img_size)))
        axes[0, i].set_title(f"{row.generator}\nP(AI)={p:.2f}", fontsize=8)
        axes[1, i].imshow(overlay)
        for r in (0, 1):
            axes[r, i].axis("off")
    fig.suptitle(title or "Grad-CAM: regions driving the 'AI-generated' score")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
