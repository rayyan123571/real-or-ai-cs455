"""Saving and loading trained detectors (weights + the config that built them)."""

from pathlib import Path

import torch

from . import config
from .models import build_model


def save_checkpoint(path, model, cfg: dict, epoch: int, metrics: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": cfg,
        "arch": model.arch,
        "norm_mean": model.norm_mean,
        "norm_std": model.norm_std,
        "epoch": epoch,
        "metrics": metrics,
        "class_names": config.CLASS_NAMES,
    }, path)


def model_kwargs(cfg: dict) -> dict:
    keys = ("clip_arch", "clip_pretrained", "clip_head", "rgb_backbone", "commfor_size", "modern_hidden")
    return {k: cfg[k] for k in keys if k in cfg}


def load_checkpoint(path, device="cpu", dtype=None, quantize=False, half_storage=False):
    """Rebuild the model from its saved config and load the trained weights.
    Returns (model in eval mode, checkpoint dict).

    Memory-friendly: the file is memory-mapped and the model skeleton is
    created without allocating random weights first, so loading the 1.2 GB
    CLIP checkpoint needs ~1x its size in RAM, not 2-3x (matters on free
    hosting such as Streamlit Community Cloud). Slim (float16) checkpoints
    from `slim_checkpoint` are cast back to float32 here.
    """
    ckpt = None
    if not quantize:  # memory-map: weights stay in the file until used
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:  # older checkpoint format that cannot be memory-mapped
            ckpt = None
    if ckpt is None:  # quantising: read normally so nothing stays mapped afterwards
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    kwargs = dict(pretrained=False, dropout=cfg.get("dropout", 0.0), use_bn=cfg.get("use_bn", True),
                  **model_kwargs(cfg))
    state = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in ckpt["state_dict"].items()}
    ckpt["state_dict"] = None
    try:
        with torch.device("meta"):
            model = build_model(ckpt["arch"], clip_device="meta", **kwargs)
        model.load_state_dict(state, assign=True)
        # non-persistent buffers (e.g. Swin's position index) are not in the
        # state dict and would stay empty -> use the plain way for such models
        if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
            raise RuntimeError("meta tensors left")
    except Exception:  # fall back to the plain way
        model = build_model(ckpt["arch"], **kwargs)
        model.load_state_dict(state)
    del state
    model.arch = ckpt["arch"]
    model.norm_mean, model.norm_std = tuple(ckpt["norm_mean"]), tuple(ckpt["norm_std"])
    if dtype is not None:  # e.g. torch.bfloat16
        model.to(dtype)
    model.to(device).eval()
    model.quantized = False
    if half_storage and device in ("cpu", torch.device("cpu")):
        from .lowmem import enable_half_storage
        enable_half_storage(model)  # float16 storage, float32 maths (same predictions)
        # copy what is still float32 out of the memory-mapped file, so the
        # 1.2 GB file mapping is released as soon as loading finishes
        with torch.no_grad():
            for t in list(model.parameters()) + list(model.buffers()):
                if t.dtype != torch.float16:
                    t.data = t.data.clone()
    if quantize and device in ("cpu", torch.device("cpu")):
        # int8 dynamic quantisation of Linear layers. NOT used by the app: on the
        # trained CLIP model it shifted predictions by up to 0.25 (see lowmem.py).
        torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
        model.quantized = True
    return model, ckpt


def slim_checkpoint(src, dst):
    """Copy of a checkpoint with float weights stored as float16 (half the
    file size: 1.2 GB -> 0.6 GB for CLIP ViT-L). Loaded back as float32, so
    predictions change only at the 4th decimal."""
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    ckpt["state_dict"] = {k: (v.half() if torch.is_floating_point(v) else v)
                          for k, v in ckpt["state_dict"].items()}
    ckpt["storage_dtype"] = "float16"
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst)
    return dst
