"""
Run a big model in ~half the memory WITHOUT changing its predictions.

Weights are stored in float16 (half the RAM). Right before a layer runs, its
own weights are converted back to float32, the layer computes in full
precision, and the weights go back to float16. So the maths is float32 like
in training; only the stored weights are rounded to float16, which changes
probabilities by about 0.001 (int8 quantisation was tried and rejected: it
moved predictions by up to 0.25 on real photos).

The last transformer block (and everything after it) stays float32 so that
Grad-CAM can back-propagate through it.
"""

import torch
import torch.nn as nn


def _cast_params(module, dtype, recurse):
    for p in module.parameters(recurse=recurse):
        if p.dtype != dtype and torch.is_floating_point(p):
            p.data = p.data.to(dtype)


def _keep_float32(model):
    """Modules that must stay float32 (needed for Grad-CAM's backward pass)."""
    keep = set()
    visual = getattr(model, "visual", None)
    blocks = getattr(getattr(visual, "transformer", None), "resblocks", None)
    if blocks is not None and len(blocks):
        keep.update(blocks[-1].modules())
    return keep


def enable_half_storage(model: nn.Module) -> nn.Module:
    """Store Linear / Conv2d / MultiheadAttention weights as float16 and
    upcast them on the fly. Returns the same model (modified in place)."""
    keep = _keep_float32(model)
    inside_mha = set()
    for m in model.modules():
        if isinstance(m, nn.MultiheadAttention):
            inside_mha.update(x for x in m.modules() if x is not m)

    def pre(mod, args):
        _cast_params(mod, torch.float32, recurse=isinstance(mod, nn.MultiheadAttention))

    def post(mod, args, out):
        _cast_params(mod, torch.float16, recurse=isinstance(mod, nn.MultiheadAttention))

    n = 0
    for m in model.modules():
        if m in keep or m in inside_mha:
            continue
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.MultiheadAttention)):
            _cast_params(m, torch.float16, recurse=isinstance(m, nn.MultiheadAttention))
            m.register_forward_pre_hook(pre)
            m.register_forward_hook(post)
            n += 1
    model.half_storage = True
    return model
