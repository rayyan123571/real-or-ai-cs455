"""
All detector architectures compared in this project.

  M1  cnn             Custom CNN written from scratch (baseline, course weeks 4-7)
  M2  resnet50        ImageNet-pretrained ResNet-50, fine-tuned (CNNSpot-style)
  M3  efficientnet_b0 Light CNN, fast enough for the full experiment grid
  M4  vit_b16 / swin_t Vision Transformers (course: Transformers week)
  M5  clip_linear     Frozen CLIP image encoder + trainable linear head
                      (UnivFD idea, CVPR 2023): the most general features
  M6  dual_branch     Our own model: RGB branch (EfficientNet-B0) + a
                      frequency branch (FFT spectrum + up-sampling residual,
                      inspired by NPR, CVPR 2024), fused before the classifier

Every model returns logits of shape (batch, 2); index 1 = AI-generated.
Every model has `.norm_mean`, `.norm_std` (input normalisation it expects)
and `.arch` (its name), which checkpoints and the app rely on.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

MODEL_NAMES = ["cnn", "resnet50", "efficientnet_b0", "vit_b16", "swin_t", "clip_linear", "dual_branch", "commfor_vit",
               "commfor_modern"]

TIMM_NAMES = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "vit_b16": "vit_base_patch16_224",
    "swin_t": "swin_tiny_patch4_window7_224",
    "resnet18": "resnet18",
    "vit_tiny": "vit_tiny_patch16_224",  # small ViT for quick tests
}


# ======================================================================= M1
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, use_bn=True):
        super().__init__()
        layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=not use_bn)]
        if use_bn:
            layers.append(nn.BatchNorm2d(c_out))
        layers += [nn.ReLU(inplace=True), nn.Conv2d(c_out, c_out, 3, padding=1, bias=not use_bn)]
        if use_bn:
            layers.append(nn.BatchNorm2d(c_out))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SimpleCNN(nn.Module):
    """Four VGG-style blocks -> global average pooling -> dropout -> linear.
    `use_bn` and `dropout` are switches for the regularisation experiments."""

    def __init__(self, num_classes=2, widths=(32, 64, 128, 256), use_bn=True, dropout=0.3):
        super().__init__()
        blocks, c = [], 3
        for w in widths:
            blocks.append(ConvBlock(c, w, use_bn))
            c = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


# ======================================================================= M5
class CLIPLinearProbe(nn.Module):
    """Frozen CLIP image encoder + a small trainable head.
    The backbone never sees a gradient update, so it keeps the general
    'what a natural image looks like' knowledge from 400M image-text pairs."""

    def __init__(self, clip_arch="ViT-L-14", pretrained="openai", num_classes=2,
                 head="linear", dropout=0.0, device=None):
        super().__init__()
        import open_clip

        # device="meta" builds the skeleton without allocating weights, used
        # when a checkpoint is about to replace them (saves ~1.2 GB of RAM)
        clip = open_clip.create_model(clip_arch, pretrained=pretrained or None, device=device or "cpu")
        self.visual = clip.visual  # keep only the image tower
        del clip
        for p in self.visual.parameters():
            p.requires_grad = False
        dim = self.visual.output_dim
        if head == "mlp":
            self.head = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(256, num_classes))
        else:
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def train(self, mode: bool = True):
        super().train(mode)
        self.visual.eval()  # frozen backbone always in eval mode
        return self

    def forward(self, x):
        feats = self.visual(x)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return self.head(feats)


# ======================================================================= M6
class FrequencyBranch(nn.Module):
    """Looks at *how pixels are made*, not what they show.

    Input channels (6):
      - up-sampling residual: x - nearest_up(avg_pool(x)). Generators build
        images by up-sampling, which leaves tell-tale neighbouring-pixel
        correlations (NPR, CVPR 2024).
      - log-magnitude FFT spectrum: GAN/diffusion up-samplers leave periodic
        peaks in the frequency domain.
    """

    def __init__(self, out_dim=256):
        super().__init__()
        chans = [6, 32, 64, 128, out_dim]
        layers = []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = out_dim

    @staticmethod
    def make_input(x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            low = F.interpolate(F.avg_pool2d(x, 2), size=x.shape[-2:], mode="nearest")
            residual = x - low
            spec = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
            spec = torch.log1p(spec.abs())
            spec = (spec - spec.mean(dim=(-2, -1), keepdim=True)) / (spec.std(dim=(-2, -1), keepdim=True) + 1e-6)
            return torch.cat([residual * 4.0, spec], dim=1)

    def forward(self, x):
        return self.pool(self.net(self.make_input(x))).flatten(1)


class DualBranchNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout=0.3, rgb_backbone="efficientnet_b0"):
        super().__init__()
        import timm

        self.rgb = timm.create_model(TIMM_NAMES.get(rgb_backbone, rgb_backbone),
                                     pretrained=pretrained, num_classes=0)
        self.freq = FrequencyBranch(256)
        dim = self.rgb.num_features + self.freq.out_dim
        # gate decides, per sample, how much to trust each branch
        self.gate = nn.Sequential(nn.Linear(dim, 2), nn.Softmax(dim=1))
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(dropout), nn.Linear(256, num_classes))
        self.rgb_dim = self.rgb.num_features

    def forward(self, x):
        a = self.rgb(x)
        b = self.freq(x)
        g = self.gate(torch.cat([a, b], 1))
        fused = torch.cat([a * g[:, :1] * 2, b * g[:, 1:] * 2], 1)
        return self.classifier(fused)


# ======================================================================= factory
class CommForensicsViT(nn.Module):
    """Community Forensics detector (Park & Owens, CVPR 2025; MIT licence):
    a ViT-S/16 trained on 2.7M images from 4,803 generators, released by its
    authors as OwensLab/commfor-model-384. The original model has one output
    logit z for "fake"; this wrapper returns the two logits (0, z) so that
    softmax(...)[:, 1] == sigmoid(z), the same convention as the project's
    other models. Weights are used as published (no retraining)."""

    def __init__(self, img_size: int = 384):
        super().__init__()
        import timm

        self.vit = timm.create_model(f"vit_small_patch16_{img_size}", pretrained=False, num_classes=1)

    def forward(self, x):
        z = self.vit(x)
        return torch.cat([torch.zeros_like(z), z], dim=1)


class CommForensicsModern(CommForensicsViT):
    """This project's 2025-generator detector: the frozen Community Forensics
    ViT-S/16 (weights unchanged) with our own logistic-regression head trained
    on AIGenImages2026 + real photos (scripts/train_modern_head.py). Input to
    the head: [384-d CLS embedding, original logit], standardised."""

    def __init__(self, img_size: int = 384, feature_dim: int = 385, hidden: int = 0):
        super().__init__(img_size)
        self.register_buffer("feat_mean", torch.zeros(feature_dim))
        self.register_buffer("feat_scale", torch.ones(feature_dim))
        # logistic regression (hidden=0) or a one-hidden-layer ReLU MLP
        self.modern_head = (nn.Linear(feature_dim, 1) if not hidden else
                            nn.Sequential(nn.Linear(feature_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)))

    def forward(self, x):
        f = self.vit.forward_head(self.vit.forward_features(x), pre_logits=True)
        feat = torch.cat([f, self.vit.head(f)], dim=1)
        u = self.modern_head((feat - self.feat_mean) / self.feat_scale)
        return torch.cat([torch.zeros_like(u), u], dim=1)


def build_model(name: str, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.2,
                use_bn: bool = True, freeze_backbone: bool = False, **kwargs) -> nn.Module:
    """Create any project model by name (see MODEL_NAMES)."""
    mean, std = config.IMAGENET_MEAN, config.IMAGENET_STD

    if name == "cnn":
        model = SimpleCNN(num_classes, use_bn=use_bn, dropout=dropout)
    elif name == "clip_linear":
        model = CLIPLinearProbe(kwargs.get("clip_arch", "ViT-L-14"),
                                kwargs.get("clip_pretrained", "openai") if pretrained else None,
                                num_classes, head=kwargs.get("clip_head", "linear"), dropout=dropout,
                                device=kwargs.get("clip_device"))
        mean, std = config.CLIP_MEAN, config.CLIP_STD
    elif name == "commfor_vit":
        model = CommForensicsViT(kwargs.get("commfor_size", 384))
    elif name == "commfor_modern":
        model = CommForensicsModern(kwargs.get("commfor_size", 384), hidden=kwargs.get("modern_hidden", 0))
    elif name == "dual_branch":
        model = DualBranchNet(num_classes, pretrained=pretrained, dropout=dropout,
                              rgb_backbone=kwargs.get("rgb_backbone", "efficientnet_b0"))
    elif name in TIMM_NAMES or name.startswith("timm:"):
        import timm

        timm_name = TIMM_NAMES.get(name, name.replace("timm:", ""))
        model = timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes,
                                  drop_rate=dropout)
        cfg = getattr(model, "pretrained_cfg", {}) or {}
        mean, std = tuple(cfg.get("mean", mean)), tuple(cfg.get("std", std))
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
            for p in model.get_classifier().parameters():
                p.requires_grad = True
    else:
        raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")

    model.arch = name
    model.norm_mean, model.norm_std = tuple(mean), tuple(std)
    return model


# ======================================================================= Grad-CAM
def _vit_reshape(tensor):
    """(B, 1+N, C) tokens -> (B, C, H, W) map, dropping the class token."""
    tokens = tensor[:, 1:, :]
    n = tokens.shape[1]
    side = int(n ** 0.5)
    tokens = tokens[:, : side * side, :]
    return tokens.reshape(tokens.size(0), side, side, tokens.size(2)).permute(0, 3, 1, 2)


def _swin_reshape(tensor):
    """timm Swin blocks output (B, H, W, C) -> (B, C, H, W)."""
    return tensor.permute(0, 3, 1, 2)


def gradcam_layer(model: nn.Module):
    """Return (target_layer, reshape_transform) for Grad-CAM on this model."""
    arch = getattr(model, "arch", "")
    if arch == "cnn":
        return model.features[-1], None
    if arch in ("resnet50", "resnet18"):
        return model.layer4[-1], None
    if arch == "efficientnet_b0":
        return model.conv_head, None
    if arch == "dual_branch":
        return model.rgb.conv_head, None
    if arch in ("vit_b16", "vit_tiny"):
        return model.blocks[-1].norm1, _vit_reshape
    if arch == "swin_t":
        return model.layers[-1].blocks[-1].norm1, _swin_reshape
    if arch == "clip_linear":
        return model.visual.transformer.resblocks[-1].ln_1, _vit_reshape
    if arch in ("commfor_vit", "commfor_modern"):
        return model.vit.blocks[-1].norm1, _vit_reshape
    # generic fallback: last conv layer
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError(f"Cannot find a Grad-CAM layer for {arch}")
    return convs[-1], None
