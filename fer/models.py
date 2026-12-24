"""Vision-only baselines (ResNet, ViT, Swin) with an exact class activation map.

All three backbones end with global *average* pooling followed by a linear
classifier. For such a head, the class activation map
    CAM_c(u, v) = sum_k w_{c,k} * A_k(u, v) + b_c
is exact (the class logit is its spatial mean) and equals Grad-CAM taken on
the last feature map. It is differentiable, so we can use it inside the CEG
loss during training and for XAI at test time without extra hooks.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

from .au import AU_LIST

BACKBONES = {
    "resnet": "resnet50",
    "vit": "vit_base_patch16_224",
    "swin": "swin_tiny_patch4_window7_224",
    # tiny variants for CPU smoke tests
    "resnet-tiny": "resnet18",
    "vit-tiny": "vit_tiny_patch16_224",
}


class FERModel(nn.Module):
    def __init__(self, arch: str, n_classes: int, pretrained: bool = True, au_head: bool = True):
        super().__init__()
        name = BACKBONES.get(arch, arch)
        kw = dict(pretrained=pretrained, num_classes=0, global_pool="")
        self.is_vit = name.startswith(("vit", "deit"))
        if self.is_vit:
            kw["class_token"] = True
        self.backbone = timm.create_model(name, **kw)
        d = self.backbone.num_features
        self.cls = nn.Linear(d, n_classes)
        self.au = nn.Linear(d, len(AU_LIST)) if au_head else None
        self.name = name

    def feature_map(self, x) -> torch.Tensor:
        """Return features as [B, D, H, W]."""
        f = self.backbone.forward_features(x)
        if f.dim() == 4 and f.shape[1] == self.backbone.num_features:       # CNN: B,D,H,W
            return f
        if f.dim() == 4:                                                    # Swin: B,H,W,D
            return f.permute(0, 3, 1, 2).contiguous()
        # ViT tokens: B, N, D  -> drop prefix (cls / registers) tokens
        n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        t = f[:, n_prefix:]
        s = int(round(t.shape[1] ** 0.5))
        return t.transpose(1, 2).reshape(t.shape[0], t.shape[2], s, s)

    def forward(self, x, return_cam: bool = False):
        fmap = self.feature_map(x)                      # B,D,H,W
        pooled = fmap.mean(dim=(2, 3))
        logits = self.cls(pooled)
        out = {"logits": logits}
        if self.au is not None:
            out["au_logits"] = self.au(pooled)
        if return_cam:
            # B,C,H,W ; mean over H,W of cam == logits (exact)
            out["cam"] = torch.einsum("cd,bdhw->bchw", self.cls.weight, fmap) \
                + self.cls.bias[None, :, None, None]
            out["fmap"] = fmap
        return out
