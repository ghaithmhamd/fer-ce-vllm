"""Causal Emotion Grounding (CEG).

Goal (from the subject): constrain the alignment between the visual regions
that drive the prediction and the facial elements involved in the expression,
using the AU annotations as partial supervision.

We implement CEG as three terms added to the classification loss:

  L = L_CE(y, ŷ)                                (weighted cross-entropy)
    + λ_g · L_ground                            (where the model looks)
    + λ_au · L_AU                               (what the model encodes)
    + λ_c · L_counterfactual                    (does the evidence matter?)

L_ground  : 1 − (energy of the positive CAM of the true class inside the union
            of the regions of the annotated AUs) / (total energy).
            -> penalises evidence outside the facial regions that FACS links
               to the annotated AUs.
L_AU      : multi-label BCE on the AU head (only for samples with AUs).
L_cf      : "intervention" term. We erase the AU regions in feature space
            and require the true-class logit to drop by at least a margin m:
                max(0, m − (s_y(x) − s_y(x ⊙ (1 − R))))
            This is the causal part: grounding alone says "look here";
            the counterfactual says "and removing it must change the decision".
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def resize_mask(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if mask.shape[-2:] == (h, w):
        return mask
    return F.interpolate(mask[:, None], size=(h, w), mode="nearest")[:, 0]


def grounding_loss(cam: torch.Tensor, labels: torch.Tensor, au_mask: torch.Tensor,
                   has_au: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """cam: B,C,H,W ; au_mask: B,h,w in {0,1}; has_au: B."""
    B, _, H, W = cam.shape
    c = cam[torch.arange(B), labels].relu()            # B,H,W
    m = resize_mask(au_mask, H, W)
    inside = (c * m).flatten(1).sum(1)
    total = c.flatten(1).sum(1) + eps
    per = 1.0 - inside / total
    w = has_au.float()
    return (per * w).sum() / w.sum().clamp(min=1.0)


def counterfactual_loss(model_cls: torch.nn.Linear, fmap: torch.Tensor, labels: torch.Tensor,
                        au_mask: torch.Tensor, has_au: torch.Tensor, margin: float = 1.0):
    B, D, H, W = fmap.shape
    m = resize_mask(au_mask, H, W)[:, None]            # B,1,H,W
    full = model_cls(fmap.mean(dim=(2, 3)))
    erased = model_cls((fmap * (1 - m)).mean(dim=(2, 3)))
    idx = torch.arange(B)
    drop = full[idx, labels] - erased[idx, labels]
    per = F.relu(margin - drop)
    w = has_au.float()
    return (per * w).sum() / w.sum().clamp(min=1.0)


def ceg_loss(out: dict, batch: dict, model, ce_weight=None, lam_g=0.5, lam_au=0.5,
             lam_cf=0.1, margin=1.0, label_smoothing=0.1):
    labels = batch["label"]
    loss_ce = F.cross_entropy(out["logits"], labels, weight=ce_weight, label_smoothing=label_smoothing)
    logs = {"ce": loss_ce.item()}
    loss = loss_ce
    has_au = batch["has_au"]
    if lam_g > 0:
        lg = grounding_loss(out["cam"], labels, batch["au_mask"], has_au)
        loss = loss + lam_g * lg
        logs["ground"] = lg.item()
    if lam_au > 0 and "au_logits" in out:
        bce = F.binary_cross_entropy_with_logits(out["au_logits"], batch["au"], reduction="none").mean(1)
        la = (bce * has_au).sum() / has_au.sum().clamp(min=1.0)
        loss = loss + lam_au * la
        logs["au"] = la.item()
    if lam_cf > 0:
        lc = counterfactual_loss(model.cls, out["fmap"], labels, batch["au_mask"], has_au, margin)
        loss = loss + lam_cf * lc
        logs["cf"] = lc.item()
    return loss, logs
