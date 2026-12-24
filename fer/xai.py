"""XAI: CAM / Grad-CAM maps, region occlusion, sanity check, overlays."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .au import REGION_NAMES, region_mask
from .data import MEAN, STD


@torch.no_grad()
def cam_for(model, x: torch.Tensor, target: int | None = None):
    """Return (normalised CAM upsampled to image size, predicted class, logits)."""
    out = model(x[None], return_cam=True)
    logits = out["logits"][0]
    c = int(logits.argmax()) if target is None else target
    cam = out["cam"][0, c].relu()
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy(), c, logits.cpu()


def occlusion_region_importance(score_fn, image: torch.Tensor, fill: float = 0.0) -> dict[str, float]:
    """score_fn(image_tensor) -> scalar score of the class being explained.
    Each facial region is replaced by `fill` (0 = mean colour after
    normalisation); importance = score drop. Works for any model (CNN, ViT,
    Vision-LLM), which is what lets us compare text explanations with evidence."""
    base = float(score_fn(image))
    H, W = image.shape[-2:]
    imp = {}
    for r in REGION_NAMES:
        m = torch.from_numpy(region_mask(r, H, W)).to(image.device)
        occluded = image * (1 - m) + fill * m
        imp[r] = base - float(score_fn(occluded))
    return imp


def randomisation_sanity(model, x, target, layer: torch.nn.Linear):
    """Adebayo-style check: re-initialise the classifier head and measure the
    Spearman correlation between the original and the randomised CAM.
    A faithful map should change (low correlation)."""
    from scipy.stats import spearmanr

    cam_a, _, _ = cam_for(model, x, target)
    state = {k: v.clone() for k, v in layer.state_dict().items()}
    torch.nn.init.normal_(layer.weight, std=0.02)
    torch.nn.init.zeros_(layer.bias)
    cam_b, _, _ = cam_for(model, x, target)
    layer.load_state_dict(state)
    return float(spearmanr(cam_a.ravel(), cam_b.ravel()).correlation)


def denormalise(x: torch.Tensor) -> np.ndarray:
    m = torch.tensor(MEAN)[:, None, None]
    s = torch.tensor(STD)[:, None, None]
    return (x.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import matplotlib.cm as cm
    heat = cm.jet(cam)[..., :3]
    return np.clip((1 - alpha) * img + alpha * heat, 0, 1)
