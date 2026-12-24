"""Dataset, splits and transforms.

The project works from one CSV (built by scripts/prepare_rafce.py):
    path,label,split,aus
    images/train_00001.jpg,3,train,1+2+12+25
and a classes.txt file (one class name per line, line i = label i).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .au import parse_aus, au_multihot, au_prior_mask

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_classes(path) -> list[str]:
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_transforms(size: int = 224, train: bool = True):
    """Layer 1 of the pipeline: normalisation + augmentation
    (lighting, small rotations, light occlusions). No horizontal flip of AU
    masks is needed because all face regions are left/right symmetric."""
    if train:
        return T.Compose([
            T.Resize((size, size)),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.3, 0.02)], p=0.8),
            T.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.95, 1.05)),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
            T.RandomErasing(p=0.25, scale=(0.02, 0.08), value=0),  # light occlusion
        ])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


class FERCEDataset(Dataset):
    def __init__(self, csv, split, root=".", size=224, train=None, mask_grid=14):
        df = pd.read_csv(csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.root = Path(root)
        train = (split == "train") if train is None else train
        self.tf = build_transforms(size, train)
        self.mask_grid = mask_grid

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(self.root / r["path"]).convert("RGB")
        aus = parse_aus(r.get("aus"))
        return {
            "image": self.tf(img),
            "label": int(r["label"]),
            "au": torch.from_numpy(au_multihot(aus)),
            "has_au": torch.tensor(float(len(aus) > 0)),
            "au_mask": torch.from_numpy(au_prior_mask(aus, self.mask_grid, self.mask_grid)),
            "index": i,
        }


def class_weights(labels, n_classes, mode: str = "sqrt", max_w: float = 5.0) -> torch.Tensor:
    """Class weights for the imbalanced classes.
    mode: "none" (all 1), "sqrt" (1/sqrt(freq), default) or "inv" (1/freq).
    Pure inverse frequency is too strong on RAF-CE (6 vs 582 images per class):
    the model then over-predicts the rare classes and accuracy collapses, so
    weights are softened (sqrt) and clipped to max_w after normalising to mean 1."""
    counts = np.bincount(np.asarray(labels), minlength=n_classes).astype(float)
    if mode == "none":
        return torch.ones(n_classes)
    power = 0.5 if mode == "sqrt" else 1.0
    w = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1)) ** power, 0.0)
    w = w / w[w > 0].mean()
    return torch.tensor(np.clip(w, 0, max_w), dtype=torch.float32)


def class_distribution(csv, classes) -> pd.DataFrame:
    df = pd.read_csv(csv)
    tab = pd.crosstab(df["label"].map(lambda i: classes[i]), df["split"])
    return tab


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
