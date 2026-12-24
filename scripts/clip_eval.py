"""CLIP: zero-shot classification + linear probe on frozen image embeddings.

python scripts/clip_eval.py --model openai/clip-vit-large-patch14 --out runs/clip
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.data import load_classes  # noqa: E402
from fer.metrics import classification_report  # noqa: E402

TEMPLATES = ["a photo of a {} face.", "a close-up photo of a person who looks {}.",
             "a face showing a {} expression.", "the person is {}."]


@torch.no_grad()
def embed_images(model, proc, paths, device, bs=64):
    feats = []
    for i in range(0, len(paths), bs):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        x = proc(images=ims, return_tensors="pt").to(device)
        f = model.get_image_features(**x)
        f = f.pooler_output if hasattr(f, "pooler_output") else f
        feats.append(torch.nn.functional.normalize(f, dim=-1).cpu())
    return torch.cat(feats).numpy()


@torch.no_grad()
def embed_classes(model, proc, classes, device):
    out = []
    for c in classes:
        t = proc(text=[tp.format(c) for tp in TEMPLATES], return_tensors="pt", padding=True).to(device)
        f = model.get_text_features(**t)
        f = f.pooler_output if hasattr(f, "pooler_output") else f
        f = torch.nn.functional.normalize(f, dim=-1).mean(0)
        out.append(torch.nn.functional.normalize(f, dim=0).cpu())
    return torch.stack(out).numpy()


def main():
    from transformers import CLIPModel, CLIPProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/rafce.csv")
    ap.add_argument("--classes", default="data/classes.txt")
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--out", default="runs/clip")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = load_classes(a.classes)
    df = pd.read_csv(a.csv)
    model = CLIPModel.from_pretrained(a.model).to(device).eval()
    proc = CLIPProcessor.from_pretrained(a.model)

    E = {s: embed_images(model, proc, df[df.split == s].path.tolist(), device) for s in ["train", "val", "test"]}
    Y = {s: df[df.split == s].label.values for s in ["train", "val", "test"]}
    T = embed_classes(model, proc, classes, device)

    zs = (E["test"] @ T.T).argmax(1)
    res = {"zero_shot": classification_report(Y["test"], zs, len(classes))}

    best, best_c = -1, None
    for c in [0.1, 0.3, 1, 3, 10]:
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(E["train"], Y["train"])
        f1 = classification_report(Y["val"], clf.predict(E["val"]), len(classes))["macro_f1"]
        if f1 > best:
            best, best_c = f1, c
    clf = LogisticRegression(C=best_c, max_iter=3000, class_weight="balanced").fit(
        np.vstack([E["train"], E["val"]]), np.concatenate([Y["train"], Y["val"]]))
    res["linear_probe"] = classification_report(Y["test"], clf.predict(E["test"]), len(classes))
    res["linear_probe"]["C"] = best_c
    res["model"] = a.model
    (out / "test_metrics.json").write_text(json.dumps(res, indent=2))
    print({k: (v["accuracy"], v["macro_f1"]) for k, v in res.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
