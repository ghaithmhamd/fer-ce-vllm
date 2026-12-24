"""Layer 3 — XAI figures for a trained vision model.

* Grad-CAM (= exact CAM for the GAP+linear head) on N test images, with the
  annotated AU regions outlined;
* region occlusion importance next to it (does masking the highlighted region
  really lower the score?);
* randomisation sanity check (Spearman correlation after re-initialising the head).

python scripts/make_xai.py --ckpt runs/swin_ceg/best.pt --out runs/swin_ceg/xai
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.au import REGIONS, parse_aus, regions_of_aus  # noqa: E402
from fer.data import FERCEDataset  # noqa: E402
from fer.models import FERModel  # noqa: E402
from fer.xai import cam_for, denormalise, occlusion_region_importance, overlay, randomisation_sanity  # noqa: E402


def outline(ax, regions, size):
    for r in regions:
        for x0, y0, x1, y1 in REGIONS[r]:
            ax.add_patch(plt.Rectangle((x0 * size, y0 * size), (x1 - x0) * size, (y1 - y0) * size,
                                       fill=False, ec="lime", lw=1.2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--csv", default="data/rafce.csv")
    ap.add_argument("--root", default=".")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--sanity-n", type=int, default=50)
    ap.add_argument("--out", default="runs/xai")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=device)
    classes = ck["classes"]
    model = FERModel(ck["arch"], len(classes), pretrained=False).to(device).eval()
    model.load_state_dict(ck["state"])
    ds = FERCEDataset(a.csv, "test", a.root, size=ck.get("size", 224), train=False)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), size=min(a.n, len(ds)), replace=False)

    fig, axes = plt.subplots(len(idx), 3, figsize=(8.4, 2.8 * len(idx)))
    axes = np.atleast_2d(axes)
    for row, i in zip(axes, idx):
        s = ds[int(i)]
        x = s["image"].to(device)
        cam, pred, _ = cam_for(model, x)
        img = denormalise(x)
        regs = regions_of_aus(parse_aus(ds.df.iloc[int(i)]["aus"]))
        score = lambda im: model(im[None])["logits"][0, pred]
        with torch.no_grad():
            imp = occlusion_region_importance(score, x)
        row[0].imshow(img); row[0].set_title(f"GT: {classes[s['label']]}", fontsize=8)
        row[1].imshow(overlay(img, cam)); outline(row[1], regs, img.shape[0])
        row[1].set_title(f"Grad-CAM, pred: {classes[pred]}", fontsize=8)
        names = list(imp)
        row[2].barh(names, [imp[n] for n in names], color=["tab:green" if n in regs else "tab:gray" for n in names])
        row[2].set_title("logit drop when region is occluded", fontsize=8)
        row[2].tick_params(labelsize=7)
        for ax in row[:2]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(out / "gradcam_grid.png", dpi=130)

    corr = []
    for i in rng.choice(len(ds), size=min(a.sanity_n, len(ds)), replace=False):
        x = ds[int(i)]["image"].to(device)
        _, pred, _ = cam_for(model, x)
        corr.append(randomisation_sanity(model, x, pred, model.cls))
    res = {"randomisation_spearman_mean": float(np.nanmean(corr)), "n": len(corr)}
    (out / "sanity.json").write_text(json.dumps(res, indent=2))
    print(res)


if __name__ == "__main__":
    main()
