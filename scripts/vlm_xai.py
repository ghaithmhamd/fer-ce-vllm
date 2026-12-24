"""XAI for the Vision-LLM: occlusion heatmap of the answer probability, next to
the generated explanation and the regions it names.

python scripts/vlm_xai.py --model Qwen/Qwen2-VL-2B-Instruct --adapter runs/qwen2vl_lora/adapter \
    --preds runs/qwen2vl_lora/predictions.jsonl --n 6 --out runs/qwen2vl_lora/xai
"""
import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.data import load_classes  # noqa: E402
from fer.explain_text import build_prompt  # noqa: E402
from fer.vlm import load_image, occlusion_heatmap  # noqa: E402
from fer.xai import overlay  # noqa: E402


def main():
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--classes", default="data/classes.txt")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--out", default="runs/vlm_xai")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = load_classes(a.classes)
    prompt = build_prompt(classes)
    cuda = torch.cuda.is_available()
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
    processor = AutoProcessor.from_pretrained(a.adapter or a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dtype, device_map="auto")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    df = pd.read_json(a.preds, lines=True)
    df = df[df.pred >= 0].sample(min(a.n, int((df.pred >= 0).sum())), random_state=0)
    fig, axes = plt.subplots(len(df), 2, figsize=(9, 3.2 * len(df)))
    axes = np.atleast_2d(axes)
    for row, (_, r) in zip(axes, df.iterrows()):
        img = load_image(r.path)
        hm = occlusion_heatmap(model, processor, img, prompt, f"Expression: {classes[r.pred]}", grid=a.grid)
        hm = np.maximum(hm, 0)
        hm = hm / (hm.max() + 1e-8)
        hm_up = np.asarray(Image.fromarray((hm * 255).astype(np.uint8)).resize(img.size, Image.BICUBIC)) / 255.0
        row[0].imshow(overlay(np.asarray(img) / 255.0, hm_up))
        row[0].set_title(f"GT {classes[r.label]} | pred {classes[r.pred]}", fontsize=8)
        row[0].axis("off")
        txt = "\n".join(textwrap.wrap(r.explanation, 55))
        row[1].text(0, 0.95, f"{txt}\n\nregions named: {', '.join(r.named_regions) or '-'}\n"
                    f"AU regions: {', '.join(r.au_regions) or '-'}", va="top", fontsize=8, wrap=True)
        row[1].axis("off")
    plt.tight_layout()
    plt.savefig(out / "vlm_occlusion_grid.png", dpi=130)
    print("saved", out / "vlm_occlusion_grid.png")


if __name__ == "__main__":
    main()
