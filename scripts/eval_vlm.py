"""Evaluate a Vision-LLM: zero-shot (no --adapter) or LoRA fine-tuned.

Outputs: accuracy, macro-F1, confusion matrix, BLEU-4 / ROUGE-L of the
explanations, cue precision/recall vs the annotated AU regions, and the
faithfulness score (do the regions named in the text match the regions whose
occlusion lowers the model's own answer probability?).

python scripts/eval_vlm.py --model Qwen/Qwen2-VL-2B-Instruct --out runs/qwen2vl_zeroshot
python scripts/eval_vlm.py --model Qwen/Qwen2-VL-2B-Instruct --adapter runs/qwen2vl_lora/adapter --out runs/qwen2vl_lora
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.au import parse_aus, regions_of_aus  # noqa: E402
from fer.data import load_classes  # noqa: E402
from fer.explain_text import build_prompt, parse_answer, reference_explanation  # noqa: E402
from fer.metrics import classification_report, cue_prf, faithfulness, text_scores  # noqa: E402
from fer.vlm import generate, load_image, region_importance  # noqa: E402


def main():
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/rafce.csv")
    ap.add_argument("--classes", default="data/classes.txt")
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--faith-n", type=int, default=200, help="samples for the (slower) faithfulness test")
    ap.add_argument("--out", default="runs/vlm_eval")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = load_classes(a.classes)
    prompt = build_prompt(classes)
    df = pd.read_csv(a.csv).fillna({"aus": ""})
    df = df[df.split == a.split].reset_index(drop=True)
    if a.limit:
        df = df.sample(a.limit, random_state=0).reset_index(drop=True)

    cuda = torch.cuda.is_available()
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
    processor = AutoProcessor.from_pretrained(a.adapter or a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dtype, device_map="auto")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    rows = []
    for i, r in tqdm(df.iterrows(), total=len(df)):
        img = load_image(r.path)
        txt = generate(model, processor, img, prompt)
        pred, expl = parse_answer(txt, classes)
        aus = parse_aus(r.aus)
        gt_reg = regions_of_aus(aus)
        p, rc, named = cue_prf(expl, gt_reg)
        row = {"path": r.path, "label": int(r.label), "pred": pred, "raw": txt, "explanation": expl,
               "reference": reference_explanation(classes[int(r.label)], aus),
               "cue_precision": p, "cue_recall": rc, "named_regions": sorted(named),
               "au_regions": sorted(gt_reg)}
        if i < a.faith_n and pred >= 0:
            imp = region_importance(model, processor, img, prompt, f"Expression: {classes[pred]}")
            row["region_importance"] = imp
            row["faithfulness"] = faithfulness(named, imp)
        rows.append(row)

    res = classification_report([r["label"] for r in rows], [r["pred"] for r in rows], len(classes))
    res.update(text_scores([r["explanation"] for r in rows], [r["reference"] for r in rows]))
    res["cue_precision"] = float(np.mean([r["cue_precision"] for r in rows]))
    res["cue_recall"] = float(np.mean([r["cue_recall"] for r in rows]))
    f = [r["faithfulness"] for r in rows if "faithfulness" in r]
    res["faithfulness"] = float(np.mean(f)) if f else None
    res.update({"model": a.model, "adapter": a.adapter, "n": len(rows)})
    (out / "test_metrics.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(rows).to_json(out / "predictions.jsonl", orient="records", lines=True)
    print(json.dumps({k: res[k] for k in ["accuracy", "macro_f1", "bleu4", "rougeL", "cue_recall", "faithfulness"]}))


if __name__ == "__main__":
    main()
