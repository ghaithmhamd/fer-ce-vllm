#!/usr/bin/env bash
# Runs the whole FER-CE pipeline on RAF-CE, then packs the results into results.zip.
# Already finished runs (runs/<name>/test_metrics.json exists) are skipped, so you
# can stop it with Ctrl+C and start it again: it continues where it stopped.
#
#   conda activate ferce && cd ~/fer-ce-vllm && bash run_all.sh
#
# Total time on an RTX 5050 laptop: several hours (most of it is the Vision-LLM).
set -uo pipefail
unset PYTHONPATH
cd "$(dirname "$0")"
mkdir -p logs runs

done_run() { [ -f "runs/$1/test_metrics.json" ]; }
step() { echo; echo "=== $(date +%H:%M) $1 ==="; }

# 1) vision-only baselines, with and without CEG
for a in resnet vit swin; do
  for v in "" "_ceg"; do
    name="$a$v"
    if done_run "$name"; then echo "skip $name (done)"; continue; fi
    step "train $name"
    extra=""; [ "$v" = "_ceg" ] && extra="--ceg"
    python scripts/train_vision.py --arch "$a" $extra --out "runs/$name" 2>&1 | tee "logs/$name.log"
  done
done

# 2) best vision backbone (highest test macro-F1 without CEG) -> CEG ablation + XAI
B=$(python - <<'E'
import json, pathlib
best, arch = -1, "swin"
for a in ["resnet", "vit", "swin"]:
    p = pathlib.Path(f"runs/{a}/test_metrics.json")
    if p.exists():
        f1 = json.loads(p.read_text())["macro_f1"]
        if f1 > best: best, arch = f1, a
print(arch)
E
)
echo "best backbone: $B"
for abl in "groundonly:--lam-au 0 --lam-cf 0" "auonly:--lam-g 0 --lam-cf 0" "nocf:--lam-cf 0"; do
  tag=${abl%%:*}; args=${abl#*:}
  name="${B}_ceg_$tag"
  if done_run "$name"; then echo "skip $name (done)"; continue; fi
  step "ablation $name"
  python scripts/train_vision.py --arch "$B" --ceg $args --out "runs/$name" 2>&1 | tee "logs/$name.log"
done

# 3) CLIP zero-shot + linear probe
if ! done_run clip; then step "CLIP"; python scripts/clip_eval.py --out runs/clip 2>&1 | tee logs/clip.log; fi

# 4) Vision-LLM: zero-shot, LoRA fine-tuning, fine-tuned evaluation
if ! done_run qwen2vl_zeroshot; then
  step "Qwen2-VL zero-shot"
  python scripts/eval_vlm.py --out runs/qwen2vl_zeroshot --faith-n 100 2>&1 | tee logs/qwen2vl_zeroshot.log
fi
if [ ! -d runs/qwen2vl_lora/adapter ]; then
  step "Qwen2-VL LoRA fine-tuning"
  python scripts/finetune_vlm.py --bs 1 --grad-accum 16 --balance --out runs/qwen2vl_lora 2>&1 | tee logs/qwen2vl_lora_train.log
fi
if ! done_run qwen2vl_lora; then
  step "Qwen2-VL LoRA evaluation"
  python scripts/eval_vlm.py --adapter runs/qwen2vl_lora/adapter --out runs/qwen2vl_lora --faith-n 100 2>&1 | tee logs/qwen2vl_lora_eval.log
fi

# 5) XAI figures + results table
step "XAI + results"
python scripts/make_xai.py --ckpt "runs/$B/best.pt" --out "runs/$B/xai" 2>&1 | tail -2
python scripts/make_xai.py --ckpt "runs/${B}_ceg/best.pt" --out "runs/${B}_ceg/xai" 2>&1 | tail -2
python scripts/vlm_xai.py --adapter runs/qwen2vl_lora/adapter --preds runs/qwen2vl_lora/predictions.jsonl \
  --out runs/qwen2vl_lora/xai 2>&1 | tail -2
python scripts/aggregate_results.py 2>&1 | tee logs/summary.txt
python - <<'E'
import pandas as pd
from fer.data import load_classes, class_distribution
class_distribution("data/rafce.csv", load_classes("data/classes.txt")).to_csv("report/results/class_distribution.csv")
E

# 6) pack everything for the report (metrics, figures, a few explanations; no model weights)
rm -f results.zip
zip -qr results.zip report/results logs runs/*/test_metrics.json runs/*/history.json runs/*/xai runs/*/sanity.json \
  runs/qwen2vl_*/predictions.jsonl 2>/dev/null
step "DONE -> $(pwd)/results.zip  (upload this file to the chat)"
