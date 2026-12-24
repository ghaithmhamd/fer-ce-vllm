"""Fine-tune a Vision-LLM with LoRA to output "Expression + Explanation".

Default: Qwen2-VL-2B-Instruct, LoRA on the language model attention/MLP,
vision tower frozen. Fits a free Kaggle/Colab T4 (16 GB) in fp16.

python scripts/finetune_vlm.py --model Qwen/Qwen2-VL-2B-Instruct --out runs/qwen2vl_lora
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.au import parse_aus  # noqa: E402
from fer.data import load_classes  # noqa: E402
from fer.explain_text import build_prompt, target_answer  # noqa: E402
from fer.vlm import Collator, encode_example, load_image  # noqa: E402


class VLMSet(Dataset):
    def __init__(self, df, processor, classes, prompt):
        self.df, self.p, self.c, self.prompt = df.reset_index(drop=True), processor, classes, prompt

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        ans = target_answer(self.c[int(r.label)], parse_aus(r.aus))
        return encode_example(self.p, load_image(r.path), self.prompt, ans)


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/rafce.csv")
    ap.add_argument("--classes", default="data/classes.txt")
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--balance", action="store_true", help="oversample rare classes")
    ap.add_argument("--out", default="runs/qwen2vl_lora")
    a = ap.parse_args()

    classes = load_classes(a.classes)
    prompt = build_prompt(classes)
    df = pd.read_csv(a.csv).fillna({"aus": ""})
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if a.balance:  # oversample each class up to half of the largest one
        n = tr.label.value_counts().max() // 2
        tr = pd.concat([g.sample(max(len(g), n), replace=len(g) < n, random_state=0) for _, g in tr.groupby("label")])

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    processor = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dtype, device_map="auto")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      # language-model projections only; regex keeps the vision tower frozen
                      target_modules=r".*(language_model|model\.layers).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    pad = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    import math
    warmup = max(1, int(0.03 * math.ceil(len(tr) / (a.bs * a.grad_accum)) * a.epochs))
    args = TrainingArguments(
        output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=warmup, weight_decay=0.0,
        logging_steps=20, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        bf16=bf16, fp16=cuda and not bf16, report_to="none", remove_unused_columns=False,
        dataloader_num_workers=2, gradient_checkpointing=True,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
    )
    trainer = Trainer(model=model, args=args, data_collator=Collator(pad),
                      train_dataset=VLMSet(tr, processor, classes, prompt),
                      eval_dataset=VLMSet(va.sample(min(len(va), 400), random_state=0), processor, classes, prompt))
    trainer.train()
    model.save_pretrained(Path(a.out) / "adapter")
    processor.save_pretrained(Path(a.out) / "adapter")
    Path(a.out, "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))


if __name__ == "__main__":
    main()
