"""Vision-LLM helpers (Qwen2-VL by default; works with other HF image-text-to-text
models that have a chat template, e.g. LLaVA-1.6-hf, InternVL-hf, SmolVLM).

Architecture recap (course, ch. 2 slide 59): visual encoder -> projection ->
LLM conditioned on visual tokens + question -> generated tokens.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .au import REGION_NAMES, region_mask

IMG_SIZE = 224  # 224x224 -> 64 visual tokens for Qwen2-VL: fast and fits a T4


def load_image(path, size=IMG_SIZE) -> Image.Image:
    return Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)


def messages(prompt: str, answer: str | None = None):
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def encode_example(processor, image, prompt, answer):
    """Tokenise prompt+answer and mask the prompt part in the labels."""
    full = processor.apply_chat_template(messages(prompt, answer), tokenize=False)
    head = processor.apply_chat_template(messages(prompt), tokenize=False, add_generation_prompt=True)
    enc = processor(text=[full], images=[image], return_tensors="pt")
    n_head = processor(text=[head], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_head] = -100
    enc["labels"] = labels
    L = enc["input_ids"].shape[1]
    # sequence-aligned tensors (input_ids, attention_mask, labels, token-type ids...) -> 1-D
    return {k: (v[0] if v.dim() == 2 and v.shape[0] == 1 and v.shape[1] == L else v) for k, v in enc.items()}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        L = max(f["input_ids"].shape[0] for f in feats)
        fill = {"input_ids": self.pad_id, "labels": -100}
        out = {}
        for k in feats[0]:
            if feats[0][k].dim() == 1:  # sequence-aligned: right-pad
                out[k] = torch.stack([torch.cat([f[k], torch.full((L - f[k].shape[0],), fill.get(k, 0), dtype=f[k].dtype)])
                                      for f in feats])
            else:  # vision tensors (pixel_values, image_grid_thw, ...): concatenate
                out[k] = torch.cat([f[k] for f in feats], dim=0)
        return out


@torch.no_grad()
def generate(model, processor, image, prompt, max_new_tokens=64):
    head = processor.apply_chat_template(messages(prompt), tokenize=False, add_generation_prompt=True)
    enc = processor(text=[head], images=[image], return_tensors="pt").to(model.device)
    ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


@torch.no_grad()
def answer_logprob(model, processor, image, prompt, answer) -> float:
    """Mean log-probability of `answer` given (image, prompt): the scalar that
    region occlusion perturbs to measure what the VLM's decision relies on."""
    enc = encode_example(processor, image, prompt, answer)
    batch = {k: (v[None] if v.dim() == 1 else v) for k, v in enc.items()}
    batch = {k: v.to(model.device) for k, v in batch.items()}
    out = model(**{k: v for k, v in batch.items() if k != "labels"})
    logits = out.logits[0, :-1].float()
    tgt = batch["labels"][0, 1:]
    keep = tgt != -100
    lp = torch.log_softmax(logits[keep], -1).gather(1, tgt[keep][:, None])[:, 0]
    return float(lp.mean())


def occlude(image: Image.Image, region: str, fill=(124, 116, 104)) -> Image.Image:
    a = np.asarray(image).copy()
    m = region_mask(region, a.shape[0], a.shape[1]) > 0
    a[m] = fill  # ImageNet mean colour
    return Image.fromarray(a)


def region_importance(model, processor, image, prompt, answer) -> dict[str, float]:
    base = answer_logprob(model, processor, image, prompt, answer)
    return {r: base - answer_logprob(model, processor, occlude(image, r), prompt, answer) for r in REGION_NAMES}


def occlusion_heatmap(model, processor, image, prompt, answer, grid=7):
    """Patch-level occlusion map (perturbation XAI usable on any VLM)."""
    base = answer_logprob(model, processor, image, prompt, answer)
    a = np.asarray(image)
    H, W = a.shape[:2]
    hm = np.zeros((grid, grid))
    for i in range(grid):
        for j in range(grid):
            b = a.copy()
            b[i * H // grid:(i + 1) * H // grid, j * W // grid:(j + 1) * W // grid] = (124, 116, 104)
            hm[i, j] = base - answer_logprob(model, processor, Image.fromarray(b), prompt, answer)
    return hm
