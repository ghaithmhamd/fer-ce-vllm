"""Optional deliverable: Upload -> compound emotion + explanation (+ Grad-CAM).

streamlit run app/streamlit_app.py -- --ckpt runs/swin_ceg/best.pt \
    [--vlm Qwen/Qwen2-VL-2B-Instruct --adapter runs/qwen2vl_lora/adapter]
"""
import argparse
import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.data import build_transforms  # noqa: E402
from fer.explain_text import build_prompt, parse_answer  # noqa: E402
from fer.models import FERModel  # noqa: E402
from fer.xai import cam_for, denormalise, overlay  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--vlm", default=None)
ap.add_argument("--adapter", default=None)
args = ap.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def load_vision():
    ck = torch.load(args.ckpt, map_location=device)
    m = FERModel(ck["arch"], len(ck["classes"]), pretrained=False).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck["classes"], ck.get("size", 224)


@st.cache_resource
def load_vlm():
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(args.adapter or args.vlm)
    m = AutoModelForImageTextToText.from_pretrained(args.vlm, torch_dtype=torch.float16, device_map="auto")
    if args.adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, args.adapter)
    return m.eval(), proc


st.title("FER-CE — compound facial expression + explanation")
f = st.file_uploader("Upload an aligned face image", type=["jpg", "jpeg", "png"])
if f:
    img = Image.open(f).convert("RGB")
    model, classes, size = load_vision()
    x = build_transforms(size, train=False)(img).to(device)
    cam, pred, logits = cam_for(model, x)
    probs = torch.softmax(logits, 0)
    c1, c2 = st.columns(2)
    c1.image(img, caption="input", use_container_width=True)
    c2.image(overlay(denormalise(x), cam), caption=f"Grad-CAM — {classes[pred]}", use_container_width=True)
    st.subheader(f"Vision model: **{classes[pred]}** ({probs[pred]:.0%})")
    top = probs.topk(3)
    st.write({classes[i]: f"{p:.1%}" for p, i in zip(top.values.tolist(), top.indices.tolist())})
    if args.vlm:
        from fer.vlm import generate
        vm, proc = load_vlm()
        txt = generate(vm, proc, img.resize((224, 224)), build_prompt(classes))
        k, expl = parse_answer(txt, classes)
        st.subheader(f"Vision-LLM: **{classes[k] if k >= 0 else '?'}**")
        st.write(expl)
