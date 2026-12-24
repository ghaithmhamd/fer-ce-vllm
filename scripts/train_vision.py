"""Vision-only baselines (ResNet / ViT / Swin), with or without CEG.

python scripts/train_vision.py --arch resnet --out runs/resnet
python scripts/train_vision.py --arch swin --ceg --out runs/swin_ceg
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.ceg import ceg_loss  # noqa: E402
from fer.data import FERCEDataset, class_weights, load_classes  # noqa: E402
from fer.metrics import classification_report, energy_in_region, pointing_game  # noqa: E402
from fer.models import FERModel  # noqa: E402


@torch.no_grad()
def evaluate(model, loader, n_classes, device):
    model.eval()
    ys, ps, loss, n = [], [], 0.0, 0
    ground, point = [], []
    for b in loader:
        x, y = b["image"].to(device), b["label"].to(device)
        out = model(x, return_cam=True)
        loss += F.cross_entropy(out["logits"], y, reduction="sum").item()
        n += len(y)
        pred = out["logits"].argmax(1)
        ys += y.tolist()
        ps += pred.tolist()
        cam = out["cam"][torch.arange(len(y)), pred].relu().cpu().numpy()
        for c, m, h in zip(cam, b["au_mask"].numpy(), b["has_au"].numpy()):
            if h:
                mm = torch.nn.functional.interpolate(torch.tensor(m)[None, None], size=c.shape, mode="nearest")[0, 0].numpy()
                ground.append(energy_in_region(c, mm))
                point.append(pointing_game(c, mm))
    rep = classification_report(ys, ps, n_classes)
    rep["val_loss"] = loss / max(n, 1)
    rep["au_energy"] = float(np.mean(ground)) if ground else None
    rep["pointing_game"] = float(np.mean(point)) if point else None
    return rep, ys, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/rafce.csv")
    ap.add_argument("--classes", default="data/classes.txt")
    ap.add_argument("--root", default=".")
    ap.add_argument("--arch", default="resnet")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--weighting", default="sqrt", choices=["none", "sqrt", "inv"],
                    help="class weights in the CE loss (sqrt = softened inverse frequency)")
    ap.add_argument("--ceg", action="store_true", help="enable Causal Emotion Grounding")
    ap.add_argument("--lam-g", type=float, default=0.5)
    ap.add_argument("--lam-au", type=float, default=0.5)
    ap.add_argument("--lam-cf", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N steps/epoch")
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = load_classes(a.classes)
    C = len(classes)

    model = FERModel(a.arch, C, pretrained=not a.no_pretrained).to(device)
    with torch.no_grad():
        g = model.feature_map(torch.zeros(1, 3, a.size, a.size, device=device)).shape[-1]
    tr = FERCEDataset(a.csv, "train", a.root, a.size, mask_grid=g)
    va = FERCEDataset(a.csv, "val", a.root, a.size, mask_grid=g)
    te = FERCEDataset(a.csv, "test", a.root, a.size, mask_grid=g)
    dl = lambda d, s: DataLoader(d, batch_size=a.bs, shuffle=s, num_workers=a.workers, pin_memory=True)
    tr_dl, va_dl, te_dl = dl(tr, True), dl(va, False), dl(te, False)

    w = class_weights(tr.df["label"], C, a.weighting).to(device)
    print("class weights:", [round(x, 2) for x in w.tolist()])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * (min(len(tr_dl), a.max_steps) if a.max_steps else len(tr_dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    lam = (a.lam_g, a.lam_au, a.lam_cf) if a.ceg else (0.0, 0.0, 0.0)

    history, best = [], -1.0
    for ep in range(a.epochs):
        model.train()
        t0, agg, nb, correct, seen = time.time(), {}, 0, 0, 0
        for i, b in enumerate(tr_dl):
            if a.max_steps and i >= a.max_steps:
                break
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast(device_type=device, enabled=device == "cuda", dtype=torch.float16):
                o = model(b["image"], return_cam=a.ceg)
            o = {k: v.float() for k, v in o.items()}
            loss, logs = ceg_loss(o, b, model, w, *lam)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            nb += 1
            correct += (o["logits"].argmax(1) == b["label"]).sum().item()
            seen += len(b["label"])
            for k, v in logs.items():
                agg[k] = agg.get(k, 0) + v
        rep, _, _ = evaluate(model, va_dl, C, device)
        row = {"epoch": ep + 1, **{f"train_{k}": v / max(nb, 1) for k, v in agg.items()},
               "train_acc": correct / max(seen, 1), "val_loss": rep["val_loss"], "val_acc": rep["accuracy"],
               "val_mean_class_acc": rep["mean_class_acc"], "val_macro_f1": rep["macro_f1"],
               "val_au_energy": rep["au_energy"], "time_s": time.time() - t0}
        history.append(row)
        print(json.dumps(row))
        if rep["macro_f1"] > best:  # model selection on macro-F1 (imbalanced classes)
            best = rep["macro_f1"]
            torch.save({"state": model.state_dict(), "arch": a.arch, "classes": classes, "size": a.size}, out / "best.pt")

    ck = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ck["state"])
    rep, ys, ps = evaluate(model, te_dl, C, device)
    rep.update({"arch": a.arch, "backbone": model.name, "ceg": a.ceg, "lambdas": lam, "weighting": a.weighting,
                "params_M": sum(p.numel() for p in model.parameters()) / 1e6})
    (out / "test_metrics.json").write_text(json.dumps(rep, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    np.save(out / "test_preds.npy", np.array([ys, ps]))
    print("TEST", json.dumps({k: rep[k] for k in ["accuracy", "mean_class_acc", "macro_f1", "au_energy", "pointing_game"]}))


if __name__ == "__main__":
    main()
