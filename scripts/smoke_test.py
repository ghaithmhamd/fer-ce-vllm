"""CPU smoke test on synthetic schematic faces (no download needed).

Each synthetic class is a combination of brow shape and mouth shape, so the
class evidence lives in the AU regions; a coloured corner square is a
*spurious* cue correlated with the label on train only. Used to check that the
whole pipeline runs and that CEG moves the CAM energy into the AU regions.
"""
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "smoke"
CLASSES = ["happily surprised", "sadly angry", "fearfully surprised", "happily disgusted"]
# (brow, mouth, AUs)
SPEC = [("up", "open_smile", "1+2+12+25+26"), ("down", "frown", "4+15+17"),
        ("up", "open", "1+2+5+20+26"), ("flat", "smile_nose", "9+10+12")]


def face(cls, spurious):
    W = 112
    im = Image.new("RGB", (W, W), (int(random.uniform(150, 220)),) * 3)
    d = ImageDraw.Draw(im)
    d.ellipse((8, 4, 104, 110), fill=(225, 190, 160))
    brow, mouth, _ = SPEC[cls]
    for cx in (34, 78):
        d.ellipse((cx - 7, 40, cx + 7, 50), fill=(40, 30, 30))
        dy = {"up": -6, "down": 5, "flat": 0}[brow]
        d.line((cx - 12, 30 - dy * (cx < 56), cx + 12, 30 - dy * (cx > 56)), fill=(60, 40, 30), width=3)
    if mouth == "open_smile":
        d.chord((36, 70, 76, 98), 0, 180, fill=(120, 20, 30))
    elif mouth == "frown":
        d.arc((38, 82, 74, 104), 200, 340, fill=(120, 20, 30), width=4)
    elif mouth == "open":
        d.ellipse((46, 74, 66, 100), fill=(90, 10, 20))
    else:
        d.arc((36, 66, 76, 90), 20, 160, fill=(120, 20, 30), width=4)
        d.line((50, 56, 62, 56), fill=(90, 60, 50), width=2)
    if spurious:
        d.rectangle((0, 0, 14, 14), fill=[(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)][cls])
    return im


def main():
    random.seed(0)
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    for split, n in [("train", 40), ("val", 10), ("test", 12)]:
        for c in range(len(CLASSES)):
            for k in range(n):
                p = OUT / "img" / f"{split}_{c}_{k}.png"
                face(c, spurious=(split == "train" and random.random() < 0.9)).save(p)
                rows.append({"path": str(p), "label": c, "split": split, "aus": SPEC[c][2]})
    pd.DataFrame(rows).to_csv(OUT / "rafce.csv", index=False)
    (OUT / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    py = sys.executable
    common = ["--csv", str(OUT / "rafce.csv"), "--classes", str(OUT / "classes.txt"), "--no-pretrained",
              "--size", "112", "--epochs", "6", "--bs", "16", "--lr", "1e-3", "--workers", "0"]
    for arch, ceg in [("resnet-tiny", False), ("resnet-tiny", True), ("vit-tiny", True)]:
        tag = arch + ("_ceg" if ceg else "")
        cmd = [py, str(ROOT / "scripts/train_vision.py"), "--arch", arch, "--out", str(OUT / "runs" / tag)] + common
        if arch.startswith("vit"):
            cmd = [c if c != "112" else "224" for c in cmd]
        subprocess.run(cmd + (["--ceg"] if ceg else []), check=True)
    subprocess.run([py, str(ROOT / "scripts/make_xai.py"), "--ckpt", str(OUT / "runs/resnet-tiny_ceg/best.pt"),
                    "--csv", str(OUT / "rafce.csv"), "--n", "4", "--sanity-n", "8",
                    "--out", str(OUT / "runs/resnet-tiny_ceg/xai")], check=True)
    subprocess.run([py, str(ROOT / "scripts/aggregate_results.py"), "--runs", str(OUT / "runs"),
                    "--classes", str(OUT / "classes.txt"), "--out", str(OUT / "results")], check=True)


if __name__ == "__main__":
    main()
