"""Layer 1 — build data/rafce.csv + data/classes.txt from the RAF-CE release.

RAF-CE is obtained from the authors (http://whdeng.cn/RAF/model4.html) after
signing their agreement. Open its README and check the exact file names before
running. The script expects two plain-text annotation files, one line per
image, as in the other RAF releases:

    labels file : <image_name> <label_id>
    AU file     : <image_name> <au string>      e.g. "1+2+12+25"  (optional)

and a class-names file (one name per line, in label-id order). If the label
ids start at 1, pass --label-offset 1.

Split: images named train_*/test_* (RAF convention) keep their split; a
stratified validation split is carved out of train. Otherwise a stratified
70/15/15 split is made.

Optional --detect-faces: crop the largest face with OpenCV (only needed if you
use the original, non-aligned images).

RAF-CE (4549 images, 14 classes) ships three files: RAFCE_emolabel.txt,
RAFCE_AUlabel.txt (AU codes may carry L/R/B/T = left/right/bottom/top only;
these letters are ignored, the AU still counts) and RAFCE_partition.txt.

Example:
python scripts/prepare_rafce.py --images RAF-CE/images --labels RAF-CE/RAFCE_emolabel.txt \
    --aus RAF-CE/RAFCE_AUlabel.txt --partition RAF-CE/RAFCE_partition.txt --out data
"""
import argparse
from pathlib import Path

# Official RAF-CE label ids (RAFCE_emolabel.txt)
RAFCE_CLASSES = ["happily surprised", "happily disgusted", "sadly fearful", "sadly angry",
                 "sadly surprised", "sadly disgusted", "fearfully angry", "fearfully surprised",
                 "fearfully disgusted", "angrily surprised", "angrily disgusted",
                 "disgustedly surprised", "happily fearful", "happily sad"]
PARTITION = {"0": "train", "1": "test", "2": "val"}  # RAFCE_partition.txt

import cv2
import pandas as pd
from sklearn.model_selection import train_test_split


def read_two_cols(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            rows[parts[0]] = parts[1].strip()
    return rows


def find_image(images_dir: Path, name: str):
    p = images_dir / name
    if p.exists():
        return p
    stem = Path(name).stem
    for cand in images_dir.glob(stem + "*"):  # RAF aligned files use *_aligned.jpg
        return cand
    return None


def crop_face(src: Path, dst: Path, margin=0.25):
    img = cv2.imread(str(src))
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = det.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(40, 40))
    if len(faces):
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        m = int(margin * max(w, h))
        img = img[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--aus", default=None)
    ap.add_argument("--class-names", default=None, help="default: the 14 official RAF-CE classes")
    ap.add_argument("--partition", default=None, help="RAFCE_partition.txt (0 train, 1 test, 2 val)")
    ap.add_argument("--label-offset", type=int, default=0)
    ap.add_argument("--out", default="data")
    ap.add_argument("--detect-faces", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    images = Path(a.images)
    labels = read_two_cols(a.labels)
    aus = read_two_cols(a.aus) if a.aus else {}
    classes = ([l.strip() for l in Path(a.class_names).read_text(encoding="utf-8").splitlines() if l.strip()]
               if a.class_names else RAFCE_CLASSES)
    part = {k: PARTITION.get(v.split()[0], "") for k, v in read_two_cols(a.partition).items()} if a.partition else {}

    rows, missing = [], 0
    for name, lab in labels.items():
        p = find_image(images, name)
        if p is None:
            missing += 1
            continue
        if a.detect_faces:
            dst = out / "faces" / p.name
            crop_face(p, dst)
            p = dst
        split = part.get(name) or ("test" if name.startswith("test") else ("train" if name.startswith("train") else ""))
        rows.append({"path": str(p.resolve()), "label": int(lab) - a.label_offset,
                     "split": split, "aus": aus.get(name, "")})
    df = pd.DataFrame(rows)
    assert df["label"].between(0, len(classes) - 1).all(), "label ids do not match classes.txt"

    if (df["split"] == "").all():
        tr, te = train_test_split(df.index, test_size=0.15, stratify=df["label"], random_state=a.seed)
        df.loc[te, "split"] = "test"
        df.loc[tr, "split"] = "train"
    if not (df["split"] == "val").any():  # no official validation split -> carve one out of train
        tr = df.index[df["split"] == "train"]
        tr_idx, va_idx = train_test_split(tr, test_size=0.15, stratify=df.loc[tr, "label"], random_state=a.seed)
        df.loc[va_idx, "split"] = "val"

    df.to_csv(out / "rafce.csv", index=False)
    (out / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    print(f"{len(df)} images, {missing} missing, {(df['aus'] != '').mean():.0%} with AUs")
    print(pd.crosstab(df["label"].map(lambda i: classes[i]), df["split"]))


if __name__ == "__main__":
    main()
