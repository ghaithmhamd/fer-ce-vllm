"""Collect runs/*/test_metrics.json into one comparison table (CSV + LaTeX)
and plot confusion matrices. The LaTeX table is \\input by the report.

python scripts/aggregate_results.py --runs runs --classes data/classes.txt --out report/results
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fer.data import load_classes  # noqa: E402


def fmt(v, pct=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"{100 * v:.1f}" if pct else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--classes", default="data/classes.txt")
    ap.add_argument("--out", default="report/results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = load_classes(a.classes)

    rows = []
    for f in sorted(Path(a.runs).glob("*/test_metrics.json")):
        m = json.loads(f.read_text())
        name = f.parent.name
        entries = [(name + "/" + k, v) for k, v in m.items() if isinstance(v, dict) and "accuracy" in v] or [(name, m)]
        for n, r in entries:
            rows.append({"run": n, "acc": r["accuracy"], "mean_class_acc": r.get("mean_class_acc"), "macro_f1": r["macro_f1"],
                         "au_energy": r.get("au_energy"), "pointing": r.get("pointing_game"),
                         "bleu4": r.get("bleu4"), "rougeL": r.get("rougeL"),
                         "cue_recall": r.get("cue_recall"), "faithfulness": r.get("faithfulness")})
            cm = np.array(r["confusion_matrix"], dtype=float)
            cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(classes)), classes, rotation=70, fontsize=7)
            ax.set_yticks(range(len(classes)), classes, fontsize=7)
            for i in range(len(classes)):
                for j in range(len(classes)):
                    if cm[i, j]:
                        ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=5,
                                color="white" if cmn[i, j] > .5 else "black")
            ax.set_xlabel("predicted"); ax.set_ylabel("ground truth"); ax.set_title(n)
            plt.tight_layout()
            plt.savefig(out / f"cm_{n.replace('/', '_')}.png", dpi=150)
            plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    lines = [r"\begin{tabular}{lccccccccc}", r"\toprule",
             r"Modèle & Acc. & Acc. moy. classe & F1 macro & Énergie AU & Pointing & BLEU-4 & ROUGE-L & Rappel indices & Fidélité \\",
             r"\midrule"]
    for r in rows:
        lines.append(" & ".join([r["run"].replace("_", r"\_"), fmt(r["acc"]), fmt(r["mean_class_acc"]), fmt(r["macro_f1"]), fmt(r["au_energy"]),
                                 fmt(r["pointing"]), fmt(r["bleu4"]), fmt(r["rougeL"]), fmt(r["cue_recall"]),
                                 fmt(r["faithfulness"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "results_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
