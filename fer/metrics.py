"""Metrics: classification, text quality, grounding / faithfulness."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .au import REGION_NAMES, regions_in_text


def classification_report(y_true, y_pred, n_classes):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    valid = y_pred >= 0  # -1 = VLM answer could not be parsed (counted as wrong)
    yp = np.where(valid, y_pred, (y_true + 1) % n_classes)
    return {
        "accuracy": float(accuracy_score(y_true, yp)),
        # mean of the confusion-matrix diagonal = mean per-class recall ("Diag." in the RAF-CE paper)
        "mean_class_acc": float(np.mean([(yp[y_true == c] == c).mean() for c in np.unique(y_true)])),
        "macro_f1": float(f1_score(y_true, yp, average="macro", labels=list(range(n_classes)), zero_division=0)),
        "per_class_f1": f1_score(y_true, yp, average=None, labels=list(range(n_classes)), zero_division=0).tolist(),
        "unparsed_rate": float(1 - valid.mean()),
        "confusion_matrix": confusion_matrix(y_true, yp, labels=list(range(n_classes))).tolist(),
    }


def text_scores(hyps: list[str], refs: list[str]) -> dict:
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    from rouge_score import rouge_scorer

    tok = lambda s: s.lower().replace(",", " ").replace(".", " ").replace(":", " ").split()
    bleu = corpus_bleu([[tok(r)] for r in refs], [tok(h) for h in hyps],
                       smoothing_function=SmoothingFunction().method1)
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rl = np.mean([sc.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)]) if hyps else 0.0
    return {"bleu4": float(bleu), "rougeL": float(rl)}


def cue_prf(text: str, gt_regions: set[str]):
    """Precision / recall of the facial regions named in the text vs the AU regions."""
    pred = regions_in_text(text)
    tp = len(pred & gt_regions)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gt_regions) if gt_regions else 0.0
    return p, r, pred


def pointing_game(cam: np.ndarray, region_mask: np.ndarray) -> float:
    """1 if the CAM maximum falls inside the AU prior region."""
    i = np.unravel_index(np.argmax(cam), cam.shape)
    return float(region_mask[i] > 0)


def energy_in_region(cam: np.ndarray, region_mask: np.ndarray) -> float:
    c = np.maximum(cam, 0)
    return float((c * region_mask).sum() / (c.sum() + 1e-8))


def faithfulness(mentioned: set[str], importance: dict[str, float], k: int | None = None) -> float:
    """Faithfulness of a textual explanation.

    importance: region -> drop of the predicted-class score when the region is
    occluded (measured on the model itself). The explanation is faithful when
    the regions it mentions are the ones whose removal hurts the prediction.
    Score = fraction of mentioned regions that are in the top-k most important
    regions (k = number of mentioned regions). 0 if nothing is mentioned.
    """
    if not mentioned:
        return 0.0
    k = k or len(mentioned)
    top = sorted(importance, key=lambda r: -importance[r])[:k]
    return len(set(top) & mentioned) / len(mentioned)


__all__ = ["classification_report", "text_scores", "cue_prf", "pointing_game",
           "energy_in_region", "faithfulness", "REGION_NAMES"]
