# FER-CE — Vision-LLM for Compound Facial Expression Recognition

Sujet 2 (Mme Khaoula Bedoui, LIMTIC): classify the 14 compound expressions of
**RAF-CE**, generate a textual explanation, and check that the explanation is
grounded in the facial regions the model actually uses.

Contribution: **Causal Emotion Grounding (CEG)**, which adds three terms to the
classification loss, using the AU annotations as partial supervision:

| term | what it enforces |
|---|---|
| `L_ground` | the class activation map of the true class puts its energy inside the facial regions of the annotated AUs |
| `L_AU` | the shared representation predicts the AUs (multi-label head) |
| `L_cf` | *intervention*: erasing the AU regions in feature space must lower the true-class logit by a margin |

For the Vision-LLM, CEG becomes an evaluation protocol. The **faithfulness score**
checks whether the regions named in the generated sentence are the ones whose
occlusion lowers the model's own answer probability.

## Pipeline

```
Layer 1  data        prepare_rafce.py  -> data/rafce.csv (+ face crop, splits, class balance)
Layer 2  models      train_vision.py   ResNet-50 / ViT-B/16 / Swin-T  (± --ceg)
                     clip_eval.py      CLIP ViT-L/14 zero-shot + linear probe
                     finetune_vlm.py   Qwen2-VL-2B + LoRA  -> "Expression: … / Explanation: …"
                     eval_vlm.py       zero-shot or fine-tuned VLM
Layer 3  XAI         make_xai.py       Grad-CAM + region occlusion + randomisation sanity check
                     vlm_xai.py        occlusion heatmap of the VLM answer
Report               aggregate_results.py -> report/results/results_table.tex + confusion matrices
App (optional)       app/streamlit_app.py  Upload -> compound emotion + explanation
```

## Metrics

Accuracy, **macro-F1** (the main metric, because the classes are imbalanced), confusion
matrix, BLEU-4 / ROUGE-L of the explanations, cue precision/recall (regions
named vs annotated AU regions), AU-energy and pointing game (CAM inside the AU
regions), and faithfulness.

## Run (Kaggle / Colab, GPU T4)

1. Request RAF-CE from the authors (http://whdeng.cn/RAF/model4.html) and upload it
   as a **private** Kaggle dataset. The license forbids redistribution.
2. Open `notebooks/fer_ce_pipeline.ipynb` and run all the cells. If your image folder name differs, adapt `--images`.

```bash
pip install -r requirements.txt
python scripts/prepare_rafce.py --images RAF-CE/images --labels RAF-CE/RAFCE_emolabel.txt \
       --aus RAF-CE/RAFCE_AUlabel.txt --partition RAF-CE/RAFCE_partition.txt --out data
python scripts/train_vision.py --arch swin --ceg --out runs/swin_ceg
python scripts/finetune_vlm.py --model Qwen/Qwen2-VL-2B-Instruct --balance --out runs/qwen2vl_lora
python scripts/eval_vlm.py --model Qwen/Qwen2-VL-2B-Instruct --adapter runs/qwen2vl_lora/adapter --out runs/qwen2vl_lora
python scripts/aggregate_results.py
```

## Smoke test (CPU, no download)

`python scripts/smoke_test.py` generates schematic synthetic faces. It then trains
ResNet-18 / ViT-Tiny from scratch, with and without CEG, and builds the XAI
figure and the results table. It only checks that the code runs. It says
nothing about performance on RAF-CE.

## Notes and limits

* RAF-CE has no free-text explanations. The reference explanation is
  generated from the annotated AUs (`fer/explain_text.py`), so BLEU/ROUGE
  measure whether the right facial cues are named, not human-like phrasing.
* The AU regions are fixed boxes on aligned faces (`fer/au.py`). Landmark-based
  regions would be more precise for non-aligned crops.
* For a ViT, the CAM is computed on the patch tokens (average pooling
  head). This is exact for the model as trained here, but differs from the
  CLS-token ViT.
