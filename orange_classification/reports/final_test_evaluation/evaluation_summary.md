# ResNet18 Test Evaluation Summary

**Status: this checkpoint is an incomplete training run.**

It is **not** a finished model. Training was configured for 5 feature-extraction epochs plus 25 fine-tuning epochs (30 total). The saved checkpoint is from **epoch 4**, which is still in the frozen-backbone (feature-extraction) stage. Fine-tuning has not started. No training history file was written because `train.py` only dumps history after the full loop finishes.

Do not treat these test numbers as final production metrics.

## Checkpoint

| Field | Value |
|---|---|
| Path | `orange_classification/models/best_model.pth` |
| Architecture | ResNet18 (`fc`: 512 → 5) |
| Checkpoint epoch | **4** |
| Best validation loss stored in checkpoint | **0.121616207394335** |
| Image size | 224 |
| Classes (index order) | fresh, green, cankered, rotten, blackspotted |
| Device used for this evaluation | CPU (`torch 2.11.0+cpu`, CUDA unavailable) |
| Checkpoint modified | No |

## Evaluation protocol

| Item | Value |
|---|---|
| Split used | **test only** (`split_manifest.json` → `splits.test`) |
| Validation images used | **0** |
| Training images used | **0** |
| Test images | 2250 (450 per class) |
| Missing test files | 0 |
| Preprocessing | `eval_transform(224)`: resize, ImageNet mean/std |
| Inference | `torch.inference_mode()`, argmax over softmax |
| Evaluator | `python -m orange_classification.src.evaluate` |

## Overall test metrics (measured)

| Metric | Value |
|---|---|
| Test accuracy | **0.9688888888888889** (2180 / 2250) |
| Macro precision | **0.9694485585470872** |
| Macro recall | **0.968888888888889** |
| Macro F1 | **0.9687662954791036** |
| Weighted precision | **0.9694485585470872** |
| Weighted recall | **0.9688888888888889** |
| Weighted F1 | **0.9687662954791039** |
| Misclassified | 70 |

## Per-class metrics (test)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| fresh | 0.9572649572649573 | 0.9955555555555555 | 0.9760348583877996 | 450 |
| green | 0.9846827133479212 | 1.0 | 0.9922822491730982 | 450 |
| cankered | 0.9596412556053812 | 0.9511111111111111 | 0.9553571428571429 | 450 |
| rotten | 0.9976019184652278 | 0.9244444444444444 | 0.9596309111880046 | 450 |
| blackspotted | 0.948051948051948 | 0.9733333333333334 | 0.9605263157894737 | 450 |

## Confusion matrix

Rows = actual, columns = predicted, class order `[fresh, green, cankered, rotten, blackspotted]`.

```
               pred_fresh  pred_green  pred_cankered  pred_rotten  pred_blackspotted
actual_fresh          448           0              0            1                  1
actual_green            0         450              0            0                  0
actual_cankered         7           7            428            0                  8
actual_rotten          12           0              7          416                 15
actual_blackspotted     1           0             11            0                438
```

Largest error modes on this test split:

- rotten → blackspotted (15) and rotten → fresh (12)
- blackspotted → cankered (11)
- cankered → blackspotted (8), cankered → fresh (7), cankered → green (7)

`green` had 0 errors on the 450 test images.

## Artifacts

- `classification_report.json`
- `confusion_matrix.png`
- `evaluation_summary.md` (this file)
- `misclassified_samples.json` and `misclassified_samples/` (written by the existing evaluator; not requested but produced by the same run)

## Compatibility check (before evaluation)

- `load_state_dict(..., strict=True)`: no missing keys, no unexpected keys
- Test-split class names match checkpoint class names after folder canonicalization
- Checkpoint was not overwritten
