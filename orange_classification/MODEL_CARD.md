# Orange ResNet18 Model Card

## Status

**Training and test evaluation completed (30 / 30 epochs).**

- Architecture: ResNet18 (`fc`: 512 → 5)
- Image size: 224 × 224 (ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`)
- Classes: `fresh`, `green`, `cankered`, `rotten`, `blackspotted`
- Best checkpoint: `orange_classification/models/best_model.pth`
- Latest checkpoint: `orange_classification/models/latest_checkpoint.pth`
- Device used for training: CPU
- Stages: 5 feature-extraction epochs + 25 fine-tuning epochs (30 total)
- Best epoch: 26 (best validation loss: `0.001184`)

## Final Epoch (30) Metrics

- Train loss: `0.006380`
- Validation loss: `0.002377`
- Train accuracy: **99.84%** (`0.998381`)
- Validation accuracy: **99.96%** (`0.999556`)

## Independent Test Evaluation (2,250 Test Images)

- Overall test accuracy: **99.96%** (`2,249 / 2,250`)
- Macro avg precision: **99.96%** (`0.999557`)
- Macro avg recall: **99.96%** (`0.999556`)
- Macro avg F1-score: **99.96%** (`0.999556`)
- Misclassified images: **1** (`orignal_data\dataset\cankered_orange\cankered_orange_0166.jpg`, actual: `cankered`, predicted: `blackspotted`, confidence: `95.30%`)

### Per-Class Test Metrics

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `fresh` | 100.00% | 100.00% | 100.00% | 450 |
| `green` | 100.00% | 100.00% | 100.00% | 450 |
| `cankered` | 100.00% | 99.78% | 99.89% | 450 |
| `rotten` | 100.00% | 100.00% | 100.00% | 450 |
| `blackspotted` | 99.78% | 100.00% | 99.89% | 450 |

## Reports & Viewer

- Interactive report: `orange_classification/reports/model_viewer.html`
- JSON model card: `orange_classification/reports/model_card.json`
- Classification report: `orange_classification/reports/classification_report.json`
- Confusion matrix: `orange_classification/reports/confusion_matrix.png`
- Training history: `orange_classification/reports/training_history.csv`
