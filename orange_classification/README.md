# Orange Quality Classification — ResNet18

This component performs only five-class quality classification on individual orange images.

## Classes

- fresh
- green
- cankered
- rotten
- blackspotted

## Dataset

The original dataset is kept under:

```text
orignal_data/dataset/
```

The project creates only a manifest under:

```text
orange_classification/dataset/split_manifest.json
```

It does not copy or modify original images.

Splits are stratified 70/15/15 using fixed seed 42:

- 10,500 training images
- 2,250 validation images
- 2,250 test images

No exact duplicates or corrupt images were found during inspection.

## Model

ResNet18 uses ImageNet pretrained weights for transfer learning. The final fully connected layer outputs five classes.

## Training

Stage 1 freezes the backbone and trains the final head. Stage 2 unfreezes the backbone with separate learning rates.

PowerShell:

```powershell
python -m orange_classification.src.dataset_inspection --source orignal_data/dataset --output orange_classification/reports/dataset_report.json
python -m orange_classification.src.dataset_preparation --source orignal_data/dataset --manifest orange_classification/dataset/split_manifest.json --seed 42
python -m orange_classification.src.train --config orange_classification/config/config.yaml
python -m orange_classification.src.plot_history
python -m orange_classification.src.evaluate --model orange_classification/models/best_model.pth --manifest orange_classification/dataset/split_manifest.json --reports orange_classification/reports
```

## Inference

```powershell
python -m orange_classification.src.inference --image "PATH_TO_ORANGE_CROP.jpg" --model orange_classification/models/best_model.pth
```

No checkpoint or metric is reported as valid until an actual training/evaluation run creates it.
