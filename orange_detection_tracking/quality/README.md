# Orange Quality Classifier

This separate classifier uses the existing five-folder classification dataset.

It does not replace instance detection and must not be interpreted as orange bounding-box training.

It predicts:

- `fresh_orange`
- `green_orange`
- `blackspotted_orange`
- `cankered_orange`
- `rotten_orange`

Apply its output to individual crops produced by YOLO tracker detections.

```powershell
python -m orange_detection_tracking.quality.train_classifier --source orignal_data/dataset --output orange_detection_tracking/weights --epochs 20 --batch-size 32 --seed 42
```
