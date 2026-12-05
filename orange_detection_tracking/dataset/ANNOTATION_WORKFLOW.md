# Orange Instance Annotation Workflow

The classification dataset in `orignal_data/dataset` is not sufficient for YOLO instance detection because it has no bounding boxes.

## Goal

Create one YOLO label file per frame for the orange class only:

- Class ID: `0`
- Class name: `orange`
- Format: `<class_id> <x_center> <y_center> <width> <height>`
- Coordinates must be normalized to `[0, 1]`

## Step 1: Extract frames

```powershell
python -m orange_detection_tracking.preprocessing.extract_video_frames --video "PATH_TO_FUTURE_VIDEO.mp4" --output orange_detection_tracking/outputs/frames --every-n 10
```

## Step 2: Annotate individual oranges

Use a local annotation tool such as LabelImg or CVAT.

Requirements:

- Draw one box around each visible orange.
- Do not draw one box around the entire group.
- Do not draw boxes around cartons, conveyor components, or shadows.
- Separate touching oranges when visually distinguishable.
- Include partially visible oranges if enough of them is visible for reliable detection.

## Step 3: Export YOLO boxes

Place data as:

```text
orange_detection_tracking/dataset/yolo/images/train
orange_detection_tracking/dataset/yolo/images/val
orange_detection_tracking/dataset/yolo/images/test
orange_detection_tracking/dataset/yolo/labels/train
orange_detection_tracking/dataset/yolo/labels/val
orange_detection_tracking/dataset/yolo/labels/test
```

Then validate:

```powershell
python -m orange_detection_tracking.preprocessing.data_validation --root orange_detection_tracking/dataset/yolo --output dataset_validation.json
```

## Important

No annotation should be guessed or generated as ground truth without manual verification. Proposed boxes may be used as drafts, but only verified annotations should enter training splits.
