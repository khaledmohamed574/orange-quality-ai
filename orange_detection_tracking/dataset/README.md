# Dataset

Keep the original dataset outside generated training directories.

Instance detection requires per-image YOLO labels in `labels/*.txt`, where each row is:

`0 x_center y_center width height`

Coordinates are normalized to image width and height. Do not derive these boxes from classification folders; the folders describe fruit quality, not box ground truth.

The supplied 224×224 classification dataset has 15,000 images and no annotations. It cannot be used alone to train instance detection.
