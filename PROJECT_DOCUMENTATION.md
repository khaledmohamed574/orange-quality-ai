# Orange AI Project — Documentation

## 1. Project Overview

Orange AI is an inspection system for detecting, tracking, and classifying oranges through images and conveyor video streams.

The system consists of:

- Orange detection using YOLO
- Object tracking using ByteTrack
- Virtual sorting-line crossing detection
- Five-class orange quality classification using ResNet18
- Optional quality/inspection integration with an external backend
- Streamlit, HTML, and FastAPI-based user interfaces

## 2. Main Components

### 2.1 Orange Detection and Tracking

The detection and tracking pipeline is implemented in:

- `orange_detection_tracking/main.py`
- `orange_detection_tracking/detection/`
- `orange_detection_tracking/tracking/`
- `orange_detection_tracking/quality/`
- `orange_detection_tracking/utils/`

The pipeline performs:

1. Orange detection from a video frame.
2. Tracking of each detected orange.
3. Virtual-line crossing detection.
4. Crop extraction after crossing.
5. Quality classification of the extracted crop.
6. Annotated frame/video and result generation.

### 2.2 Quality Classification

The classification component is implemented under:

- `orange_classification/`
- `orange_classification/src/model.py`
- `orange_classification/src/train.py`
- `orange_classification/src/evaluate.py`
- `orange_classification/src/inference.py`

Supported classes:

- `fresh`
- `green`
- `cankered`
- `rotten`
- `blackspotted`

The model architecture is ResNet18 with a five-class output layer.

## 3. Dataset

The original dataset is stored under:

```text
orignal_data/dataset/
```

Each quality class has a separate folder:

```text
blackspotted_orange/
cankered_orange/
fresh_orange/
green_orange/
rotten_orange/
```

Split information is stored in:

```text
orange_classification/dataset/split_manifest.json
```

The project uses a fixed 70/15/15 split:

- 10,500 training images
- 2,250 validation images
- 2,250 test images

## 4. Final Training Configuration

The training configuration is located at:

```text
orange_classification/config/config.yaml
```

Important settings:

- Image size: 224 × 224
- Batch size: 32
- Stage 1: 5 feature-extraction epochs
- Stage 2: 25 fine-tuning epochs
- Device used: CPU
- Architecture: ResNet18
- Optimizer: AdamW
- Validation-based checkpoint selection

Final checkpoint:

```text
orange_classification/models/best_model.pth
```

Training history:

```text
orange_classification/reports/training_history.json
orange_classification/reports/training_history.csv
```

## 5. Final Model Results

The retrained model was evaluated on the test split.

- Test images: 2,250
- Test accuracy: 99.9556%
- Misclassified images: 1
- Macro precision: 99.9557%
- Macro recall: 99.9556%
- Macro F1-score: 99.9556%

Per-class results:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| fresh | 100.00% | 100.00% | 100.00% | 450 |
| green | 100.00% | 100.00% | 100.00% | 450 |
| cankered | 100.00% | 99.78% | 99.89% | 450 |
| rotten | 100.00% | 100.00% | 100.00% | 450 |
| blackspotted | 99.78% | 100.00% | 99.89% | 450 |

The one misclassified test image was a `cankered_orange` image predicted as `blackspotted`.

Final evaluation files:

```text
orange_classification/reports/final_test_evaluation/classification_report.json
orange_classification/reports/final_test_evaluation/confusion_matrix.png
orange_classification/reports/final_test_evaluation/evaluation_summary.md
orange_classification/reports/final_test_evaluation/misclassified_samples.json
orange_classification/reports/final_test_evaluation/misclassified_samples/
```

## 6. Image Inference

Run image prediction using:

```powershell
& ".venv311\Scripts\python.exe" -m orange_classification.main predict --image "PATH_TO_IMAGE.jpg"
```

The inference result includes:

- Predicted quality class
- Confidence value
- Class probabilities
- Size category, when supplied by the pipeline

## 7. Video Processing Pipeline

The video pipeline:

1. Opens an uploaded video or webcam stream.
2. Reads frames sequentially.
3. Runs YOLO orange detection.
4. Runs ByteTrack tracking.
5. Updates fruit positions and IDs.
6. Detects virtual sorting-line crossings.
7. Extracts orange crops.
8. Runs the ResNet18 quality classifier once when a fruit crosses and is eligible for classification.
9. Writes an annotated MP4 video.
10. Writes JSON and CSV summaries.

Main output files:

```text
annotated.mp4
results.json
results.csv
```

## 8. External API Integration

The project supports external FastAPI integration through these endpoints:

```text
POST /process_video
GET  /status/{job_id}
GET  /output/{job_id}/{filename}
```

The Streamlit and HTML interfaces accept an external backend URL and poll the status endpoint until processing completes.

Default backend URL:

```text
http://localhost:8000
```

## 9. Streamlit Interface

The local Streamlit interface is:

```text
streamlit_app.py
```

Run it with:

```powershell
& ".venv311\Scripts\python.exe" -m streamlit run streamlit_app.py
```

Features:

- Video upload
- Webcam source option
- Frame-by-frame detection
- Progress display
- Fresh/defective counts
- Annotated video preview
- JSON and CSV result generation

## 10. HTML Interface

HTML interfaces are located in:

```text
frontend/index.html
frontend/dashboard.html
```

They provide browser-based access to external video processing APIs.

## 11. FastAPI Entry Points

The project includes FastAPI entry points under:

```text
backend/app.py
```

Run the existing API service with:

```powershell
& ".venv311\Scripts\python.exe" -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

For the separate FastAPI/Streamlit prototype flow, use:

```powershell
& ".venv311\Scripts\python.exe" -m streamlit run app.py
```

## 12. Dependencies

Main dependencies include:

- Python 3.11
- PyTorch
- torchvision
- Ultralytics YOLO
- OpenCV
- NumPy
- Streamlit
- FastAPI
- Requests
- scikit-learn
- matplotlib
- seaborn
- PyYAML
- pandas

Install dependencies:

```powershell
& ".venv311\Scripts\python.exe" -m pip install -r requirements.txt
```

## 13. Testing

Run the complete test suite:

```powershell
& ".venv311\Scripts\python.exe" -m pytest -q
```

The project currently passes 23 tests.

## 14. Retraining

Inspect and rebuild the dataset split:

```powershell
& ".venv311\Scripts\python.exe" -m orange_classification.main inspect --source orignal_data/dataset --output orange_classification/reports/dataset_report.json
& ".venv311\Scripts\python.exe" -m orange_classification.main prepare --source orignal_data/dataset --manifest orange_classification/dataset/split_manifest.json --seed 42
```

Train the model:

```powershell
& ".venv311\Scripts\python.exe" -m orange_classification.main train --config orange_classification/config/config.yaml
```

Evaluate the checkpoint:

```powershell
& ".venv311\Scripts\python.exe" -m orange_classification.main evaluate --model orange_classification/models/best_model.pth
```

## 15. Model Limitations

- YOLO detection currently uses a prototype COCO-weight based detector configuration unless replaced with a dedicated orange-trained detector.
- Video quality depends on resolution, frame rate, codec, lighting, camera position, and tracking stability.
- One test misclassification remains between `cankered` and `blackspotted`.
- The quality classifier should be retrained periodically with real production data for further robustness.

## 16. Project Outputs

Generated runtime folders:

```text
uploads/
outputs/
testing_outputs/
```

Generated result folders include annotated MP4 files, JSON summaries, CSV summaries, and misclassified image samples.

## 17. Summary

The project is a complete orange inspection prototype combining:

- YOLO orange detection
- ByteTrack tracking
- Virtual sorting-line counting
- ResNet18 quality classification
- Video annotation
- JSON/CSV reporting
- External API integration
- Streamlit and HTML dashboards

The final classification model achieved 99.9556% test accuracy on 2,250 test images.
