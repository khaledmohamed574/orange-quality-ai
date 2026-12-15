from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from orange_detection_tracking.detection.class_filter import filter_detection_boxes
from orange_detection_tracking.detection.detector import OrangeDetector
from orange_detection_tracking.integration.freshguard_client import FreshGuardClient, FreshGuardError
from orange_detection_tracking.main import OrangeTrackingSystem
from orange_detection_tracking.paths import (
    REPO_ROOT,
    default_classifier_checkpoint,
    default_line_config,
    default_quality_mapping_config,
    default_tracking_config,
)
from orange_detection_tracking.quality import get_cached_classifier
from orange_detection_tracking.quality.model import OrangeQualityClassifier
from orange_detection_tracking.tracking.line_crossing import LineCrossing
from orange_detection_tracking.tracking.tracker import OrangeTracker


YOLO_WEIGHTS = REPO_ROOT / "orange_detection_tracking" / "weights" / "yolo11n.pt"
CLF_WEIGHTS = default_classifier_checkpoint()
SAMPLE_5_ORANGES_VIDEO = REPO_ROOT / "uploads" / "03db3519-656c-4604-bf86-87635f80422f_conveyor_5_oranges.mp4"


def _make_system() -> OrangeTrackingSystem:
    return OrangeTrackingSystem(
        weights=YOLO_WEIGHTS,
        tracking_config=default_tracking_config(),
        line_config=default_line_config(),
        freshguard_config=None,
        quality_config=default_quality_mapping_config(),
        quality_weights=CLF_WEIGHTS,
    )


def _sample_orange_image(class_folder: str) -> np.ndarray:
    folder = REPO_ROOT / "orignal_data" / "dataset" / class_folder
    img_path = sorted(folder.glob("*.jpg"))[0]
    img = cv2.imread(str(img_path))
    assert img is not None
    return img


def test_single_orange_image_inspection():
    system = _make_system()
    # Test direct single-orange images (where orange occupies >25% of frame) across multiple classes
    for cls_folder, expected_cls in [
        ("fresh_orange", "fresh"),
        ("cankered_orange", "cankered"),
        ("rotten_orange", "rotten"),
        ("blackspotted_orange", "blackspotted"),
        ("green_orange", "green"),
    ]:
        orange = _sample_orange_image(cls_folder)
        res = system.inspect_image(orange)
        assert res["annotated_image"].shape == orange.shape
        assert res["summary"]["detected_count"] >= 1, f"Failed to detect {cls_folder}"
        assert res["summary"]["classified_count"] >= 1
        det = res["detections"][0]
        assert det["predicted_class"] == expected_cls
        assert 0.0 <= det["confidence"] <= 1.0
        assert len(det["bbox"]) == 4
        # Verify bounding box and label were actually drawn onto annotated_image
        assert not np.array_equal(res["annotated_image"], orange)


def test_multiple_oranges_in_one_image():
    system = _make_system()
    fresh = cv2.resize(_sample_orange_image("fresh_orange"), (150, 150))
    rotten = cv2.resize(_sample_orange_image("rotten_orange"), (150, 150))

    canvas = np.full((480, 640, 3), 245, dtype=np.uint8)
    canvas[160:310, 80:230] = fresh
    canvas[160:310, 380:530] = rotten

    res = system.inspect_image(canvas)
    assert res["summary"]["detected_count"] >= 2
    assert res["summary"]["classified_count"] >= 2
    assert res["summary"]["resnet_ms"] >= 0.0
    assert not np.array_equal(res["annotated_image"], canvas)


def test_empty_and_invalid_image_handling():
    system = _make_system()
    blank = np.zeros((320, 320, 3), dtype=np.uint8)
    res = system.inspect_image(blank)
    assert res["summary"]["detected_count"] == 0
    assert res["summary"]["classified_count"] == 0
    assert res["detections"] == []

    with pytest.raises(ValueError):
        system.inspect_image(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        system.inspect_image(np.zeros((0, 0, 3), dtype=np.uint8))


def test_low_quality_blurry_dark_image_does_not_crash():
    system = _make_system()
    orange = cv2.resize(_sample_orange_image("cankered_orange"), (160, 160))
    canvas = np.full((480, 640, 3), 200, dtype=np.uint8)
    canvas[160:320, 240:400] = orange
    # Downscale heavily + Gaussian blur + darken
    low_res = cv2.resize(cv2.GaussianBlur(canvas, (15, 15), 5.0), (320, 240))
    low_quality = cv2.resize((low_res * 0.45).astype(np.uint8), (640, 480))

    res = system.inspect_image(low_quality)
    assert res["annotated_image"].shape == low_quality.shape
    assert "total_ms" in res["summary"]


@pytest.mark.skipif(not SAMPLE_5_ORANGES_VIDEO.is_file(), reason="Sample conveyor video not present")
def test_video_multiple_oranges_and_no_duplicate_events(tmp_path):
    system = _make_system()
    result = system.run_inference(str(SAMPLE_5_ORANGES_VIDEO), output_dir=tmp_path)

    summary = result["summary"]
    assert summary["processed_frames"] == 45
    assert summary["total_detected_count"] == 5
    assert summary["total_crossed_count"] == 5
    assert summary["good_count"] + summary["bad_count"] == 5

    # Ensure no duplicate track IDs in fruits or crossed_fruits
    fruit_ids = [f["fruit_id"] for f in result["fruits"]]
    crossed_ids = [f["fruit_id"] for f in result["crossed_fruits"]]
    assert len(fruit_ids) == len(set(fruit_ids))
    assert len(crossed_ids) == len(set(crossed_ids))
    assert all(fid >= 0 for fid in fruit_ids)
    assert (tmp_path / "annotated.mp4").is_file()
    assert (tmp_path / "results.json").is_file()
    assert (tmp_path / "results.csv").is_file()


def test_overlapping_oranges_suppression_preserves_distinct_boxes():
    # Two overlapping oranges + one enclosing box covering both
    items = [
        {"bbox": [100, 100, 220, 220], "confidence": 0.85},
        {"bbox": [190, 105, 310, 225], "confidence": 0.80},
        {"bbox": [95, 95, 315, 230], "confidence": 0.75},
    ]
    kept = filter_detection_boxes(
        items,
        (480, 640, 3),
        min_box_area=100,
        max_box_area_ratio=0.5,
        max_aspect_ratio=2.2,
        suppress_enclosing=True,
    )
    assert len(kept) == 2
    assert [k["bbox"] for k in kept] == [[100, 100, 220, 220], [190, 105, 310, 225]]


def test_temporarily_lost_detections_and_repeated_line_crossings():
    system = _make_system()
    # Mock tracker sequence: track 10 crosses line, disappears for 2 frames, reappears and oscillates back/forth
    sequence = [
        [{"fruit_id": 10, "bbox": [100, 200, 200, 300], "confidence": 0.9, "class_id": 49}],
        [{"fruit_id": 10, "bbox": [100, 310, 200, 410], "confidence": 0.9, "class_id": 49}],  # crosses y=0.65*480=312
        [],  # temporarily lost
        [],  # temporarily lost
        [{"fruit_id": 10, "bbox": [100, 220, 200, 320], "confidence": 0.9, "class_id": 49}],  # moved back above line
        [{"fruit_id": 10, "bbox": [100, 320, 200, 420], "confidence": 0.9, "class_id": 49}],  # crosses line a second time
    ]
    idx = {"i": 0}

    def fake_update(_frame):
        out = sequence[idx["i"]]
        idx["i"] += 1
        return out

    system.tracker.update = fake_update
    frame = np.full((480, 640, 3), (0, 140, 255), dtype=np.uint8)
    for _ in sequence:
        system.detect_and_track(frame)

    # Must cross and classify without creating duplicate crossing entries
    assert len(system.crossed_ids) == 1
    assert len(system.crossed_fruits) == 1
    assert len(system.get_classified_fruits()) == 1
    assert system.good_count + system.bad_count == 1


def test_duplicate_and_negative_tracking_ids_deduplicated_in_tracker():
    class DupFakeModel:
        def track(self, frame, **kwargs):
            def _make_box(coords, conf_val):
                return SimpleNamespace(
                    xyxy=[SimpleNamespace(detach=lambda c=coords: SimpleNamespace(cpu=lambda c=c: SimpleNamespace(numpy=lambda c=c: np.array(c))))],
                    conf=[SimpleNamespace(detach=lambda v=conf_val: SimpleNamespace(cpu=lambda v=v: SimpleNamespace(item=lambda v=v: v)))],
                )

            def _make_id(tid):
                return SimpleNamespace(detach=lambda t=tid: SimpleNamespace(cpu=lambda t=t: SimpleNamespace(item=lambda t=t: t)))

            boxes = [_make_box([10, 10, 50, 50], 0.40), _make_box([12, 12, 52, 52], 0.92), _make_box([60, 60, 100, 100], 0.85)]
            ids = [_make_id(5), _make_id(5), _make_id(-1)]
            box_container = SimpleNamespace(id=ids)
            # Attach __iter__ on a small wrapper
            class Container:
                def __init__(self, items, id_list):
                    self._items = items
                    self.id = id_list
                def __iter__(self):
                    return iter(self._items)
            return [SimpleNamespace(boxes=Container(boxes, ids))]

    tracker = OrangeTracker(DupFakeModel(), min_box_area=100, max_box_area_ratio=0.5, max_aspect_ratio=2.2)
    tracks = tracker.update(np.zeros((480, 640, 3), dtype=np.uint8))
    assert len(tracks) == 1
    assert tracks[0]["fruit_id"] == 5
    assert tracks[0]["confidence"] == pytest.approx(0.92)


def test_missing_or_corrupt_model_weights_raise_clean_errors(tmp_path):
    missing_yolo = tmp_path / "does_not_exist.pt"
    missing_clf = tmp_path / "does_not_exist.pth"
    corrupt_clf = tmp_path / "corrupt.pth"
    corrupt_clf.write_bytes(b"not-a-pytorch-checkpoint")

    with pytest.raises(FileNotFoundError):
        OrangeDetector(missing_yolo)
    with pytest.raises(FileNotFoundError):
        OrangeQualityClassifier(missing_clf)
    with pytest.raises(RuntimeError):
        OrangeQualityClassifier(corrupt_clf)
    with pytest.raises(FileNotFoundError):
        OrangeTrackingSystem(
            weights=missing_yolo,
            tracking_config=default_tracking_config(),
            line_config=default_line_config(),
        )
    with pytest.raises(FileNotFoundError):
        OrangeTrackingSystem(
            weights=YOLO_WEIGHTS,
            tracking_config=default_tracking_config(),
            line_config=default_line_config(),
            quality_weights=missing_clf,
        )


def test_invalid_video_files_raise_runtime_error(tmp_path):
    system = _make_system()
    bad_video = tmp_path / "invalid.mp4"
    bad_video.write_bytes(b"corrupted video bytes")
    with pytest.raises(RuntimeError):
        system.run_inference(str(bad_video), output_dir=tmp_path / "out1")

    missing_video = tmp_path / "missing.mp4"
    with pytest.raises(RuntimeError):
        system.run_inference(str(missing_video), output_dir=tmp_path / "out2")


def test_backend_connection_failure_queues_without_crashing(tmp_path, monkeypatch):
    import requests

    def failing_post(*args, **kwargs):
        raise requests.ConnectionError("Simulated backend outage")

    monkeypatch.setattr("orange_detection_tracking.integration.freshguard_client.requests.post", failing_post)

    fg_cfg = tmp_path / "fg.yaml"
    fg_cfg.write_text(
        "base_url: http://127.0.0.1:59999\nline_id: 1\nproduct_type: orange\ntimeout_seconds: 0.2\n",
        encoding="utf-8",
    )
    system = OrangeTrackingSystem(
        weights=YOLO_WEIGHTS,
        tracking_config=default_tracking_config(),
        line_config=default_line_config(),
        freshguard_config=fg_cfg,
        quality_config=default_quality_mapping_config(),
        quality_weights=CLF_WEIGHTS,
    )
    # Isolate queue file to tmp_path so repo workspace stays clean
    queue_file = tmp_path / "unsent_inspections.json"
    monkeypatch.setattr(system, "_queue_path", lambda: queue_file)
    system._has_queued_inspections = False

    # Fake 3 frames with 1 orange crossing so submission runs & fails gracefully
    seq = [
        [{"fruit_id": 1, "bbox": [100, 100, 220, 220], "confidence": 0.9, "class_id": 49}],
        [{"fruit_id": 1, "bbox": [100, 150, 220, 270], "confidence": 0.9, "class_id": 49}],
        [{"fruit_id": 1, "bbox": [100, 250, 220, 370], "confidence": 0.9, "class_id": 49}],
    ]
    step = {"i": 0}
    system.tracker.update = lambda _f: seq[step["i"]] if step["i"] < len(seq) else []

    frame = np.full((480, 640, 3), (0, 140, 255), dtype=np.uint8)
    for _ in seq:
        system.detect_and_track(frame)
        step["i"] += 1

    assert system.fruit_states[1]["submitted"] is True
    assert system.fruit_states[1]["api_status"].startswith("error:")
    assert queue_file.is_file()


def test_classifier_cache_avoids_redundant_reloads():
    c1 = get_cached_classifier(CLF_WEIGHTS)
    c2 = get_cached_classifier(CLF_WEIGHTS)
    assert c1 is c2


@pytest.mark.skipif(not SAMPLE_5_ORANGES_VIDEO.is_file(), reason="Sample conveyor video not present")
def test_streamlit_video_pipeline_generates_playable_annotated_outputs(tmp_path):
    from streamlit_app import process_video_for_streamlit

    system = _make_system()
    run_out = process_video_for_streamlit(
        system=system,
        video_path=SAMPLE_5_ORANGES_VIDEO,
        output_dir=tmp_path,
        orientation="horizontal",
        position_ratio=0.65,
        crossing_direction="down",
        show_live_ui=False,
    )

    mp4_path = run_out["mp4_path"]
    webm_path = run_out["webm_path"]
    assert mp4_path.is_file() and mp4_path.stat().st_size > 0
    assert webm_path is not None and webm_path.is_file() and webm_path.stat().st_size > 0
    assert run_out["csv_path"].is_file() and run_out["csv_path"].stat().st_size > 0
    assert run_out["json_path"].is_file() and run_out["json_path"].stat().st_size > 0

    # Verify WebM has real EBML + VP8 headers and decodes all 45 annotated frames
    header_bytes = webm_path.read_bytes()[:512]
    assert header_bytes[:4] == b"\x1a\x45\xdf\xa3"
    assert b"webm" in header_bytes
    assert b"V_VP8" in header_bytes

    cap_in = cv2.VideoCapture(str(SAMPLE_5_ORANGES_VIDEO))
    cap_out = cv2.VideoCapture(str(webm_path))
    try:
        assert cap_out.isOpened()
        assert int(cap_out.get(cv2.CAP_PROP_FRAME_COUNT)) == 45
        # Compare frame #30 against input frame #30 to confirm annotations (boxes/line/labels) exist
        for _ in range(30):
            ok_in, f_in = cap_in.read()
            ok_out, f_out = cap_out.read()
        assert ok_in and ok_out
        assert f_in.shape == f_out.shape
        assert float(np.mean(np.abs(f_out.astype(np.int16) - f_in.astype(np.int16)))) > 1.0
    finally:
        cap_in.release()
        cap_out.release()

    summary = run_out["result_data"]["summary"]
    assert summary["processed_frames"] == 45
    assert summary["video_duration_seconds"] == pytest.approx(3.0, abs=0.1)
    assert summary["total_detected_count"] == 5
    assert summary["total_crossed_count"] == 5


def test_optimized_and_fallback_configs_load_and_preserve_contract():
    import yaml

    opt_cfg = yaml.safe_load(default_tracking_config().read_text(encoding="utf-8"))
    assert opt_cfg["conf_threshold"] == pytest.approx(0.08)
    assert opt_cfg["iou_threshold"] == pytest.approx(0.60)
    assert opt_cfg["max_det"] == 300

    bt_cfg = yaml.safe_load((REPO_ROOT / "orange_detection_tracking" / "configs" / "bytetrack.yaml").read_text(encoding="utf-8"))
    assert bt_cfg["track_buffer"] == 60
    assert bt_cfg["match_thresh"] == pytest.approx(0.92)
    assert bt_cfg["track_low_thresh"] == pytest.approx(0.04)

    fallback_tr = REPO_ROOT / "orange_detection_tracking" / "configs" / "tracking_baseline.yaml"
    fallback_bt = REPO_ROOT / "orange_detection_tracking" / "configs" / "bytetrack_baseline.yaml"
    assert fallback_tr.is_file() and fallback_bt.is_file()

    fallback_sys = OrangeTrackingSystem(
        weights=YOLO_WEIGHTS,
        tracking_config=fallback_tr,
        line_config=default_line_config(),
        quality_config=default_quality_mapping_config(),
        quality_weights=CLF_WEIGHTS,
    )
    assert fallback_sys.tracker.conf == pytest.approx(0.12)
    assert fallback_sys.tracker.max_det == 300


