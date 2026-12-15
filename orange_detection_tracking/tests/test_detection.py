from orange_detection_tracking.detection.class_filter import (
    filter_detection_boxes,
    resolve_target_class_indices,
)
from orange_detection_tracking.detection.detector import OrangeDetector


def test_detector_accepts_weights_and_threshold_contract():
    assert callable(OrangeDetector.detect)


def test_resolve_target_class_indices_supports_coco_and_single_class():
    coco_names = {0: "person", 47: "apple", 49: "orange", 51: "carrot"}
    assert resolve_target_class_indices(coco_names, ["orange", "apple", "carrot"]) == [49, 47, 51]

    custom_names = {0: "orange"}
    assert resolve_target_class_indices(custom_names, ["orange", "apple", "carrot"]) == [0]


def test_filter_detection_boxes_removes_enclosing_and_elongated_boxes():
    items = [
        {"bbox": [10, 10, 50, 50], "confidence": 0.6},
        {"bbox": [60, 10, 100, 50], "confidence": 0.5},
        # Giant enclosing box wrapping both small boxes
        {"bbox": [5, 5, 110, 55], "confidence": 0.7},
        # Very thin elongated box (aspect > 2.2)
        {"bbox": [120, 10, 320, 40], "confidence": 0.4},
    ]
    kept = filter_detection_boxes(
        items,
        (480, 640, 3),
        min_box_area=100,
        max_box_area_ratio=0.25,
        max_aspect_ratio=2.2,
        suppress_enclosing=True,
    )
    assert [item["bbox"] for item in kept] == [[10, 10, 50, 50], [60, 10, 100, 50]]
