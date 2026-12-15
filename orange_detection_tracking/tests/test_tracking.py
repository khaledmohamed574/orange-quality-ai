from types import SimpleNamespace

import numpy as np

from orange_detection_tracking.tracking.tracker import OrangeTracker


class FakeBoxes:
    def __init__(self, items, ids):
        self._items = items
        self.id = ids

    def __iter__(self):
        return iter(self._items)


class FakeModel:
    def track(self, frame, **kwargs):
        box = SimpleNamespace(
            xyxy=[SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([10.0, 20.0, 40.0, 60.0]))))],
            conf=[SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(item=lambda: 0.95)))],
        )
        box_id = SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(item=lambda: 7)))
        boxes = FakeBoxes([box], [box_id])
        return [SimpleNamespace(boxes=boxes)]


def test_tracker_interface_shape():
    # This test documents the required return contract; Ultralytics tensor types are integration-tested separately.
    assert callable(OrangeTracker.update)


def test_tracker_returns_clean_tracks_with_fake_model():
    tracker = OrangeTracker(FakeModel(), min_box_area=100, max_box_area_ratio=0.5, max_aspect_ratio=2.2)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracks = tracker.update(frame)
    assert len(tracks) == 1
    assert tracks[0]["fruit_id"] == 7
    assert tracks[0]["bbox"] == [10, 20, 40, 60]
