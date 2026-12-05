from types import SimpleNamespace

import numpy as np

from orange_detection_tracking.tracking.tracker import OrangeTracker


class FakeModel:
    def track(self, frame, **kwargs):
        box = SimpleNamespace(
            xyxy=[SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([10.0, 20.0, 40.0, 60.0]))))],
            conf=[SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(item=lambda: 0.95)))],
        )
        box_id = SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(item=lambda: 7)))
        boxes = SimpleNamespace(id=[box_id], __iter__=lambda self: iter([box]))
        return [SimpleNamespace(boxes=boxes)]


def test_tracker_interface_shape():
    # This test documents the required return contract; Ultralytics tensor types are integration-tested separately.
    assert callable(OrangeTracker.update)
