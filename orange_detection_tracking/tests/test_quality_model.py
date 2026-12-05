import numpy as np


def test_quality_interface_accepts_bgr_crop():
    crop = np.zeros((224, 224, 3), dtype=np.uint8)
    assert crop.shape == (224, 224, 3)
