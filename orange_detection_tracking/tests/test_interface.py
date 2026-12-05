import numpy as np

from orange_detection_tracking.utils.crop_extraction import extract_crop


def test_required_crop_output_is_bgr_numpy_array():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    crop = extract_crop(frame, [4, 4, 20, 20], padding=2)
    assert isinstance(crop, np.ndarray)
    assert crop.ndim == 3
    assert crop.shape[2] == 3
