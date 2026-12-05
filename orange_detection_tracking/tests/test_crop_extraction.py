import numpy as np

from orange_detection_tracking.utils.crop_extraction import extract_crop


def test_extract_crop_padding_and_boundaries():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = extract_crop(frame, [95, 95, 110, 110], padding=5)
    assert crop.shape == (10, 10, 3)


def test_extract_crop_rejects_invalid_frame():
    try:
        extract_crop(np.zeros((10, 10), dtype=np.uint8), [0, 0, 5, 5])
        raise AssertionError("invalid frame should fail")
    except ValueError:
        pass
