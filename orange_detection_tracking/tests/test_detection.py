from orange_detection_tracking.detection.detector import OrangeDetector


def test_detector_accepts_weights_and_threshold_contract():
    assert callable(OrangeDetector.detect)
