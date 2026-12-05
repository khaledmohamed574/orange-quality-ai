from orange_detection_tracking.tracking.line_crossing import LineCrossing


def test_horizontal_down_crossing_once_semantics():
    line = LineCrossing("horizontal", position_ratio=0.5, margin=3, crossing_direction="down")
    assert line.crosses((50.0, 248.0), (50.0, 254.0), 100, 500)


def test_vertical_crossing():
    line = LineCrossing("vertical", position_ratio=0.5, margin=3, crossing_direction="right")
    assert line.crosses((48.0, 100.0), (54.0, 100.0), 100, 200)
