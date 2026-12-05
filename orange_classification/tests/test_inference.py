from pathlib import Path


def test_inference_entry_points_exist():
    assert Path("orange_classification/src/inference.py").is_file()
