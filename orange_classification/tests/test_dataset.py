import json
from pathlib import Path


def test_split_manifest_format():
    path = Path("orange_classification/dataset/split_manifest.json")
    if not path.is_file():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert set(manifest["splits"]) == {"train", "val", "test"}
