"""Convenient entry point for loading and caching the ResNet-18 quality classifier.

``OrangeTrackingSystem`` expects ``load_classifier(path)`` to return:

    (model, class_names, image_size, device)

A thread-safe cache avoids reloading ``best_model.pth`` repeatedly across video jobs.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import List, Tuple

from .model import OrangeQualityClassifier

_CLASSIFIER_CACHE: dict[tuple[str, str | None], OrangeQualityClassifier] = {}
_CACHE_LOCK = threading.Lock()


def get_cached_classifier(weights: Path | str, device: str | None = None) -> OrangeQualityClassifier:
    """Return a cached ``OrangeQualityClassifier`` instance keyed by resolved weights path and device."""
    resolved = str(Path(weights).resolve())
    key = (resolved, device)
    with _CACHE_LOCK:
        classifier = _CLASSIFIER_CACHE.get(key)
        if classifier is None:
            classifier = OrangeQualityClassifier(resolved, device=device)
            _CLASSIFIER_CACHE[key] = classifier
        return classifier


def load_classifier(weights: Path | str, device: str | None = None) -> Tuple[object, List[str], int, str]:
    """Load (or reuse from cache) the trained ResNet-18 quality classifier."""
    classifier = get_cached_classifier(weights, device=device)
    return classifier.model, list(classifier.class_names), classifier.image_size, str(classifier.device)
