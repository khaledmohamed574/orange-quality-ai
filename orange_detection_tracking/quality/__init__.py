"""Convenient entry point for loading the ResNet‑18 quality classifier.

The production code (``orange_detection_tracking.main.OrangeTrackingSystem``) expects a
function ``load_classifier(path)`` that returns a tuple:

    (model, class_names, image_size, device)

where ``model`` is a ``torch.nn.Module`` ready for inference, ``class_names`` is a list
ordered by the numeric class index, ``image_size`` matches the size used during training
(224 × 224), and ``device`` is the torch device the model resides on.

The actual implementation lives in ``orange_detection_tracking.quality.model`` as the
``OrangeQualityClassifier`` class.  This thin wrapper simply instantiates that class and
extracts the required fields.
"""

from pathlib import Path
from typing import Tuple, List

from .model import OrangeQualityClassifier


def load_classifier(weights: Path | str) -> Tuple[object, List[str], int, str]:
    """Load the trained ResNet‑18 quality classifier.

    Parameters
    ----------
    weights: Path | str
        Path to the ``.pth`` checkpoint produced by the training script.

    Returns
    -------
    tuple
        ``(model, class_names, image_size, device)`` compatible with the existing
        ``OrangeTrackingSystem.classify_crop`` implementation.
    """
    classifier = OrangeQualityClassifier(weights)
    # Model already on the appropriate device
    model = classifier.model
    # Build an ordered list of class names according to the numeric index
    class_names = [classifier.idx_to_class[i] for i in sorted(classifier.idx_to_class)]
    image_size = 224  # Fixed by the training transforms (Resize((224,224)))
    device = str(classifier.device)
    return model, class_names, image_size, device
