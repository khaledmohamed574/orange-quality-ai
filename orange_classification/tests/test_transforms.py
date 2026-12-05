import torch

from orange_classification.src.transforms import eval_transform, train_transform


def test_eval_transform_output_shape():
    image = torch.zeros(224, 224, 3)
    transform = eval_transform(224)
    from PIL import Image
    converted = transform(Image.fromarray(image.numpy().astype("uint8")))
    assert converted.shape == (3, 224, 224)


def test_train_transform_exists():
    assert train_transform(224) is not None
