import torch

from orange_classification.src.model import count_parameters, create_resnet18


def test_resnet18_five_class_output_shape():
    model = create_resnet18(num_classes=5, pretrained=False)
    output = model(torch.zeros(2, 3, 224, 224))
    assert output.shape == (2, 5)


def test_resnet18_parameter_counts_exist():
    model = create_resnet18(num_classes=5, pretrained=False)
    trainable, total = count_parameters(model)
    assert trainable == total
    assert total > 0
