import torch.nn as nn
import torchvision.models as models


def build_resnet18(num_classes=4, pretrained=True):
    """ResNet18 with ImageNet weights, final layer swapped for our 4 classes.
    Input is 3-channel (the loader converts grayscale MRI to 3ch), so the
    pretrained first conv is kept as-is — no channel adaptation needed."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model