"""The three models compared in this lab.

- resnet50: a CNN pretrained on ImageNet (1.28 million photos, 1,000 classes). Its last layer is
  replaced by a new one with 37 outputs.
- dinov2: a vision transformer (ViT-S/14) pretrained by Meta with DINOv2, a self-supervised method:
  it learned from 142 million photos without any labels. We keep it frozen and train only a new last layer.
- scratch: the small CNN from lab 02, starting from random weights.
"""

import timm
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from src.small_cnn import SmallCNN

# the DINOv2 small model in timm; patch size 14, so a 224 x 224 photo becomes 16 x 16 = 256 patches
DINOV2_NAME = "vit_small_patch14_dinov2.lvd142m"


def make_model(name, classes=37, pretrained=True):
    """Build a model by name, with a new last layer for our classes."""
    if name == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        # the old last layer maps 2,048 features to 1,000 ImageNet classes; ours maps them to 37 breeds
        model.fc = nn.Linear(model.fc.in_features, classes)
        return model
    if name == "dinov2":
        # img_size=224: the model was trained at 518, timm adapts its position table to 224
        return timm.create_model(DINOV2_NAME, pretrained=pretrained, img_size=224, num_classes=classes)
    if name == "scratch":
        return SmallCNN(classes=classes)
    raise ValueError(f"unknown model {name!r}")


def head_of(model):
    """The new last layer: the only part trained while the rest is frozen."""
    if isinstance(model, SmallCNN):
        return model.head
    return model.fc if hasattr(model, "fc") else model.head


def freeze_all_but_head(model):
    """Stop the pretrained part from learning; only the new last layer is trained."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in head_of(model).parameters():
        parameter.requires_grad = True


def unfreeze(model):
    """Let every layer learn again."""
    for parameter in model.parameters():
        parameter.requires_grad = True


def set_frozen_batchnorm_to_eval(model):
    """Batch norm layers whose weights are frozen must also keep their stored statistics.

    In training mode, batch norm keeps updating its running mean and spread from each batch,
    even when its weights don't learn. With a frozen backbone, that slowly changes the features
    the head is learning from. A common mistake; this puts those layers back in evaluation mode.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters()):
            module.eval()


def count_parameters(model, trainable_only=False):
    """How many numbers the model has (or, with trainable_only, how many it is learning now)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


@torch.no_grad()
def predict(model, images):
    """Chances for each class (softmax of the scores) for a normalised batch."""
    model.eval()
    return torch.softmax(model(images).float(), dim=1)
