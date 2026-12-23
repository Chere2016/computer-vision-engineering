"""Fast checks on the CPU. The models are built without pretrained weights, so nothing is downloaded."""

import pytest
import torch
from torch import nn

from src.data import split_indices
from src.models import (
    count_parameters,
    freeze_all_but_head,
    head_of,
    make_model,
    set_frozen_batchnorm_to_eval,
)


def test_split_keeps_every_breed_in_both_parts_without_overlap():
    # 37 breeds with 100 photos each
    labels = [breed for breed in range(37) for _ in range(100)]
    train, val = split_indices(labels, val_share=0.1)
    assert set(train).isdisjoint(val)
    assert len(train) + len(val) == len(labels)
    # every breed has exactly 10 photos in validation
    counts = torch.bincount(torch.tensor([labels[i] for i in val]), minlength=37)
    assert counts.tolist() == [10] * 37


def test_split_is_the_same_for_the_same_seed():
    labels = [i % 5 for i in range(200)]
    assert split_indices(labels, seed=3) == split_indices(labels, seed=3)


@pytest.mark.parametrize("name", ["resnet50", "dinov2", "scratch"])
def test_every_model_gives_37_scores(name):
    model = make_model(name, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 224)).shape == (2, 37)


@pytest.mark.parametrize("name", ["resnet50", "dinov2"])
def test_freezing_leaves_only_the_head_trainable(name):
    model = make_model(name, pretrained=False)
    freeze_all_but_head(model)
    assert count_parameters(model, trainable_only=True) == count_parameters(head_of(model))
    # the head is small: one linear layer
    assert count_parameters(model, trainable_only=True) < 100_000


def test_frozen_batchnorm_stops_updating_its_statistics():
    model = make_model("resnet50", pretrained=False)
    freeze_all_but_head(model)
    model.train()
    set_frozen_batchnorm_to_eval(model)
    batchnorm = next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    before = batchnorm.running_mean.clone()
    model(torch.randn(2, 3, 224, 224))
    # in evaluation mode the stored mean doesn't move
    assert torch.equal(before, batchnorm.running_mean)
