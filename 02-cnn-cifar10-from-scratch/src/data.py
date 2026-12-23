"""CIFAR-10 data: download, transforms with or without augmentation, and the three loaders.

CIFAR-10 has 60,000 small colour photos (32 x 32 pixels) in 10 classes: 50,000 for training and
10,000 for the final test. We keep 5,000 of the training photos aside as a validation set, to watch
the model during training. The test set is used once, at the very end.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# the 10 classes, in the order of the labels 0 to 9
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
# the average and spread of each colour channel over the training photos; used to centre the inputs
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
# how many training photos are kept aside for validation
VAL_SIZE = 5000


def make_transform(augment):
    """The steps applied to each photo before it goes into the network."""
    steps = []
    if augment:
        steps += [
            # pad 4 pixels on each side (mirroring the border), then cut a random 32 x 32 window:
            # the object moves a little, so the network learns that position doesn't matter
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            # mirror left-right half of the time: a cat facing left is still a cat
            transforms.RandomHorizontalFlip(),
        ]
    steps += [
        # from a picture with values 0-255 to a tensor (channels, height, width) with values 0-1
        transforms.ToTensor(),
        # centre each channel around 0 with spread 1: training is faster and more stable
        transforms.Normalize(MEAN, STD),
    ]
    return transforms.Compose(steps)


def loaders(data_dir, augment, batch_size=128, seed=0, workers=4):
    """The train, validation and test loaders. Only the training photos are augmented."""
    data_dir = Path(data_dir)
    # two views of the same 50,000 training photos: one with augmentation, one without
    train_view = datasets.CIFAR10(data_dir, train=True, download=True, transform=make_transform(augment))
    plain_view = datasets.CIFAR10(data_dir, train=True, download=True, transform=make_transform(False))
    test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=make_transform(False))
    # the same random split for every run with the same seed
    order = torch.randperm(len(train_view), generator=torch.Generator().manual_seed(seed)).tolist()
    train_set, val_set = Subset(train_view, order[VAL_SIZE:]), Subset(plain_view, order[:VAL_SIZE])
    # pin_memory speeds up copies to the GPU; workers prepare batches in parallel on the CPU
    options = {"batch_size": batch_size, "num_workers": workers, "pin_memory": True}
    return (
        DataLoader(train_set, shuffle=True, drop_last=True, persistent_workers=workers > 0, **options),
        DataLoader(val_set, shuffle=False, **options),
        DataLoader(test_set, shuffle=False, **options),
    )


def to_picture(tensor):
    """Undo the normalisation, for showing a photo: (3, 32, 32) tensor -> (32, 32, 3) array, values 0-1."""
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    return (tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
