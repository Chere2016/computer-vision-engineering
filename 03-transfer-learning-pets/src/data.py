"""Oxford-IIIT Pets: 37 breeds of cats and dogs, about 200 photos per breed.

The dataset comes in two official parts: "trainval" (3,680 photos) and "test" (3,669 photos).
get_data.py saves the photos in data/pets/images/ and lists each part in data/pets/train.csv and test.csv.
We cut trainval into train (90%) and validation (10%), with the same share of every breed in both.
The test part is used once, at the very end.
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

# the average and spread of each colour channel over ImageNet: the pretrained models expect these
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# the photo size all three models are trained at
SIZE = 224
# the 37 breeds in the order of the labels 0 to 36 (12 cats and 25 dogs, alphabetical)
BREEDS = [
    "abyssinian", "american_bulldog", "american_pit_bull_terrier", "basset_hound", "beagle", "bengal",
    "birman", "bombay", "boxer", "british_shorthair", "chihuahua", "egyptian_mau", "english_cocker_spaniel",
    "english_setter", "german_shorthaired", "great_pyrenees", "havanese", "japanese_chin", "keeshond",
    "leonberger", "maine_coon", "miniature_pinscher", "newfoundland", "persian", "pomeranian", "pug",
    "ragdoll", "russian_blue", "saint_bernard", "samoyed", "scottish_terrier", "shiba_inu", "siamese",
    "sphynx", "staffordshire_bull_terrier", "wheaten_terrier", "yorkshire_terrier",
]  # fmt: skip


def make_transform(train):
    """The steps applied to each photo. Training photos get random changes; the others don't."""
    if train:
        steps = [
            # a random part of the photo (at least 35% of it), resized to 224 x 224:
            # the pet is seen bigger, smaller and moved, so the model can't rely on its exact place
            transforms.RandomResizedCrop(SIZE, scale=(0.35, 1.0)),
            # mirror half of the time
            transforms.RandomHorizontalFlip(),
            # small random changes in brightness, contrast and saturation, like different lighting
            transforms.ColorJitter(0.2, 0.2, 0.2),
        ]
    else:
        # the shorter side to 256 pixels, then the middle 224 x 224: the usual way to evaluate
        steps = [transforms.Resize(256), transforms.CenterCrop(SIZE)]
    # to a tensor with values 0-1, then centred like ImageNet
    return transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class Pets(Dataset):
    """One official part of the dataset: gives (photo after the transform, label) for each index."""

    def __init__(self, data_dir, split, transform):
        self.folder = Path(data_dir) / "pets" / "images"
        table = pd.read_csv(Path(data_dir) / "pets" / f"{split}.csv")
        self.ids, self.labels = table["image_id"].tolist(), table["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        # convert("RGB"): a few photos are grey or have a transparency channel
        picture = Image.open(self.folder / f"{self.ids[index]}.jpg").convert("RGB")
        return self.transform(picture), self.labels[index]


def split_indices(labels, val_share=0.1, seed=0):
    """Indices for train and validation, with about the same share of each breed in validation."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.as_tensor(labels)
    train, val = [], []
    for breed in labels.unique():
        # the photos of this breed, in a random order
        members = torch.nonzero(labels == breed).flatten()
        members = members[torch.randperm(len(members), generator=generator)]
        cut = round(len(members) * val_share)
        val += members[:cut].tolist()
        train += members[cut:].tolist()
    return sorted(train), sorted(val)


def datasets_for(data_dir, seed=0):
    """The train, validation and test datasets, with the right transform for each."""
    # two views of the same trainval photos: with and without random changes
    train_view = Pets(data_dir, "train", make_transform(True))
    plain_view = Pets(data_dir, "train", make_transform(False))
    test_set = Pets(data_dir, "test", make_transform(False))
    train_idx, val_idx = split_indices(train_view.labels, seed=seed)
    return Subset(train_view, train_idx), Subset(plain_view, val_idx), test_set


def loaders(data_dir, batch_size=64, seed=0, workers=8):
    """DataLoaders for train (shuffled), validation and test."""
    train_set, val_set, test_set = datasets_for(data_dir, seed)
    options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": True,
        "persistent_workers": True,
    }
    return (
        DataLoader(train_set, shuffle=True, drop_last=True, **options),
        DataLoader(val_set, shuffle=False, **options),
        DataLoader(test_set, shuffle=False, **options),
    )


def to_picture(tensor):
    """Undo the normalisation, for showing a photo: (3, H, W) tensor -> (H, W, 3) array, values 0-1."""
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    return (tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
