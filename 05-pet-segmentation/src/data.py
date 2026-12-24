"""Oxford-IIIT Pets photos with their pixel masks, for segmentation.

Each mask (a "trimap") gives every pixel one of three values: 1 = pet, 2 = background, 3 = border.
The border is a thin band around the pet where even the person who drew the mask wasn't sure.
We turn it into a target with 1 = pet, 0 = background, and 255 = "ignore": border pixels are not
used for learning or for scoring, as the dataset's authors intended.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

# ImageNet colour average and spread: the pretrained encoder expects photos centred like this
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IGNORE = 255
# the size photos are resized to for the U-Net (and for YOLO-seg, to compare fairly)
SIZE = 320


def read_target(trimap_path):
    """The trimap as a target: 1 = pet, 0 = background, 255 = border (ignored)."""
    trimap = np.array(Image.open(trimap_path))
    target = np.full(trimap.shape, IGNORE, dtype=np.uint8)
    target[trimap == 1] = 1
    target[trimap == 2] = 0
    return target


def split_ids(data_dir, seed=0, val_share=0.1):
    """Photo names for train, validation and test.

    Train and validation come from the official "trainval" part (10% of each breed kept aside, as in
    lab 03), test is the official "test" part.
    """
    pets = Path(data_dir) / "pets"
    trainval = pd.read_csv(pets / "train.csv")
    test = pd.read_csv(pets / "test.csv")
    rng = np.random.default_rng(seed)
    val = []
    for _, group in trainval.groupby("label"):
        ids = group["image_id"].to_numpy()
        val += list(rng.choice(ids, size=round(len(ids) * val_share), replace=False))
    val = sorted(val)
    train = sorted(set(trainval["image_id"]) - set(val))
    # a few photos in the list have no mask file; keep only photos that have both
    masks = {p.stem for p in (pets / "trimaps").glob("*.png")}
    return [[i for i in part if i in masks] for part in (train, val, sorted(test["image_id"]))]


class PetMasks(Dataset):
    """(photo, target) pairs, resized to SIZE x SIZE. With train=True, random flips and colour changes."""

    def __init__(self, data_dir, ids, train=False):
        self.pets = Path(data_dir) / "pets"
        self.ids, self.train = list(ids), train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        image = (
            Image.open(self.pets / "images" / f"{name}.jpg")
            .convert("RGB")
            .resize((SIZE, SIZE), Image.BILINEAR)
        )
        # NEAREST keeps the mask values 0, 1 and 255 exact; smoothing would invent values in between
        target = Image.fromarray(read_target(self.pets / "trimaps" / f"{name}.png")).resize(
            (SIZE, SIZE), Image.NEAREST
        )
        image, target = np.asarray(image, dtype=np.float32) / 255, np.asarray(target)
        if self.train:
            # torch's random numbers, not numpy's: DataLoader gives each worker its own torch seed, but
            # copies numpy's state, so with numpy every worker would make the same "random" choices
            def uniform(low, high):
                return low + (high - low) * torch.rand(1).item()

            # mirror photo and mask together, half of the time
            if uniform(0, 1) < 0.5:
                image, target = image[:, ::-1], target[:, ::-1]
            # a little random brightness and contrast, on the photo only
            image = np.clip((image - 0.5) * uniform(0.8, 1.2) + 0.5 + uniform(-0.1, 0.1), 0, 1)
        image = (image - MEAN) / STD
        # (height, width, 3) -> (3, height, width), as PyTorch expects
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(target.copy()).long()


def prepare(image):
    """A photo (H, W, 3 RGB array, 0-255) to a normalised batch of one, at SIZE x SIZE."""
    resized = np.asarray(Image.fromarray(image).resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255
    return torch.from_numpy(((resized - MEAN) / STD).transpose(2, 0, 1).copy()).unsqueeze(0)
