"""IoU and Dice for pet masks, ignoring the border pixels.

For one photo, with P = pixels predicted as pet and T = pixels that really are pet:

    IoU  = |P and T| / |P or T|          (overlap divided by everything covered by either)
    Dice = 2 |P and T| / (|P| + |T|)     (overlap divided by the average size)

Both are 1 for a perfect mask and 0 for no overlap. Dice is always at least as high as IoU:
Dice = 2 IoU / (1 + IoU). Medical papers often report Dice, detection and segmentation benchmarks IoU.
"""

import numpy as np

from src.data import IGNORE


def overlap_counts(prediction, target):
    """(intersection, predicted pet pixels, true pet pixels) for one photo, border pixels left out."""
    valid = target != IGNORE
    predicted = (prediction > 0) & valid
    true = (target == 1) & valid
    return int((predicted & true).sum()), int(predicted.sum()), int(true.sum())


def iou_dice(intersection, predicted, true):
    """IoU and Dice from the three counts. An empty prediction of an empty target counts as perfect."""
    union = predicted + true - intersection
    if union == 0:
        return 1.0, 1.0
    return intersection / union, 2 * intersection / (predicted + true)


class Scores:
    """Collects the counts photo by photo, and gives two kinds of average.

    - mean per photo: the IoU of each photo, averaged. Every photo counts the same.
    - over all pixels: the counts of all photos added up first. Big pets count more.
    """

    def __init__(self):
        self.per_photo, self.totals = [], np.zeros(3)

    def add(self, prediction, target):
        counts = overlap_counts(prediction, target)
        self.per_photo.append(iou_dice(*counts))
        self.totals += counts
        return self.per_photo[-1]

    def summary(self):
        per_photo = np.array(self.per_photo)
        pixel_iou, pixel_dice = iou_dice(*self.totals)
        return {
            "photos": len(per_photo),
            "mean IoU per photo": float(per_photo[:, 0].mean()),
            "mean Dice per photo": float(per_photo[:, 1].mean()),
            "IoU over all pixels": float(pixel_iou),
            "Dice over all pixels": float(pixel_dice),
        }
