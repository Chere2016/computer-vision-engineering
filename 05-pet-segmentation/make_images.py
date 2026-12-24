"""Draw the pictures that explain the basics in the README.

    uv run python make_images.py

images/tasks.png       classification vs detection vs segmentation, on one real photo
images/unet.png        the U shape: shrink, then grow back, with skip connections
images/iou_dice.png    IoU and Dice for the same two masks
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

LAB = Path(__file__).resolve().parent
OUT = LAB / "images"
OUT.mkdir(exist_ok=True)


def tasks():
    """One photo, three questions: what is it, where is it (box), which pixels are it (mask)."""
    name = "Abyssinian_1"
    image = np.array(Image.open(LAB / "data" / "pets" / "images" / f"{name}.jpg").convert("RGB"))
    trimap = np.array(Image.open(LAB / "data" / "pets" / "trimaps" / f"{name}.png"))
    pet = trimap != 2  # 1 = pet, 3 = border, 2 = background
    ys, xs = np.nonzero(pet)
    figure, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    axes[0].imshow(image)
    axes[0].set_title("Classification\n'Abyssinian cat'\n(one answer per photo)", fontsize=10)
    axes[1].imshow(image)
    axes[1].add_patch(
        Rectangle((xs.min(), ys.min()), np.ptp(xs), np.ptp(ys), fill=False, color="yellow", lw=3)
    )
    axes[1].set_title("Detection\na box around it\n(4 numbers per object)", fontsize=10)
    axes[2].imshow(image)
    axes[2].imshow(np.ma.masked_where(~pet, pet), alpha=0.55, cmap="autumn")
    axes[2].set_title("Segmentation\nevery pixel: pet or not\n(one answer per pixel)", fontsize=10)
    axes[3].imshow(trimap, cmap="gray")
    axes[3].set_title(
        "The label we learn from (trimap)\nblack = pet, grey = background,\nwhite = border (not scored)",
        fontsize=10,
    )
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(OUT / "tasks.png", dpi=80, bbox_inches="tight")


def unet():
    """Boxes for each stage of a U-Net. Down the left, up the right, skips across."""
    figure, axis = plt.subplots(figsize=(11, 5.5))
    sizes = [320, 160, 80, 40, 20, 10]
    channels = [3, 64, 64, 128, 256, 512]
    for level, (size, ch) in enumerate(zip(sizes, channels, strict=True)):
        y = 5 - level
        height = 0.25 + size / 400
        # left side: encoder (the pretrained ResNet-34)
        axis.add_patch(Rectangle((level * 0.9, y - height / 2), 0.5, height, color="#4a7bd0"))
        axis.text(
            level * 0.9 + 0.25,
            y - height / 2 - 0.18,
            f"{size}x{size}\n{ch} ch",
            ha="center",
            va="top",
            fontsize=8,
        )
        if level < 5:
            # right side: decoder (learned from scratch)
            x = 10 - level * 0.9
            axis.add_patch(Rectangle((x, y - height / 2), 0.5, height, color="#e08a2c"))
            # skip connection: copy the sharp early picture across to the decoder
            axis.add_patch(
                FancyArrowPatch(
                    (level * 0.9 + 0.55, y),
                    (x - 0.05, y),
                    arrowstyle="->",
                    mutation_scale=14,
                    color="grey",
                    ls="--",
                )
            )
    axis.text(
        -0.5,
        0.0,
        "ENCODER (going down)\nshrinks the picture,\nlearns WHAT is there\n(ResNet-34, ImageNet)",
        color="#4a7bd0",
        fontsize=10,
    )
    axis.text(
        8.4,
        0.0,
        "DECODER (going up)\ngrows it back,\nfinds WHERE exactly\n(learned here)",
        color="#e08a2c",
        fontsize=10,
    )
    axis.text(
        5.2,
        5.75,
        "dashed = skip connections:\nsharp detail copied across",
        ha="center",
        color="grey",
        fontsize=9,
    )
    axis.text(10.25, 6.25, "output: 320x320, 1 score per pixel\n(> 0 means pet)", ha="center", fontsize=9)
    axis.text(0.25, 6.25, "input photo 320x320", ha="center", fontsize=9)
    axis.set_xlim(-0.6, 11.4)
    axis.set_ylim(-0.4, 6.6)
    axis.axis("off")
    axis.set_title("U-Net: a 'U' of shrinking and growing layers", fontsize=12)
    figure.savefig(OUT / "unet.png", dpi=80, bbox_inches="tight")


def iou_dice():
    """Two overlapping squares: how IoU and Dice are counted."""
    true = np.zeros((60, 60), bool)
    true[10:40, 10:40] = True
    predicted = np.zeros((60, 60), bool)
    predicted[18:48, 18:48] = True
    both = int((true & predicted).sum())
    iou = both / int((true | predicted).sum())
    dice = 2 * both / int(true.sum() + predicted.sum())
    picture = np.ones((60, 60, 3))
    picture[true & ~predicted] = (0.55, 0.75, 1.0)  # missed: blue
    picture[predicted & ~true] = (1.0, 0.7, 0.45)  # extra: orange
    picture[true & predicted] = (0.35, 0.7, 0.35)  # right: green
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.4]})
    axes[0].imshow(picture)
    axes[0].set_title("blue = pet the model missed\norange = wrongly called pet\ngreen = right", fontsize=10)
    axes[0].axis("off")
    axes[1].axis("off")
    axes[1].text(0, 0.85, "IoU  = green / (green + blue + orange)", fontsize=12)
    axes[1].text(0.08, 0.72, f"= {both} / {int((true | predicted).sum())} = {iou:.2f}", fontsize=12)
    axes[1].text(0, 0.5, "Dice = 2 x green / (true area + predicted area)", fontsize=12)
    axes[1].text(0.08, 0.37, f"= 2 x {both} / ({true.sum()} + {predicted.sum()}) = {dice:.2f}", fontsize=12)
    axes[1].text(
        0,
        0.1,
        "Both are 1.0 for a perfect mask and 0 for no overlap.\n"
        "Between those, Dice is always higher than IoU for the same masks.",
        fontsize=10,
        color="dimgrey",
    )
    figure.tight_layout()
    figure.savefig(OUT / "iou_dice.png", dpi=80, bbox_inches="tight")


if __name__ == "__main__":
    tasks()
    unet()
    iou_dice()
