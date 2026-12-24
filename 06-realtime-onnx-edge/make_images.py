"""Draw the pictures that explain the basics in the README.

    uv run python make_images.py

images/deployment_paths.png   one trained model, three ways to run it
images/int8_levels.png        what INT8 does to numbers, and why the head must stay float32
images/letterbox.png          how a photo is fitted into the model's 640 x 640 square
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from edge.detector import letterbox

LAB = Path(__file__).resolve().parent
OUT = LAB / "images"
OUT.mkdir(exist_ok=True)


def box(axis, x, y, text, colour, width=2.6, height=0.9):
    """A rounded box with centred text."""
    axis.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.05", color=colour
        )
    )
    axis.text(x, y, text, ha="center", va="center", fontsize=9.5, color="white", weight="bold")


def arrow(axis, start, end, label=""):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=16, color="dimgrey", lw=1.5))
    if label:
        axis.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.25, label, ha="center", fontsize=8.5)


def deployment_paths():
    figure, axis = plt.subplots(figsize=(12, 4.4))
    box(axis, 1.5, 2, "Trained model\nPyTorch .pt\n(lab 04)", "#555555", height=1.2)
    box(axis, 5, 2, "ONNX file\n.onnx\n(any framework reads it)", "#2f6db5", height=1.2)
    box(
        axis,
        9,
        3.4,
        "ONNX Runtime, CPU\nfloat32 or INT8\nlaptop, Raspberry Pi, server",
        "#2e8b57",
        width=3.2,
        height=1.2,
    )
    box(
        axis, 9, 0.6, "TensorRT engine\nfloat16 or INT8\nNVIDIA GPU, Jetson", "#76b900", width=3.2, height=1.2
    )
    arrow(axis, (2.85, 2), (3.65, 2), "export")
    arrow(axis, (6.35, 2.3), (7.35, 3.2), "load")
    arrow(axis, (6.35, 1.7), (7.35, 0.8))
    axis.text(6.7, 0.75, "compile for\none GPU", ha="right", va="center", fontsize=8.5)
    axis.text(1.5, 0.9, "needs PyTorch (2-6 GB)", ha="center", fontsize=8.5, color="dimgrey")
    axis.text(
        9, 4.3, "needs only onnxruntime + numpy + OpenCV (0.4 GB)", ha="center", fontsize=8.5, color="dimgrey"
    )
    axis.set_xlim(0, 11)
    axis.set_ylim(-0.2, 4.6)
    axis.axis("off")
    axis.set_title("One trained model, different ways to run it", fontsize=12)
    figure.savefig(OUT / "deployment_paths.png", dpi=80, bbox_inches="tight")


def int8_levels():
    """INT8 keeps 256 evenly spaced values. One shared range for boxes (0-640) and scores (0-1) erases scores."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    values = np.linspace(-1, 1, 400)
    step = 2 / 15  # 16 levels drawn, so the steps are visible (INT8 has 256)
    axes[0].plot(values, values, color="#2f6db5", lw=2, label="float32: (almost) any value")
    axes[0].step(
        values,
        np.round(values / step) * step,
        color="#e08a2c",
        lw=2,
        where="mid",
        label="8-bit: nearest level",
    )
    axes[0].set(
        title="Quantisation: each number snaps to the nearest level",
        xlabel="true value",
        ylabel="stored value",
    )
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)
    # the trap: box numbers up to 640 and scores up to 1 share one range of 256 levels
    level = 640 / 255
    scores = np.array([0.05, 0.3, 0.6, 0.95])
    axes[1].barh([3, 2.5, 2, 1.5], scores, height=0.35, color="#2f6db5", label="true class score")
    axes[1].barh(
        [3, 2.5, 2, 1.5], np.round(scores / level) * level, height=0.35, color="#e08a2c", label="after INT8"
    )
    for y, score in zip([3, 2.5, 2, 1.5], scores, strict=True):
        axes[1].text(
            score + 0.02, y, f"{score:.2f} -> {np.round(score / level) * level:.0f}", va="center", fontsize=9
        )
    axes[1].set(
        xlim=(0, 1.4),
        yticks=[],
        xlabel="class score",
        title=f"One shared range 0-640: a level is {level:.1f} wide,\nso every score from 0 to 1 becomes 0",
    )
    axes[1].legend(fontsize=9, loc="upper right")
    figure.tight_layout()
    figure.savefig(OUT / "int8_levels.png", dpi=80, bbox_inches="tight")


def letterbox_picture():
    photo_path = sorted((LAB / "data" / "construction-ppe" / "images" / "val").glob("*"))[3]
    photo = cv2.imread(str(photo_path))
    blob, (scale, pad_x, pad_y) = letterbox(photo)
    figure, axes = plt.subplots(
        1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [photo.shape[1] / photo.shape[0], 1]}
    )
    axes[0].imshow(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"the photo: {photo.shape[1]} x {photo.shape[0]} pixels", fontsize=10)
    axes[1].imshow(blob[0].transpose(1, 2, 0))
    axes[1].set_title(
        f"model input: 640 x 640\nshrunk x {scale:.3f}, grey bands of {pad_y} rows, {pad_x} columns",
        fontsize=10,
    )
    for axis in axes:
        axis.set(xticks=[], yticks=[])
    figure.tight_layout()
    figure.savefig(OUT / "letterbox.png", dpi=70, bbox_inches="tight")


if __name__ == "__main__":
    deployment_paths()
    int8_levels()
    letterbox_picture()
