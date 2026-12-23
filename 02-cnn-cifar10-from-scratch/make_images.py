"""Draw images/cnn_architecture.png for the README: the network as blocks, with the size after each stage.

Run from the lab folder: uv run python make_images.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

LAB = Path(__file__).resolve().parent
(LAB / "images").mkdir(exist_ok=True)

# each box: label, size text, height (drawn smaller as the picture shrinks), depth (more channels), colour
boxes = [
    ("photo", "3 x 32 x 32", 3.2, 0.25, "#d9d9d9"),
    ("stage 1\n2 conv blocks", "64 x 32 x 32", 3.2, 0.6, "#9ecae1"),
    ("max pool", "64 x 16 x 16", 1.6, 0.6, "#fdd0a2"),
    ("stage 2\n2 conv blocks", "128 x 16 x 16", 1.6, 0.9, "#6baed6"),
    ("max pool", "128 x 8 x 8", 0.9, 0.9, "#fdd0a2"),
    ("stage 3\n2 conv blocks", "256 x 8 x 8", 0.9, 1.3, "#3182bd"),
    ("max pool", "256 x 4 x 4", 0.5, 1.3, "#fdd0a2"),
    ("average\nper channel", "256", 0.25, 1.3, "#c7e9c0"),
    ("linear", "10 scores", 0.25, 0.5, "#74c476"),
]
fig, ax = plt.subplots(figsize=(15, 4.6))
x = 0.0
for label, size, height, depth, colour in boxes:
    # a box centred on the middle line, as tall as the picture and as wide as its number of channels
    ax.add_patch(Rectangle((x, -height / 2), depth, height, facecolor=colour, edgecolor="#444", lw=1.2))
    ax.text(x + depth / 2, 1.95, label, ha="center", va="bottom", fontsize=11)
    ax.text(x + depth / 2, -1.95, size, ha="center", va="top", fontsize=10, color="#333")
    # an arrow to the next box
    if label != "linear":
        ax.add_patch(
            FancyArrowPatch((x + depth + 0.05, 0), (x + depth + 0.55, 0), arrowstyle="->", mutation_scale=15)
        )
    x += depth + 0.6
# what a conv block is, written under the drawing
ax.text(
    x / 2,
    -2.9,
    "conv block = 3x3 convolution -> batch norm -> ReLU   (the first one uses 5x5 filters)\n"
    "height of a box = picture size (32 -> 16 -> 8 -> 4),  width of a box = number of channels (64 -> 128 -> 256)",
    ha="center",
    va="top",
    fontsize=11,
)
ax.set_xlim(-0.3, x)
ax.set_ylim(-3.8, 2.7)
ax.axis("off")
plt.tight_layout()
plt.savefig(LAB / "images" / "cnn_architecture.png", dpi=90, bbox_inches="tight")
