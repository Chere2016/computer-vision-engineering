"""Draw images/transfer_learning.png for the README: the idea of transfer learning in three rows.

Run from the lab folder: uv run python make_images.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

LAB = Path(__file__).resolve().parent
(LAB / "images").mkdir(exist_ok=True)

FROZEN, LEARNS, NEW = "#c6dbef", "#fdae6b", "#74c476"


def box(ax, x, y, w, text, colour, h=0.55):
    """A rounded box with text in the middle."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=colour, ec="#444"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5)


def arrow(ax, x1, x2, y):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="->", mutation_scale=14))


rows = [
    ("1. pretraining (done by others)", "millions of photos", "backbone learns:\nedges, fur, eyes, shapes", "old head\n1,000 ImageNet classes", LEARNS, LEARNS),
    ("2. head only", "3,311 pet photos", "backbone: frozen\n(weights don't change)", "new head\n37 breeds", FROZEN, NEW),
    ("3. fine-tune", "3,311 pet photos", "backbone: learns a little\n(10 times lower rate)", "new head\nkeeps learning", LEARNS, NEW),
]  # fmt: skip
fig, ax = plt.subplots(figsize=(13, 5))
for i, (title, data, body, head, body_colour, head_colour) in enumerate(rows):
    y = 3.2 - i * 1.25
    ax.text(0, y + 0.72, title, fontsize=12, weight="bold")
    box(ax, 0, y, 2.2, data, "#eeeeee")
    arrow(ax, 2.25, 2.75, y + 0.27)
    box(ax, 2.8, y, 4.2, body, body_colour)
    arrow(ax, 7.05, 7.55, y + 0.27)
    box(ax, 7.6, y, 2.6, head, head_colour)
    arrow(ax, 10.25, 10.75, y + 0.27)
    ax.text(10.85, y + 0.27, "1,000 scores" if i == 0 else "37 scores", va="center", fontsize=10.5)
# the colour key
for k, (colour, text) in enumerate(
    [(FROZEN, "frozen"), (LEARNS, "learning"), (NEW, "new, learning from random")]
):
    box(ax, k * 3.2, -0.55, 0.35, "", colour, h=0.3)
    ax.text(k * 3.2 + 0.5, -0.4, text, va="center", fontsize=10.5)
ax.text(
    0,
    -1.05,
    "DINOv2 in this lab stops at step 2: its backbone stays frozen, and only the new head is trained.",
    fontsize=10.5,
)
ax.set_xlim(-0.1, 12.2)
ax.set_ylim(-1.3, 4.2)
ax.axis("off")
plt.tight_layout()
plt.savefig(LAB / "images" / "transfer_learning.png", dpi=90, bbox_inches="tight")
