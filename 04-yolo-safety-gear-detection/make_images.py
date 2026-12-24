"""Draw images/iou.png for the README: three pairs of boxes and their IoU (intersection over union).

Run from the lab folder: uv run python make_images.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from src.failures import iou

LAB = Path(__file__).resolve().parent
(LAB / "images").mkdir(exist_ok=True)

TRUE = np.array([[2.0, 2.0, 8.0, 8.0]])
# predicted boxes: almost right, shifted, far off
PREDICTED = [[2.3, 2.2, 8.3, 8.1], [3.0, 2.8, 9.0, 8.8], [6.5, 6.0, 11.0, 10.5]]
VERDICT = ["counts as correct at every limit up to 0.85", "correct at the 0.5 limit (mAP50), wrong from 0.6 up", "a miss and a false alarm"]  # fmt: skip

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
for ax, box, verdict in zip(axes, PREDICTED, VERDICT):
    value = iou(np.array([box]), TRUE)[0, 0]
    x1, y1, x2, y2 = TRUE[0]
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#2ca02c", lw=3, label="true box"))
    ax.add_patch(
        Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec="#d62728", lw=3, ls="--",
                  label="predicted box")
    )  # fmt: skip
    # the shared area, filled
    sx1, sy1, sx2, sy2 = max(x1, box[0]), max(y1, box[1]), min(x2, box[2]), min(y2, box[3])
    if sx2 > sx1 and sy2 > sy1:
        ax.add_patch(
            Rectangle((sx1, sy1), sx2 - sx1, sy2 - sy1, color="#ffbf00", alpha=0.45, label="shared area")
        )
    ax.set_title(f"IoU = {value:.2f}\n{verdict}", fontsize=12)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12)
    ax.set_aspect("equal")
    ax.axis("off")
axes[0].legend(loc="upper left", fontsize=10, frameon=False)
fig.suptitle("IoU = shared area / area covered by both boxes together", fontsize=14, y=1.06)
plt.tight_layout()
plt.savefig(LAB / "images" / "iou.png", dpi=90, bbox_inches="tight")
