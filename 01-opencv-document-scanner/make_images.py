"""Draw images/image_as_array.png for the README: a photo, a zoom on the paper edge, and its pixel numbers.

Run from the lab folder after get_data.py: uv run python make_images.py
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt

# the lab folder is the folder of this file
lab = Path(__file__).resolve().parent
photo = cv2.imread(str(lab / "data/receipts/cord_val_17.png"))
small = cv2.resize(photo, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
# a 10 x 10 window across the left edge of the receipt: table on the left, paper on the right
r = grey.shape[0] // 2
# the first bright pixel in the middle row is the paper's left edge; start 5 pixels before it
c = int((grey[r] > 140).argmax()) - 5
window = grey[r : r + 10, c : c + 10]
fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), gridspec_kw={"width_ratios": [0.8, 1, 1]})
axes[0].imshow(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
axes[0].add_patch(plt.Rectangle((c - 0.5, r - 0.5), 10, 10, fill=False, ec="red", lw=2))
axes[0].set_title("a photo (red box: 10 x 10 pixels)", fontsize=13)
axes[1].imshow(window, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("zoom: each square is one pixel", fontsize=13)
axes[2].imshow(window, cmap="gray", vmin=0, vmax=255, alpha=0.25)
for i in range(10):
    for j in range(10):
        axes[2].text(j, i, int(window[i, j]), ha="center", va="center", fontsize=10)
axes[2].set_title("what the computer sees: numbers 0 (black) to 255 (white)", fontsize=13)
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig(lab / "images/image_as_array.png", dpi=90, bbox_inches="tight")
