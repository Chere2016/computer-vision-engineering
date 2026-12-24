"""Label 50 test photos with SAM 2.1, check the labels, and fix the bad ones with clicks.

    uv run python src/auto_label.py

The steps, as a labelling team would run them:
1. A COCO detector (YOLO26n) finds the cat or dog and gives a box.
2. SAM 2.1 turns the box into a pet mask. No training at all.
3. Quality check without the true mask: where SAM and our U-Net disagree (IoU < 0.90), a person should look.
4. Correction: if a flagged mask is not good enough (IoU <= 0.95), a click on the biggest wrong area,
   and SAM runs again (at most 3 clicks).
   The clicks here are SIMULATED: the script finds the biggest wrong area by comparing with the true
   mask, the way a person would see it. No person clicked these photos.
Finally every SAM mask is scored against the true mask, to see if the check and the clicks work.
Saves outputs/results/auto_label.csv, outputs/results/auto_label_summary.json and
outputs/auto_label_examples.png.
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from PIL import Image
from ultralytics import SAM, YOLO, settings

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.data import IGNORE, read_target, split_ids
from src.evaluate import load_unet, unet_mask
from src.metrics import iou_dice, overlap_counts

settings.update({"sync": False})
PETS = (15, 16)  # COCO class numbers of cat and dog
BLUE = ListedColormap(["#1f5fff"])  # masks in blue, so green and red clicks stand out
N_PHOTOS, AGREE, GOOD, MAX_CLICKS = 50, 0.90, 0.95, 3


def find_box(detector, image):
    """One box around every cat and dog found (x1, y1, x2, y2), or the whole photo if none is found."""
    result = detector.predict(image[:, :, ::-1], classes=PETS, conf=0.25, verbose=False)[0]
    if len(result.boxes) == 0:
        height, width = image.shape[:2]
        return np.array([0, 0, width - 1, height - 1], float), False
    boxes = result.boxes.xyxy.cpu().numpy()
    # smallest box that holds all the pet boxes
    return np.array([*boxes[:, :2].min(0), *boxes[:, 2:].max(0)]), True


def run_sam(sam, image, box, clicks):
    """SAM's pet mask for one box and a list of clicks [(x, y, 1 = pet / 0 = not pet), ...]."""
    prompts = {"bboxes": [box.tolist()]}
    if clicks:
        prompts["points"] = [[[x, y] for x, y, _ in clicks]]  # one object, several clicks
        prompts["labels"] = [[label for _, _, label in clicks]]
    result = sam(image[:, :, ::-1], verbose=False, **prompts)[0]
    return result.masks.data[0].cpu().numpy().astype(bool)


def simulated_click(mask, target):
    """Where a person would click: inside the biggest wrong area. SIMULATED with the true mask.

    Returns (x, y, label): label 1 when the area is pet that SAM missed, 0 when SAM wrongly took it,
    or None when the mask has no mistakes.
    """
    missed = (target == 1) & ~mask
    extra = (target == 0) & mask
    best = None
    for wrong, label in ((missed, 1), (extra, 0)):
        count, parts, stats, _ = cv2.connectedComponentsWithStats(wrong.astype(np.uint8))
        if count > 1:
            biggest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()  # part 0 is the background
            area = stats[biggest, cv2.CC_STAT_AREA]
            if best is None or area > best[0]:
                best = (area, parts == biggest, label)
    if best is None:
        return None  # nothing wrong left to click on
    _, region, label = best
    # the point deepest inside the area (furthest from its edge), like a person clicks the middle
    depth = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(depth.argmax(), depth.shape)
    return int(x), int(y), label


def score(mask, target):
    return iou_dice(*overlap_counts(mask, target))[0]


def main():
    pets = LAB / "data" / "pets"
    _, _, test_ids = split_ids(LAB / "data")
    chosen = sorted(np.random.default_rng(0).choice(test_ids, N_PHOTOS, replace=False))
    detector, sam = YOLO(str(LAB / "models" / "yolo26n.pt")), SAM(str(LAB / "models" / "sam2.1_b.pt"))
    unet = load_unet()
    rows, keep = [], {}
    for name in chosen:
        image = np.array(Image.open(pets / "images" / f"{name}.jpg").convert("RGB"))
        target = read_target(pets / "trimaps" / f"{name}.png")
        box, found = find_box(detector, image)
        mask = run_sam(sam, image, box, [])
        # quality check that needs no true mask: does a second model agree?
        agreement = score(mask, np.where(unet_mask(unet, image), 1, 0))
        flagged = agreement < AGREE or not found
        row = {"photo": name, "pet found": found, "agreement with U-Net": agreement, "flagged": flagged}
        row["IoU before clicks"] = row["IoU after clicks"] = score(mask, target)
        clicks, fixed = [], mask
        if flagged:
            # the person looks at the mask and clicks until it is good enough (IoU > 0.95), at most 3 times
            while score(fixed, target) <= GOOD and len(clicks) < MAX_CLICKS:
                new_click = simulated_click(fixed, target)
                if new_click is None:
                    break
                clicks.append(new_click)
                fixed = run_sam(sam, image, box, clicks)
            row["IoU after clicks"] = score(fixed, target)
        row["clicks"] = len(clicks)
        rows.append(row)
        keep[name] = (image, target, box, mask, fixed, clicks, row)
        print(
            f"{name:32s} IoU {row['IoU before clicks']:.3f} -> {row['IoU after clicks']:.3f}  clicks {len(clicks)}"
        )
    table = pd.DataFrame(rows)
    (LAB / "outputs" / "results").mkdir(parents=True, exist_ok=True)
    table.to_csv(LAB / "outputs" / "results" / "auto_label.csv", index=False)
    summary = {
        "photos": len(table),
        "pet found by detector": int(table["pet found"].sum()),
        "mean IoU, SAM alone": float(table["IoU before clicks"].mean()),
        "flagged for a person": int(table["flagged"].sum()),
        "mean IoU of flagged, before clicks": float(table[table.flagged]["IoU before clicks"].mean()),
        "mean IoU of not flagged": float(table[~table.flagged]["IoU before clicks"].mean()),
        "bad masks (IoU < 0.85)": int((table["IoU before clicks"] < 0.85).sum()),
        "bad masks caught by the check": int(((table["IoU before clicks"] < 0.85) & table.flagged).sum()),
        "mean IoU of flagged, after clicks": float(table[table.flagged]["IoU after clicks"].mean()),
        "mean IoU, all photos after clicks": float(table["IoU after clicks"].mean()),
        "simulated clicks in total": int(table["clicks"].sum()),
    }
    (LAB / "outputs" / "results" / "auto_label_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    draw_examples(table, keep)


def draw_examples(table, keep):
    """The flagged photos that got clicks (at most four), the most helped first: photo + box, SAM alone, after clicks, true mask."""
    flagged = table[table.flagged & (table.clicks > 0)].copy()
    flagged["gain"] = flagged["IoU after clicks"] - flagged["IoU before clicks"]
    names = flagged.sort_values("gain", ascending=False).photo.head(4).tolist()
    if not names:
        return
    figure, axes = plt.subplots(len(names), 4, figsize=(11, 2.8 * len(names)), squeeze=False)
    for line, name in zip(axes, names, strict=True):
        image, target, box, mask, fixed, clicks, row = keep[name]
        x1, y1, x2, y2 = box
        line[0].imshow(image)
        line[0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="yellow", lw=2))
        line[0].set_title(f"{name}\nphoto + detector box", fontsize=9)
        line[1].imshow(image)
        line[1].imshow(np.ma.masked_where(~mask, mask), alpha=0.5, cmap=BLUE)
        line[1].set_title(f"SAM from the box\nIoU {row['IoU before clicks']:.2f}", fontsize=9)
        line[2].imshow(image)
        line[2].imshow(np.ma.masked_where(~fixed, fixed), alpha=0.5, cmap=BLUE)
        for x, y, label in clicks:
            line[2].plot(x, y, "o", ms=9, mec="white", mew=2, color="lime" if label else "red")
        line[2].set_title(
            f"after {len(clicks)} simulated click(s)\nIoU {row['IoU after clicks']:.2f}", fontsize=9
        )
        line[3].imshow(np.where(target == IGNORE, 0.5, target), cmap="gray", vmin=0, vmax=1)
        line[3].set_title("true mask\n(grey = border, not scored)", fontsize=9)
        for axis in line:
            axis.axis("off")
    figure.suptitle(
        "Blue = SAM's mask. Green dot = 'this is pet', red dot = 'this is not pet'. Clicks are simulated.",
        y=1.0,
    )
    figure.tight_layout()
    figure.savefig(LAB / "outputs" / "auto_label_examples.png", dpi=80, bbox_inches="tight")


if __name__ == "__main__":
    main()
