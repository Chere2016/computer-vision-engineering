"""Turn the pet masks into YOLO's segmentation format, so YOLO26-seg trains on exactly the same photos.

    uv run python src/make_yolo_seg.py

YOLO-seg doesn't read mask images. It reads one text file per photo, one line per object:

    class x1 y1 x2 y2 x3 y3 ...

the outline of the object as a polygon, with coordinates as shares of the photo's width and height (0 to 1).
We trace the outline of the pet area (pet plus border pixels) with OpenCV. A pet split in two by
something in front of it (a fence, a hand) gives two polygons. The photos themselves are linked,
not copied, so they take no extra space.

Makes data/yolo_seg/ with images/ and labels/ for train, val and test, and data/yolo_seg.yaml.
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.data import split_ids

# outlines smaller than this share of the photo are specks, not a pet
MIN_AREA = 0.002


def polygons(trimap):
    """Polygons (lists of x, y shares) around the pet: trimap values 1 (pet) and 3 (border)."""
    mask = np.isin(trimap, (1, 3)).astype(np.uint8)
    height, width = mask.shape
    # RETR_EXTERNAL: only outer outlines, no holes; CHAIN_APPROX_SIMPLE: straight runs become 2 points
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_AREA * height * width:
            continue
        # simplify: drop points while the outline stays within 1 pixel of the original
        contour = cv2.approxPolyDP(contour, 1.0, True)[:, 0, :].astype(float)
        if len(contour) < 3:
            continue
        contour[:, 0] /= width
        contour[:, 1] /= height
        result.append(contour.round(5).tolist())
    return result


def main():
    pets, target = LAB / "data" / "pets", LAB / "data" / "yolo_seg"
    for split, ids in zip(["train", "val", "test"], split_ids(LAB / "data")):
        (target / "images" / split).mkdir(parents=True, exist_ok=True)
        (target / "labels" / split).mkdir(parents=True, exist_ok=True)
        for name in ids:
            link = target / "images" / split / f"{name}.jpg"
            if not link.exists():
                # a relative link, so the folder can be moved
                os.symlink(os.path.relpath(pets / "images" / f"{name}.jpg", link.parent), link)
            lines = [
                "0 " + " ".join(f"{x} {y}" for x, y in polygon)
                for polygon in polygons(np.array(Image.open(pets / "trimaps" / f"{name}.png")))
            ]
            (target / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n" if lines else "")
        print(f"{split}: {len(ids)} photos")
    (LAB / "data" / "yolo_seg.yaml").write_text(
        f"path: {target}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: pet\n"
    )


if __name__ == "__main__":
    main()
