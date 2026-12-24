"""Score the U-Net and YOLO26-seg on the 3,669 test photos, and time them.

    uv run python src/evaluate.py

Both are scored at each photo's original size, border pixels ignored: the U-Net's 320 x 320 scores
are scaled up smoothly before deciding pet or not; YOLO-seg gives masks at the original size
(retina_masks=True), and all its pet masks in a photo are joined into one.
Saves outputs/results/test_scores.csv (one row per photo) and outputs/results/test_summary.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from ultralytics import YOLO, settings

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.data import SIZE, prepare, read_target, split_ids
from src.metrics import Scores
from src.train_unet import make_unet

settings.update({"sync": False})
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_unet():
    model = make_unet(pretrained=False)
    model.load_state_dict(torch.load(LAB / "models" / "unet.pt", map_location=DEVICE))
    return model.to(DEVICE).eval()


@torch.no_grad()
def unet_mask(model, image):
    """Pet mask (H, W of the photo) from the U-Net."""
    logits = model(prepare(image).to(DEVICE))
    # scale the scores, not the yes/no mask, up to the photo's size: smoother edges
    logits = F.interpolate(logits, size=image.shape[:2], mode="bilinear", align_corners=False)
    return (logits[0, 0] > 0).cpu().numpy()


def yolo_mask(model, image):
    """Pet mask (H, W of the photo) from YOLO-seg: all pet masks joined."""
    result = model.predict(image[:, :, ::-1], imgsz=SIZE, conf=0.25, retina_masks=True, verbose=False)[0]
    if result.masks is None:
        return np.zeros(image.shape[:2], bool)
    return result.masks.data.any(dim=0).cpu().numpy().astype(bool)


def timed(function, *args):
    """The result of a call, and how long it took in milliseconds (waiting for the GPU to finish)."""
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = function(*args)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def main():
    pets = LAB / "data" / "pets"
    _, _, test_ids = split_ids(LAB / "data")
    unet = load_unet()
    yolo = YOLO(str(LAB / "runs" / "yolo_seg" / "weights" / "best.pt"))
    scores = {"U-Net": Scores(), "YOLO26n-seg": Scores()}
    rows, times = [], {"U-Net": [], "YOLO26n-seg": []}
    for i, name in enumerate(test_ids):
        image = np.array(Image.open(pets / "images" / f"{name}.jpg").convert("RGB"))
        target = read_target(pets / "trimaps" / f"{name}.png")
        row = {"photo": name}
        for label, (function, model) in {
            "U-Net": (unet_mask, unet),
            "YOLO26n-seg": (yolo_mask, yolo),
        }.items():
            mask, ms = timed(function, model, image)
            # the first 10 photos warm the GPU up; their times are not counted
            if i >= 10:
                times[label].append(ms)
            row[f"{label} IoU"] = scores[label].add(mask, target)[0]
        rows.append(row)
        if (i + 1) % 500 == 0:
            print(f"{i + 1} of {len(test_ids)} photos", flush=True)
    summary = {
        label: {**score.summary(), "ms per photo (GPU, whole step)": float(np.median(times[label]))}
        for label, score in scores.items()
    }
    (LAB / "outputs" / "results").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(LAB / "outputs" / "results" / "test_scores.csv", index=False)
    (LAB / "outputs" / "results" / "test_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
