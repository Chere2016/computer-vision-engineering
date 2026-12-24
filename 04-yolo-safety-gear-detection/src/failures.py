"""Find the photos where the detector makes the most mistakes.

For each photo, the model's boxes are matched with the true boxes (the labels):

- a predicted box and a true box of the same class match when they overlap enough (IoU 0.5 or more);
- a true box with no match is a **missed object** (false negative);
- a predicted box with no match is a **false alarm** (false positive).

The photos with the most missed objects plus false alarms are the worst cases.
"""

from pathlib import Path

import numpy as np


def read_labels(label_file, width, height):
    """True boxes from a YOLO label file: one line per box, "class x_centre y_centre width height",
    with positions as shares of the photo's size (0 to 1). Gives back classes and corner boxes in pixels."""
    if not Path(label_file).exists():
        return np.zeros(0, int), np.zeros((0, 4))
    rows = np.loadtxt(label_file, ndmin=2)
    if rows.size == 0:
        return np.zeros(0, int), np.zeros((0, 4))
    classes = rows[:, 0].astype(int)
    cx, cy, w, h = rows[:, 1] * width, rows[:, 2] * height, rows[:, 3] * width, rows[:, 4] * height
    return classes, np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def iou(a, b):
    """Intersection over union of every box in a with every box in b: overlap area / total area.

    1 means the same box, 0 means no overlap. Shape (len(a), len(b)).
    """
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    overlap = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return overlap / (area_a[:, None] + area_b[None, :] - overlap + 1e-9)


def match(true_classes, true_boxes, pred_classes, pred_boxes, pred_scores, threshold=0.5):
    """Match predictions to true boxes, most confident prediction first.

    Gives back (indices of matched predictions, indices of missed true boxes, indices of false alarms).
    """
    order = np.argsort(-pred_scores)
    used = np.zeros(len(true_classes), bool)
    matched, false_alarms = [], []
    overlaps = iou(pred_boxes, true_boxes) if len(true_boxes) and len(pred_boxes) else None
    for p in order:
        best, best_iou = -1, threshold
        for t in range(len(true_classes)):
            # only a true box of the same class, not matched yet, can match
            if not used[t] and true_classes[t] == pred_classes[p] and overlaps[p, t] >= best_iou:
                best, best_iou = t, overlaps[p, t]
        if best >= 0:
            used[best] = True
            matched.append(int(p))
        else:
            false_alarms.append(int(p))
    return matched, [int(t) for t in np.flatnonzero(~used)], false_alarms
