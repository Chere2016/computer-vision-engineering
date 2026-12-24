"""Quick checks on the CPU, with no data or downloads."""

import numpy as np
import torch

from src.auto_label import simulated_click
from src.data import IGNORE
from src.make_yolo_seg import polygons
from src.metrics import Scores, iou_dice, overlap_counts
from src.train_unet import loss_fn, make_unet


def test_perfect_mask_scores_1_and_empty_prediction_scores_0():
    target = np.zeros((10, 10), np.uint8)
    target[2:6, 2:6] = 1
    assert iou_dice(*overlap_counts(target, target)) == (1.0, 1.0)
    assert iou_dice(*overlap_counts(np.zeros_like(target), target)) == (0.0, 0.0)


def test_border_pixels_are_ignored():
    target = np.zeros((10, 10), np.uint8)
    target[2:6, 2:6] = 1
    target[1, 1:7] = IGNORE
    # a prediction that also covers the border row scores the same as one that doesn't
    prediction = (target == 1).astype(np.uint8)
    prediction[1, 1:7] = 1
    assert iou_dice(*overlap_counts(prediction, target)) == (1.0, 1.0)


def test_half_overlap():
    target = np.zeros((4, 4), np.uint8)
    target[:, :2] = 1
    prediction = np.zeros((4, 4), np.uint8)
    prediction[:, 1:3] = 1
    # 4 shared pixels, 12 covered by either: IoU 1/3, Dice 2*4/(8+8) = 1/2
    iou, dice = iou_dice(*overlap_counts(prediction, target))
    assert np.isclose(iou, 1 / 3) and np.isclose(dice, 0.5)


def test_scores_average_per_photo_and_over_pixels():
    scores = Scores()
    big, small = np.ones((10, 10), np.uint8), np.zeros((10, 10), np.uint8)
    small[0, 0] = 1
    scores.add(big, big)
    scores.add(np.zeros((10, 10), np.uint8), small)
    summary = scores.summary()
    # one perfect photo and one missed: 0.5 per photo, but the big pet dominates over all pixels
    assert summary["mean IoU per photo"] == 0.5
    assert np.isclose(summary["IoU over all pixels"], 100 / 101)


def test_polygon_of_a_square_pet():
    trimap = np.full((100, 200), 2, np.uint8)
    trimap[20:60, 50:150] = 1
    found = polygons(trimap)
    assert len(found) == 1
    xs, ys = [x for x, _ in found[0]], [y for _, y in found[0]]
    assert np.isclose(min(xs), 0.25, atol=0.01) and np.isclose(max(xs), 0.745, atol=0.01)
    assert np.isclose(min(ys), 0.2, atol=0.02) and np.isclose(max(ys), 0.59, atol=0.02)


def test_unet_gives_one_score_per_pixel_and_loss_ignores_border():
    model = make_unet(pretrained=False).eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 64, 64))
    assert logits.shape == (2, 1, 64, 64)
    target = torch.zeros(2, 64, 64, dtype=torch.long)
    target[:, 10:30, 10:30] = 1
    bordered = target.clone()
    bordered[:, 0, :] = IGNORE
    # changing ignored pixels' logits must not change the loss
    changed = logits.clone()
    changed[:, :, 0, :] += 100
    assert torch.isclose(loss_fn(logits, bordered), loss_fn(changed, bordered))


def test_simulated_click_lands_in_the_middle_of_the_biggest_mistake():
    target = np.zeros((100, 100), np.uint8)
    target[10:90, 10:50] = 1  # the pet
    mask = np.zeros((100, 100), bool)
    mask[10:90, 10:30] = True  # SAM found only the left half of the pet
    mask[95:98, 95:98] = True  # and a tiny wrong spot
    x, y, label = simulated_click(mask, target)
    assert label == 1  # the biggest mistake is pet that was missed
    assert 30 <= x < 50 and 10 <= y < 90  # the click is inside the missed part
