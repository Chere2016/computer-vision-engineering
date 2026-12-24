"""Checks for the box matching and the line counting, without a model or data."""

import numpy as np

from src.count_line import count_crossings
from src.failures import iou, match, read_labels


def test_iou_of_a_box_with_itself_is_1_and_with_a_far_box_is_0():
    a = np.array([[0, 0, 10, 10]], float)
    assert np.isclose(iou(a, a)[0, 0], 1)
    assert iou(a, np.array([[20, 20, 30, 30]], float))[0, 0] == 0


def test_iou_of_half_overlapping_boxes():
    # overlap 50, union 150
    a, b = np.array([[0, 0, 10, 10]], float), np.array([[5, 0, 15, 10]], float)
    assert np.isclose(iou(a, b)[0, 0], 50 / 150)


def test_match_finds_hits_misses_and_false_alarms():
    true_classes, true_boxes = np.array([0, 1]), np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float)
    # true: a helmet (0) and gloves (1). Predicted: a good helmet box, a box on the gloves with the
    # wrong class (vest, 2), and a helmet box where there is nothing
    pred_classes = np.array([0, 2, 0])
    pred_boxes = np.array([[1, 1, 10, 10], [50, 50, 60, 60], [100, 100, 110, 110]], float)
    matched, missed, false_alarms = match(
        true_classes, true_boxes, pred_classes, pred_boxes, np.array([0.9, 0.8, 0.7])
    )
    assert matched == [0]
    assert missed == [1]
    assert sorted(false_alarms) == [1, 2]


def test_one_true_box_matches_only_one_prediction():
    # two predictions on the same object: one hit, one false alarm (a duplicate)
    matched, missed, false_alarms = match(
        np.array([0]), np.array([[0, 0, 10, 10]], float), np.array([0, 0]),
        np.array([[0, 0, 10, 10], [1, 1, 10, 10]], float), np.array([0.6, 0.9]),
    )  # fmt: skip
    assert matched == [1] and missed == [] and false_alarms == [0]


def test_read_labels_turns_shares_into_pixel_corners(tmp_path):
    label = tmp_path / "photo.txt"
    label.write_text("2 0.5 0.5 0.2 0.4\n")
    classes, boxes = read_labels(label, width=100, height=200)
    assert classes.tolist() == [2]
    assert np.allclose(boxes, [[40, 60, 60, 140]])


def test_crossings_are_counted_once_per_side_change():
    tracks = {1: [10, 20, 60, 70], 2: [80, 30, 20], 3: [10, 20], 4: [30, 70, 30]}
    # line at 50, no dead zone: track 1 crosses left to right, 2 right to left, 3 never, 4 both ways
    assert count_crossings(tracks, line_x=50, margin=0) == (2, 2)


def test_small_moves_inside_the_dead_zone_are_not_crossings():
    # a person standing on the line (x 45 to 55) and one who really walks across
    tracks = {1: [44, 56, 45, 55, 46], 2: [10, 48, 52, 90]}
    assert count_crossings(tracks, line_x=50, margin=0) == (3, 2)
    assert count_crossings(tracks, line_x=50, margin=10) == (1, 0)
