"""Quick checks of the PyTorch-free detector code, with no model or data."""

import numpy as np

from edge.detector import GREY, decode, letterbox, nms


def test_letterbox_keeps_the_shape_and_pads_with_grey():
    photo = np.zeros((300, 600, 3), np.uint8)  # wide photo: 2 to 1
    blob, (scale, pad_x, pad_y) = letterbox(photo, 640)
    assert blob.shape == (1, 3, 640, 640) and blob.dtype == np.float32
    # the photo becomes 640 x 320, with 160 grey rows above and below
    assert scale == 640 / 600 and pad_x == 0 and pad_y == 160
    assert np.isclose(blob[0, 0, 0, 0], GREY / 255) and blob[0, 0, 320, 320] == 0


def test_nms_removes_duplicates_of_the_same_class_only():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [0, 0, 100, 100]], float)
    scores = np.array([0.9, 0.8, 0.7])
    classes = np.array([0, 0, 1])  # the third box is another class: it must stay
    assert sorted(nms(boxes, scores, classes, iou_limit=0.7)) == [0, 2]


def test_decode_maps_a_box_back_to_photo_pixels():
    output = np.zeros((1, 16, 8400), np.float32)
    output[0, :4, 0] = [320, 320, 64, 32]  # centre x, centre y, width, height in the 640 x 640 input
    output[0, 4 + 5, 0] = 0.9  # class 5 (Person), confidence 0.9
    output[0, 4 + 2, 1] = 0.1  # a weak box that must be dropped
    # photo 600 x 300 letterboxed: scale 640 / 600, 160 grey rows on top
    boxes, scores, classes = decode(output, (640 / 600, 0, 160), (300, 600, 3), conf=0.25)
    assert len(boxes) == 1 and classes[0] == 5 and np.isclose(scores[0], 0.9)
    assert np.allclose(boxes[0], [270, 135, 330, 165])  # (288 - 0) / 1.0667 = 270, (304 - 160) / 1.0667 = 135
