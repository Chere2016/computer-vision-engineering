"""Tests for the scanner, on fake photos whose page corners are known exactly."""

# NumPy compares the corners
import numpy as np

# pytest runs one test for several fake photos
import pytest

from src.scanner import order_corners, scan
from src.synthetic import fake_photo


def test_order_corners_any_input_order():
    """Corners given in any order come back as top-left, top-right, bottom-right, bottom-left."""
    mixed = [[90, 210], [10, 10], [100, 0], [0, 200]]
    assert order_corners(mixed).tolist() == [[10, 10], [100, 0], [90, 210], [0, 200]]


@pytest.mark.parametrize("seed", range(5))
def test_scanner_finds_the_true_corners(seed):
    """On a fake photo, every found corner is within 1% of the photo height of the true corner."""
    photo, truth = fake_photo(seed)
    result = scan(photo)
    assert result["corners"] is not None
    error = np.linalg.norm(result["corners"] - truth, axis=1).max()
    assert error < 0.01 * photo.shape[0]


def test_flat_page_has_the_shape_of_the_true_outline():
    """The flat page is as tall and as wide as the true outline (within 2%)."""
    photo, truth = fake_photo(0)
    page = scan(photo)["page"]
    # the true outline's longest top-or-bottom edge and longest side, as the warp measures them
    width = max(np.linalg.norm(truth[1] - truth[0]), np.linalg.norm(truth[2] - truth[3]))
    height = max(np.linalg.norm(truth[3] - truth[0]), np.linalg.norm(truth[2] - truth[1]))
    assert abs(page.shape[1] / width - 1) < 0.02
    assert abs(page.shape[0] / height - 1) < 0.02


def test_empty_table_is_not_a_page():
    """A photo with no page gives 'not found', not a made-up outline."""
    photo, _ = fake_photo(0)
    table = np.full_like(photo, 120)
    assert scan(table)["corners"] is None
