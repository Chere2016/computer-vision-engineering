"""Make fake phone photos of a page, with known corners, to measure how exactly the scanner finds them.

A real photo doesn't tell us where the page corners truly are. A fake one does: we draw a white
page with lines of "text", tilt it with a perspective warp onto a textured, coloured background,
and remember where its 4 corners landed. Then the scanner's corners can be compared with the truth.
"""

# OpenCV draws and warps, NumPy makes the random numbers and the arrays
import cv2
import numpy as np


def fake_page(height=1100, width=800):
    """A white page with grey lines that look like printed text."""
    page = np.full((height, width, 3), 245, np.uint8)
    rng = np.random.default_rng(0)
    for y in range(80, height - 80, 38):
        # each line of "text" has a random length
        end = int(width * rng.uniform(0.4, 0.9))
        cv2.line(page, (60, y), (end, y), (60, 60, 60), 6)
    return page


def fake_photo(seed, size=(1280, 960)):
    """A fake photo: the page tilted onto a background. Gives back the photo and the true corners."""
    rng = np.random.default_rng(seed)
    height, width = size
    # a background with a random colour and some texture, like a table
    colour = rng.integers(40, 200, 3)
    background = np.clip(colour + rng.normal(0, 12, (height, width, 3)), 0, 255).astype(np.uint8)
    background = cv2.GaussianBlur(background, (5, 5), 0)
    # where the page corners land: a rectangle in the middle, each corner moved at random
    margin_x, margin_y = width * 0.2, height * 0.15
    corners = np.array(
        [
            [margin_x, margin_y],
            [width - margin_x, margin_y],
            [width - margin_x, height - margin_y],
            [margin_x, height - margin_y],
        ],
        dtype=np.float32,
    )
    corners += rng.uniform(-0.08, 0.08, (4, 2)).astype(np.float32) * [width, height]
    # warp the page into those corners
    page = fake_page()
    source = np.array([[0, 0], [799, 0], [799, 1099], [0, 1099]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, corners)
    warped = cv2.warpPerspective(page, matrix, (width, height))
    covered = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), matrix, (width, height))
    # paste the page onto the background where it covers it
    photo = np.where(covered[..., None] > 0, warped, background)
    return photo, corners
