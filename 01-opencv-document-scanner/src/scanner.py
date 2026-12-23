"""A document scanner made only of classic image processing: find the page, flatten it, clean it.

THE STEPS
---------
    photo -> smaller copy -> grey -> blur -> find the page outline (4 corners)
          -> perspective warp of the full photo -> flat page -> clean black-and-white scan

No single method finds the page in every photo, so three methods each make a black-and-white
"mask" in which the page may stand out:
    1. edges:      Canny finds strong changes in brightness, such as the border of the paper.
    2. brightness: receipts are usually the brightest thing in the photo; Otsu's method picks
                   the threshold that best splits the picture into bright and dark.
    3. no colour:  paper is grey or white, while a wooden table is orange; the saturation
                   channel of the HSV colour space measures how colourful each pixel is.
Every big shape with 4 corners in any mask is a candidate. Each candidate is scored by its
weakest side: how much brighter a thin strip just inside that side is than a strip just outside
it. A real page has paper inside and table outside on all 4 sides. The best score wins. If no candidate is clearly brighter, the photo is reported as "not found" instead of
giving back a bad guess.

Run it on a folder:  uv run python src/scanner.py data/receipts outputs/scans
"""

# sys reads the folder names given on the command line
import sys

# Path builds folder and file paths
from pathlib import Path

# OpenCV does the image processing, NumPy holds the images as arrays of numbers
import cv2
import numpy as np

# the smaller copy used to find the page is this many pixels tall: faster, and less noise
WORK_HEIGHT = 800
# the page must cover at least this share of the photo, so a logo or a shadow isn't taken for it
MIN_PAGE_SHARE = 0.10
# the inside of the page must be at least this much brighter (0 to 255) than just outside it
MIN_CONTRAST = 10


def order_corners(points):
    """Put 4 corner points in the order top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    # x + y is smallest at the top-left and largest at the bottom-right
    total = points.sum(axis=1)
    # y - x is smallest at the top-right and largest at the bottom-left
    difference = np.diff(points, axis=1).ravel()
    return np.array(
        [
            points[np.argmin(total)],
            points[np.argmin(difference)],
            points[np.argmax(total)],
            points[np.argmax(difference)],
        ],
        dtype=np.float32,
    )


def four_corners(contour):
    """Simplify an outline to 4 corners if possible, else give back None."""
    # the convex hull removes dents, for example where a finger covers an edge
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, closed=True)
    # approxPolyDP drops points closer than epsilon to a straight line; try looser and looser
    for share in (0.02, 0.03, 0.04, 0.05, 0.06):
        corners = cv2.approxPolyDP(hull, share * perimeter, closed=True)
        if len(corners) == 4:
            return corners.reshape(4, 2)
    return None


def quads(mask, min_area):
    """The 4-corner outlines of the biggest shapes in a black-and-white mask."""
    # RETR_EXTERNAL keeps only outer outlines; CHAIN_APPROX_SIMPLE stores only their end points
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    # the three biggest shapes are enough
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(contour) < min_area:
            break
        corners = four_corners(contour)
        if corners is not None:
            found.append(order_corners(corners))
    return found


def side_strips(corners, width):
    """For each side of a 4-corner shape: a thin strip just inside it and one just outside it."""
    centre = corners.mean(axis=0)
    strips = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        # leave out the ends of the side, where two sides meet
        a, b = a + 0.1 * (b - a), b - 0.1 * (b - a)
        # a unit vector at a right angle to the side, pointing into the shape
        normal = np.array([a[1] - b[1], b[0] - a[0]], dtype=np.float32)
        normal /= np.linalg.norm(normal) + 1e-6
        if np.dot(centre - a, normal) < 0:
            normal = -normal
        inside = np.array([a, b, b + width * normal, a + width * normal])
        outside = np.array([a, b, b - width * normal, a - width * normal])
        strips.append((inside, outside))
    return strips


def contrast(grey, corners):
    """How clearly the shape's border is a paper edge: the weakest of its 4 sides.

    Each side gets: brightness of a strip just inside it minus brightness of a strip just outside it.
    If the outside strip falls off the photo (the page touches the photo's edge), the inside strip is
    compared with the average brightness outside the whole shape instead. A real page has paper inside
    and table outside on all 4 sides; a wrong shape usually has table inside on at least one side.
    """
    width = max(6, min(grey.shape) // 30)
    # the average brightness of everything outside the shape
    shape = np.zeros(grey.shape, np.uint8)
    cv2.fillConvexPoly(shape, corners.astype(np.int32), 255)
    if cv2.countNonZero(shape) == shape.size:
        return 0.0
    background = cv2.mean(grey, mask=cv2.bitwise_not(shape))[0]
    sides = []
    for inside, outside in side_strips(corners, width):
        masks = []
        for strip in (inside, outside):
            mask = np.zeros(grey.shape, np.uint8)
            cv2.fillConvexPoly(mask, strip.astype(np.int32), 255)
            masks.append(mask)
        inside_mean = cv2.mean(grey, mask=masks[0])[0]
        # pixels of the outside strip that are inside the photo; fewer than a third: use the background
        if cv2.countNonZero(masks[1]) < cv2.countNonZero(masks[0]) / 3:
            sides.append(inside_mean - background)
        else:
            sides.append(inside_mean - cv2.mean(grey, mask=masks[1])[0])
    return float(min(sides))


def masks(small):
    """Four black-and-white pictures in which the page may stand out, each from a different idea."""
    # grey, then a blur so paper texture and printed text don't create edges
    grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    # 1. edges: strong changes in brightness, thickened so small gaps in the outline close up
    edges = cv2.dilate(cv2.Canny(grey, 50, 150), np.ones((5, 5), np.uint8), iterations=2)
    # 2. brightness: Otsu's method picks the threshold that best splits bright from dark
    _, bright = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 3. no colour: paper is grey or white (low saturation), a wooden table is orange (high saturation)
    saturation = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1], (7, 7), 0)
    _, pale = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 1b. softer edges: lower thresholds and more thickening, for faint borders with small gaps
    soft = cv2.dilate(cv2.Canny(grey, 20, 60), np.ones((5, 5), np.uint8), iterations=4)
    # fill the holes that the printed text leaves in the two area masks
    close = np.ones((25, 25), np.uint8)
    return grey, {
        "edges": edges,
        "soft edges": soft,
        "brightness": cv2.morphologyEx(bright, cv2.MORPH_CLOSE, close),
        "no colour": cv2.morphologyEx(pale, cv2.MORPH_CLOSE, close),
    }


def find_page(image):
    """Find the page in a colour photo. Gives back its 4 corners in the photo's pixels and the method."""
    # work on a smaller copy; remember the scale to go back to full size
    scale = WORK_HEIGHT / image.shape[0]
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    min_area = MIN_PAGE_SHARE * small.shape[0] * small.shape[1]
    grey, all_masks = masks(small)
    # every 4-corner shape from every mask is a candidate; the one with the clearest border wins
    best, best_score, best_method = None, MIN_CONTRAST, "not found"
    for method, mask in all_masks.items():
        for corners in quads(mask, min_area):
            score = contrast(grey, corners)
            if score > best_score:
                best, best_score, best_method = corners, score, method
    if best is None:
        return None, "not found"
    # back to the full-size photo
    return best / scale, best_method


def warp(image, corners):
    """Cut out the page and flatten it, as if seen straight from above."""
    top_left, top_right, bottom_right, bottom_left = corners
    # the flat page is as wide as the longer of its top and bottom edges, and as tall as the longer side
    width = int(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)))
    height = int(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)))
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    # the 3x3 matrix that moves each corner of the photo's page to a corner of the flat rectangle
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, matrix, (width, height))


def clean(page):
    """Turn the flat page into a clean black-and-white scan, even with shadows on it."""
    grey = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    # adaptive threshold: each pixel is compared with the average of its neighbourhood,
    # so a shadow that darkens one corner doesn't turn it black
    block = max(31, (min(grey.shape) // 20) | 1)
    return cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 15)


def scan(image):
    """The whole scanner. Gives back a dict with the corners, the method, the flat page and the clean scan."""
    corners, method = find_page(image)
    if corners is None:
        return {"corners": None, "method": method, "page": None, "scan": None}
    page = warp(image, corners)
    return {"corners": corners, "method": method, "page": page, "scan": clean(page)}


def draw_outline(image, corners, colour=(0, 200, 0)):
    """A copy of the photo with the found page outline drawn on it."""
    out = image.copy()
    thickness = max(3, image.shape[0] // 200)
    cv2.polylines(out, [corners.astype(np.int32)], isClosed=True, color=colour, thickness=thickness)
    for x, y in corners.astype(int):
        cv2.circle(out, (x, y), thickness * 3, (0, 0, 255), -1)
    return out


def main():
    """Scan every image in a folder and save the outline, the flat page and the clean scan."""
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*.png")) + sorted(source.glob("*.jpg")):
        image = cv2.imread(str(path))
        result = scan(image)
        print(f"{path.name:20} {result['method']}")
        if result["corners"] is not None:
            cv2.imwrite(str(target / f"{path.stem}_outline.jpg"), draw_outline(image, result["corners"]))
            cv2.imwrite(str(target / f"{path.stem}_scan.png"), result["scan"])


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
