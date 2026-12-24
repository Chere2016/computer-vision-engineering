"""Blur every face in a GIF, so a demo can be shared without showing who is in it.

uv run python src/blur_faces.py outputs/webcam_demo.gif outputs/webcam_demo.gif

It uses YuNet, a small face detector from OpenCV's model zoo (about 230 KB).
The model file is downloaded into models/ the first time.
"""

import argparse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence

MODEL = Path(__file__).resolve().parents[1] / "models" / "face_detection_yunet_2023mar.onnx"
MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def load_detector(width, height):
    """Download YuNet once if needed, then build a detector for frames of this size."""
    if not MODEL.exists():
        MODEL.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    # 0.6 = keep faces the detector is at least 60% sure about
    return cv2.FaceDetectorYN.create(str(MODEL), "", (width, height), score_threshold=0.6)


def find_face(detector, frame):
    """Return the most certain face as (x, y, w, h), or None if no face is found."""
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # OpenCV models expect blue-green-red order
    _, faces = detector.detect(bgr)  # one row per face: x, y, w, h, 5 landmarks, score
    if faces is None:
        return None
    best = max(faces, key=lambda row: row[-1])  # last column is the score
    return tuple(int(v) for v in best[:4])


def pixelate(frame, box, margin=0.5, blocks=6):
    """Cover a box (made bigger by `margin` on each side) with a few large blocks."""
    x, y, w, h = box
    # grow the box so hair, ears and chin are covered too
    x0, y0 = max(int(x - margin * w), 0), max(int(y - margin * h), 0)
    x1, y1 = min(int(x + w + margin * w), frame.shape[1]), min(int(y + h + margin * h), frame.shape[0])
    area = frame[y0:y1, x0:x1]
    # shrink to a few pixels, then blow back up: each pixel becomes a big flat block
    tiny = cv2.resize(area, (blocks, blocks), interpolation=cv2.INTER_AREA)
    frame[y0:y1, x0:x1] = cv2.resize(tiny, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("gif_in")
    parser.add_argument("gif_out")
    args = parser.parse_args()

    source = Image.open(args.gif_in)
    duration = source.info.get("duration", 200)  # milliseconds per frame, kept the same
    frames = [np.array(f.convert("RGB")) for f in ImageSequence.Iterator(source)]
    detector = load_detector(frames[0].shape[1], frames[0].shape[0])

    boxes = [find_face(detector, f) for f in frames]
    found = [i for i, b in enumerate(boxes) if b is not None]
    if not found:
        raise SystemExit("no face found: nothing was blurred, check the GIF by eye")
    # a frame where the detector missed the face reuses the nearest frame's box,
    # so no single frame ever shows the face
    boxes = [b if b is not None else boxes[min(found, key=lambda j: abs(j - i))] for i, b in enumerate(boxes)]
    for frame, box in zip(frames, boxes, strict=True):
        pixelate(frame, box)

    images = [Image.fromarray(f) for f in frames]
    images[0].save(
        args.gif_out, save_all=True, append_images=images[1:], duration=duration, loop=0, optimize=True
    )
    print(f"blurred {len(frames)} frames, face found by the detector in {len(found)}")


if __name__ == "__main__":
    main()
