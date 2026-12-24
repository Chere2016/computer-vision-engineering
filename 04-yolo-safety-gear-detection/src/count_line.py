"""Track people in a video and count how many cross a line, in each direction.

    uv run python src/count_line.py data/videos/vtest.avi outputs/counting.mp4

Detection finds the boxes in each frame on its own. **Tracking** links the boxes of the same person
from one frame to the next and gives each person a number (an ID) that stays the same. With IDs we
can follow each person's path and see the moment it crosses the line. Without IDs, a person standing
on the line would be counted again in every frame.
"""

import itertools
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO, settings

LAB = Path(__file__).resolve().parents[1]
settings.update({"sync": False})
# the COCO-pretrained model: "person" is class 0 of its 80 classes
MODEL = LAB / "models" / "yolo26n.pt"
PERSON = 0
# a dead zone of 15 pixels on each side of the line: a person standing on the line moves a little
# from frame to frame, and without this band each small move would count as a crossing
MARGIN = 15


def side(x, line_x, margin=MARGIN):
    """-1 clearly left of the line, +1 clearly right of it, 0 inside the dead zone."""
    if x < line_x - margin:
        return -1
    if x > line_x + margin:
        return 1
    return 0


def crossings(xs, line_x, margin=MARGIN):
    """The crossings of one track, from its x positions in time order: a list of +1 (left to right)
    and -1 (right to left). Positions inside the dead zone are skipped; a crossing is a change from
    clearly one side to clearly the other."""
    sides = [s for s in (side(x, line_x, margin) for x in xs) if s != 0]
    return [after for before, after in itertools.pairwise(sides) if before != after]


def count_crossings(tracks, line_x, margin=MARGIN):
    """From {track ID: [x positions in time order]}, count left-to-right and right-to-left crossings."""
    all_crossings = [c for xs in tracks.values() for c in crossings(xs, line_x, margin)]
    return all_crossings.count(1), all_crossings.count(-1)


def main():
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    model = YOLO(str(MODEL))
    video = cv2.VideoCapture(str(source))
    fps, width, height = video.get(cv2.CAP_PROP_FPS), int(video.get(3)), int(video.get(4))
    video.release()
    # a vertical line in the middle of the picture
    line_x = width // 2
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    # every position of every track, in time order: the bottom middle of the box (where the feet are)
    tracks = {}
    counted_ids = set()
    left_to_right = right_to_left = 0
    start = time.time()
    frames = 0
    # stream=True: one frame at a time, so a long video doesn't fill the memory.
    # persist=True: keep the tracks from one frame to the next. ByteTrack is the default tracker.
    for result in model.track(
        str(source), stream=True, persist=True, classes=[PERSON], conf=0.3, verbose=False
    ):
        frame = result.orig_img.copy()
        frames += 1
        if result.boxes.id is not None:
            for (x1, y1, x2, y2), track_id in zip(result.boxes.xyxy.tolist(), result.boxes.id.int().tolist()):
                foot_x = (x1 + x2) / 2
                path = tracks.setdefault(track_id, [])
                before = len(crossings(path, line_x))
                path.append(foot_x)
                # a new crossing: this person's list of crossings got longer with this position
                new = crossings(path, line_x)[before:]
                for direction in new:
                    if direction > 0:
                        left_to_right += 1
                    else:
                        right_to_left += 1
                    counted_ids.add(track_id)
                # green box once the person has crossed, blue before
                colour = (0, 200, 0) if track_id in counted_ids else (255, 140, 0)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, 2)
                cv2.putText(
                    frame, f"#{track_id}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2
                )
        # the line, its dead zone (thin lines) and the two counts
        cv2.line(frame, (line_x, 0), (line_x, height), (0, 0, 255), 2)
        for edge in (line_x - MARGIN, line_x + MARGIN):
            cv2.line(frame, (edge, 0), (edge, height), (0, 0, 255), 1)
        cv2.rectangle(frame, (0, 0), (330, 62), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"left to right: {left_to_right}",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"right to left: {right_to_left}",
            (8, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        writer.write(frame)
    writer.release()
    seconds = time.time() - start
    # the same count again from the stored paths: both ways must agree
    assert (left_to_right, right_to_left) == count_crossings(tracks, line_x)
    print(f"{frames} frames in {seconds:.1f} s ({frames / seconds:.0f} frames per second, tracking included)")
    print(f"{len(tracks)} track IDs; crossings: {left_to_right} left to right, {right_to_left} right to left")
    # how many times each person crossed: more than once can be a real return, or jitter on the line
    per_track = {i: len(crossings(xs, line_x)) for i, xs in tracks.items()}
    print("crossings per track ID:", {i: n for i, n in sorted(per_track.items()) if n})


if __name__ == "__main__":
    main()
