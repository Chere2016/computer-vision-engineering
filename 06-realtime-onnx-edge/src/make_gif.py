"""Turn a part of an .mp4 video into a small GIF for the README.

uv run python src/make_gif.py runs/live_test.mp4 outputs/live_demo.gif --start 20 --seconds 8
"""

import argparse

import cv2
from PIL import Image


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video")
    parser.add_argument("gif")
    parser.add_argument("--start", type=float, default=0, help="first second to use")
    parser.add_argument("--seconds", type=float, default=6, help="how long the GIF lasts")
    parser.add_argument("--width", type=int, default=480, help="GIF width in pixels (smaller = smaller file)")
    parser.add_argument("--fps", type=float, default=5, help="GIF frames per second")
    args = parser.parse_args()

    video = cv2.VideoCapture(args.video)
    video_fps = video.get(cv2.CAP_PROP_FPS) or 20
    step = max(round(video_fps / args.fps), 1)  # keep 1 frame in every `step`
    first, last = round(args.start * video_fps), round((args.start + args.seconds) * video_fps)
    frames, number = [], 0
    while number < last:
        ok, frame = video.read()
        if not ok:
            break
        if number >= first and (number - first) % step == 0:
            height = round(frame.shape[0] * args.width / frame.shape[1])
            small = cv2.resize(frame, (args.width, height), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        number += 1
    if not frames:
        raise SystemExit("no frames in that part of the video")
    # duration: milliseconds per frame, the real time between kept frames; loop=0: repeat forever
    frames[0].save(
        args.gif,
        save_all=True,
        append_images=frames[1:],
        duration=1000 * step / video_fps,
        loop=0,
        optimize=True,
    )
    print(f"{len(frames)} frames -> {args.gif}")


if __name__ == "__main__":
    main()
