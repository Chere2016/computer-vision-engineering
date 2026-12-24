"""Live safety gear detection on a webcam or a video file, with frames per second (FPS) on screen.

    uv run python live.py --source 0                          # your webcam (press q to stop)
    uv run python live.py --source video.mp4 --save out.mp4 --no-show

Uses only ONNX Runtime, NumPy and OpenCV (see pyproject.toml in this folder): no PyTorch.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
from detector import Detector, draw


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=str(Path(__file__).parent.parent / "models" / "ppe_yolo26n.onnx"))
    parser.add_argument("--source", default="0", help="0 for the webcam, or a video file")
    parser.add_argument("--save", help="write the annotated video to this .mp4 file")
    parser.add_argument("--no-show", action="store_true", help="no window (for a computer without a screen)")
    parser.add_argument("--conf", type=float, default=0.25, help="lowest confidence to draw a box")
    parser.add_argument("--threads", type=int, help="CPU cores for the model (default: ONNX Runtime decides)")
    parser.add_argument("--seconds", type=float, help="stop after this many seconds")
    parser.add_argument("--report", help="add one line with the average FPS to this file (JSON lines)")
    args = parser.parse_args()

    detector = Detector(args.model, args.threads)
    # "0" means camera number 0; anything else is a file name
    capture = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not capture.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    writer = None
    fps, frames, model_ms, start = 0.0, 0, 0.0, time.perf_counter()
    while True:
        tick = time.perf_counter()
        ok, frame = capture.read()
        if not ok:
            break  # end of the video, or the camera stopped
        model_tick = time.perf_counter()
        boxes, scores, classes = detector(frame, args.conf)
        this_ms = (time.perf_counter() - model_tick) * 1000
        # smoothed like the FPS; the first frame starts the average at its own time
        model_ms = 0.9 * model_ms + 0.1 * this_ms if frames else this_ms
        draw(frame, boxes, scores, classes, detector.names)
        # FPS of the whole loop (read + detect + draw), smoothed so the number doesn't flicker
        now = 1 / max(time.perf_counter() - tick, 1e-6)
        fps = 0.9 * fps + 0.1 * now if frames else now
        label = f"FPS {fps:.0f} | detector {model_ms:.0f} ms | ONNX Runtime, CPU"
        cv2.rectangle(frame, (0, 0), (len(label) * 11 + 10, 30), (0, 0, 0), -1)
        cv2.putText(frame, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if args.save:
            if writer is None:
                height, width = frame.shape[:2]
                # save at the source's own speed (a webcam usually says 30), so the video plays in real time
                source_fps = capture.get(cv2.CAP_PROP_FPS) or 30
                writer = cv2.VideoWriter(
                    args.save, cv2.VideoWriter_fourcc(*"mp4v"), source_fps, (width, height)
                )
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("Safety gear detection (q to stop)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frames += 1
        if args.seconds and time.perf_counter() - start > args.seconds:
            break
    seconds = time.perf_counter() - start
    print(f"{frames} frames in {seconds:.1f} s: {frames / seconds:.1f} FPS on average")
    if args.report:
        line = {"model": Path(args.model).name, "threads": args.threads or "all", "frames": frames}
        line |= {"seconds": round(seconds, 2), "average FPS": round(frames / seconds, 1)}
        with open(args.report, "a") as report:
            report.write(json.dumps(line) + "\n")
    capture.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
