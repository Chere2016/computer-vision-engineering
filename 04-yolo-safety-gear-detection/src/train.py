"""Fine-tune YOLO26 on the Construction-PPE dataset.

    uv run python src/train.py                       # yolo26n, 50 epochs, photos at 640 pixels
    uv run python src/train.py --imgsz 1280 --batch 8 --name ppe_yolo26n_1280   # bigger photos, for small objects
    uv run python src/train.py --imgsz 1280 --batch 8 --name ppe_yolo26n_1280 --resume   # continue a stopped run

YOLO26n starts from weights trained on COCO (80 everyday classes, like person, car and dog), and learns
our 12 classes of safety gear. Results go to runs/<name>/ (not in git); the main numbers are copied
to outputs/results/<name>.json.
"""

import argparse
import json
import sys
from pathlib import Path

from ultralytics import YOLO, settings

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
# no anonymous usage data sent to Ultralytics
settings.update({"sync": False})


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--data", default=str(LAB / "data" / "construction-ppe.yaml"))
    parser.add_argument("--name", default="ppe_yolo26n")
    parser.add_argument("--epochs", type=int, default=50)
    # the size photos are resized to (long side), and how many go in one step
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    # helper processes that load and augment photos; each holds photos in memory (RAM, not GPU).
    # 8 at 1280 pixels filled a 13 GB laptop, so the default is 2
    parser.add_argument("--workers", type=int, default=2)
    # continue a stopped run from its last saved epoch (runs/<name>/weights/last.pt)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume:
        # the run folder remembers every setting, so only the weights file is needed
        YOLO(str(LAB / "runs" / args.name / "weights" / "last.pt")).train(resume=True, workers=args.workers)
    else:
        train(args)
    evaluate(args)


def train(args):
    """A new training run from the pretrained weights."""
    # the pretrained model; the .pt file is downloaded once into models/
    (LAB / "models").mkdir(exist_ok=True)
    model = YOLO(str(LAB / "models" / args.model))
    model.train(
        data=args.data,
        epochs=args.epochs,
        # photos are resized to 640 pixels on their long side (YOLO's usual size), or more for small objects
        imgsz=args.imgsz,
        # 16 photos of 640 pixels per step fit easily in 8 GB; 8 for 1280
        batch=args.batch,
        workers=args.workers,
        seed=0,
        # where the run folder is made: runs/<name>/
        project=str(LAB / "runs"),
        name=args.name,
        exist_ok=True,
        plots=True,
    )


def evaluate(args):
    """Evaluate the best weights of a run and save the main numbers to outputs/results/."""
    # the best weights (on validation mAP50-95), evaluated on the validation photos
    best = YOLO(str(LAB / "runs" / args.name / "weights" / "best.pt"))
    metrics = best.val(
        data=args.data,
        split="val",
        imgsz=args.imgsz,
        project=str(LAB / "runs"),
        name=f"{args.name}_val",
        exist_ok=True,
    )
    names = best.names
    result = {
        "name": args.name,
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map,
        "precision": metrics.box.mp,
        "recall": metrics.box.mr,
        # one AP50 and AP50-95 per class that appears in the validation photos
        "per_class": {
            names[int(c)]: {"AP50": float(metrics.box.ap50[i]), "AP50-95": float(metrics.box.ap[i])}
            for i, c in enumerate(metrics.box.ap_class_index)
        },
    }
    (LAB / "outputs" / "results").mkdir(parents=True, exist_ok=True)
    (LAB / "outputs" / "results" / f"{args.name}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_class"}, indent=1))


if __name__ == "__main__":
    main()
