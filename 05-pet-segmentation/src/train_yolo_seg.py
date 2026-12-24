"""Fine-tune YOLO26n-seg on the same pet photos and masks as the U-Net.

    uv run python src/make_yolo_seg.py      # once: the masks as YOLO polygons
    uv run python src/train_yolo_seg.py

YOLO-seg is a detector with a mask added: for each object it finds, it gives a box, a class and a mask.
It starts from weights trained on COCO, which already has cats and dogs among its 80 classes.
Photos at 320 pixels, as for the U-Net, so the two are compared at the same size.
Results go to runs/yolo_seg/ (not in git).
"""

import sys
from pathlib import Path

from ultralytics import YOLO, settings

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.data import SIZE

# no anonymous usage data sent to Ultralytics
settings.update({"sync": False})


def main():
    model = YOLO(str(LAB / "models" / "yolo26n-seg.pt"))
    model.train(
        data=str(LAB / "data" / "yolo_seg.yaml"),
        epochs=30,
        imgsz=SIZE,
        batch=32,
        # 2 helper processes keep the memory use low on a 13 GB laptop
        workers=2,
        seed=0,
        project=str(LAB / "runs"),
        name="yolo_seg",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
