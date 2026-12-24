"""Get what this lab uses into data/ and models/ (neither is stored in git).

    data/construction-ppe/       the Construction-PPE dataset from Ultralytics (AGPL-3.0), to measure mAP and
                                 to calibrate the INT8 model
    data/construction-ppe.yaml   the dataset description YOLO reads
    data/videos/vtest.avi        OpenCV's sample video (Apache 2.0), to test the live script without a webcam
    models/ppe_yolo26n.pt        the safety gear detector trained in lab 04 (640 pixels)

Run it with:  uv run python get_data.py
The detector is not downloaded: it is copied from the lab 04 folder next to this one. If it is not there,
train it first with lab 04's src/train.py (5 minutes on a laptop GPU).
"""

import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

LAB = Path(__file__).resolve().parent
DATA = LAB / "data"
FILES = {
    # (address, size in bytes): the size tells when a download is complete
    "construction-ppe.zip": (
        "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip",
        647_666_037,
    ),
    "videos/vtest.avi": ("https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi", 8_131_690),
}
LAB_04_MODEL = LAB.parent / "04-yolo-safety-gear-detection" / "runs" / "ppe_yolo26n" / "weights" / "best.pt"
# the 12 classes in the order of the label numbers (from Ultralytics' construction-ppe.yaml)
NAMES = [
    "helmet",
    "gloves",
    "vest",
    "boots",
    "goggles",
    "Person",
    "no_helmet",
    "no_goggle",
    "no_gloves",
    "no_boots",
    "forklift",
    "no_vest",
]


def download(url, target, size, tries=10):
    """Download a big file. If the connection stops, continue from where it stopped (HTTP Range)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        have = target.stat().st_size if target.exists() else 0
        if have == size:
            return
        print(f"downloading {target.name}: {have / 1e6:.0f} of {size / 1e6:.0f} MB (try {attempt})")
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            # the timeout stops a frozen connection after 30 seconds instead of waiting forever
            with urllib.request.urlopen(request, timeout=30) as answer, open(target, "ab") as out:
                while chunk := answer.read(1 << 20):
                    out.write(chunk)
        except OSError as error:
            print(f"  stopped: {error}; trying again")
            time.sleep(5)
    raise RuntimeError(f"could not download {url}")


def main():
    for name, (url, size) in FILES.items():
        download(url, DATA / name, size)
    root = DATA / "construction-ppe"
    if not root.exists():
        with zipfile.ZipFile(DATA / "construction-ppe.zip") as zipped:
            zipped.extractall(DATA)
    splits = sorted(p.name for p in (root / "images").iterdir() if p.is_dir())
    print("photos:", {s: len(list((root / "images" / s).glob("*"))) for s in splits})
    # the YAML file YOLO reads: where the photos are and what the class numbers mean
    lines = [f"path: {root}"] + [f"{s}: images/{s}" for s in splits] + ["names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(NAMES)]
    (DATA / "construction-ppe.yaml").write_text("\n".join(lines) + "\n")
    model = LAB / "models" / "ppe_yolo26n.pt"
    if not model.exists():
        if not LAB_04_MODEL.exists():
            raise SystemExit("No detector found: train it in lab 04 first (src/train.py there).")
        model.parent.mkdir(exist_ok=True)
        shutil.copy(LAB_04_MODEL, model)
    print(f"detector: {model.relative_to(LAB)}")


if __name__ == "__main__":
    main()
