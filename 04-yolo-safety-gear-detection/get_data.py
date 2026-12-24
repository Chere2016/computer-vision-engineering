"""Download what this lab uses into data/ (not stored in git).

    data/construction-ppe/       the Construction-PPE dataset from Ultralytics (AGPL-3.0): photos of building
                                 sites with boxes for helmets, vests, gloves, boots, goggles, people and
                                 forklifts, and for missing gear (no_helmet, no_vest, ...)
    data/construction-ppe.yaml   the dataset description YOLO reads, pointing at the folder above
    data/videos/                 short public videos for the tracking task

Run it with:  uv run python get_data.py
"""

import urllib.request
import zipfile
from pathlib import Path

# this lab's folder and its data folder
LAB = Path(__file__).resolve().parent
DATA = LAB / "data"
PPE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
# OpenCV's sample video (Apache 2.0): 80 seconds of people walking across a square, fixed camera
VIDEOS = {
    "vtest.avi": "https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi",
}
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


def download(url, target):
    """Download a file once; skip it if it is already there."""
    if target.exists():
        print(f"already there: {target.relative_to(LAB)}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, target)


def main():
    # the dataset: a zip with images/ and labels/ folders, each split into train/val/test
    archive = DATA / "construction-ppe.zip"
    download(PPE_URL, archive)
    if not (DATA / "construction-ppe").exists():
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(DATA)
    root = DATA / "construction-ppe"
    splits = sorted(p.name for p in (root / "images").iterdir() if p.is_dir())
    print("splits:", {s: len(list((root / "images" / s).glob("*"))) for s in splits})
    # the YAML file YOLO reads: where the photos are and what the class numbers mean
    lines = [f"path: {root}"] + [f"{s}: images/{s}" for s in splits] + ["names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(NAMES)]
    (DATA / "construction-ppe.yaml").write_text("\n".join(lines) + "\n")
    for name, url in VIDEOS.items():
        download(url, DATA / "videos" / name)


if __name__ == "__main__":
    main()
