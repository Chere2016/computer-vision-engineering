"""Download Oxford-IIIT Pets into data/ (not stored in git) and save the photos as JPEG files.

    data/pets/images/   7,349 photos of 37 cat and dog breeds
    data/pets/train.csv the official "trainval" part: 3,680 photos (image_id, label)
    data/pets/test.csv  the official "test" part: 3,669 photos

The dataset is by Parkhi, Vedaldi, Zisserman and Jawahar (University of Oxford, 2012), licence CC BY-SA 4.0.
We download the copy kept by timm on Hugging Face: the same photos and the same split as the
original, packed in two Parquet files (a table with one photo per row). The original server
was very slow when this lab was made.

Run it with:  uv run python get_data.py
"""

import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

LAB = Path(__file__).resolve().parent
DATA = LAB / "data"
URL = "https://huggingface.co/datasets/timm/oxford-iiit-pet/resolve/main/data/{split}-00000-of-00001.parquet"
# the exact sizes of the two files, to know a download is complete
SIZES = {"train": 377_611_203, "test": 412_654_113}


def download(url, target, size, tries=10):
    """Download a big file. If the connection stops, continue from where it stopped (HTTP Range)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        have = target.stat().st_size if target.exists() else 0
        if have == size:
            return
        print(f"downloading {target.name}: {have / 1e6:.0f} of {size / 1e6:.0f} MB (try {attempt})")
        # ask only for the bytes we don't have yet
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
    images = DATA / "pets" / "images"
    images.mkdir(parents=True, exist_ok=True)
    for split in ["train", "test"]:
        parquet = DATA / "parquet" / f"{split}.parquet"
        download(URL.format(split=split), parquet, SIZES[split])
        table = pq.read_table(parquet).to_pandas()
        # each row holds the JPEG file's bytes: write them out unchanged
        for image, image_id in zip(table["image"], table["image_id"]):
            path = images / f"{image_id}.jpg"
            if not path.exists():
                path.write_bytes(image["bytes"])
        table[["image_id", "label"]].to_csv(DATA / "pets" / f"{split}.csv", index=False)
        print(f"{split}: {len(table)} photos, {table['label'].nunique()} breeds")


if __name__ == "__main__":
    main()
