"""Download Oxford-IIIT Pets with its pixel masks into data/ (not stored in git).

    data/pets/images/    7,349 photos of cats and dogs (JPEG)
    data/pets/trimaps/   one mask per photo (PNG): 1 = pet, 2 = background, 3 = the border between them
    data/pets/train.csv  the official "trainval" part: 3,680 photos
    data/pets/test.csv   the official "test" part: 3,669 photos

The dataset is by Parkhi, Vedaldi, Zisserman and Jawahar (University of Oxford, 2012), licence CC BY-SA 4.0.
The photos come from the copy kept by timm on Hugging Face (fast); the masks come from the original
server at Oxford (a 19 MB file). It also downloads the three starting models (175 MB) into models/.

Run it with:  uv run python get_data.py
"""

import hashlib
import tarfile
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

LAB = Path(__file__).resolve().parent
DATA = LAB / "data"
PHOTOS_URL = (
    "https://huggingface.co/datasets/timm/oxford-iiit-pet/resolve/main/data/{split}-00000-of-00001.parquet"
)
PHOTO_SIZES = {"train": 377_611_203, "test": 412_654_113}
MASKS_URL = "https://thor.robots.ox.ac.uk/pets/annotations.tar.gz"
MASKS_SIZE = 19_173_078
# the starting weights, from the Ultralytics release page (AGPL-3.0), saved into models/
MODELS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}"
MODEL_SIZES = {
    "yolo26n-seg.pt": 6_719_965,  # YOLO26n-seg pretrained on COCO: the start for our training
    "yolo26n.pt": 5_544_453,  # the COCO detector: gives SAM its box around the cat or dog
    "sam2.1_b.pt": 161_935_802,  # SAM 2.1, base size
}
# the checksum of the masks file published with the dataset: proves the download is complete and unchanged
MASKS_MD5 = "95a8c909bbe2e81eed6a22bccdf3f68f"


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
    pets = DATA / "pets"
    (pets / "images").mkdir(parents=True, exist_ok=True)
    # the photos
    for split in ["train", "test"]:
        parquet = DATA / "parquet" / f"{split}.parquet"
        download(PHOTOS_URL.format(split=split), parquet, PHOTO_SIZES[split])
        table = pq.read_table(parquet).to_pandas()
        for image, image_id in zip(table["image"], table["image_id"]):
            path = pets / "images" / f"{image_id}.jpg"
            if not path.exists():
                path.write_bytes(image["bytes"])
        table[["image_id", "label"]].to_csv(pets / f"{split}.csv", index=False)
        print(f"{split}: {len(table)} photos")
    # the masks
    archive = DATA / "annotations.tar.gz"
    download(MASKS_URL, archive, MASKS_SIZE)
    if hashlib.md5(archive.read_bytes()).hexdigest() != MASKS_MD5:
        raise RuntimeError("the masks file is damaged: delete data/annotations.tar.gz and run again")
    with tarfile.open(archive) as tar:
        # only the trimap PNGs; names like annotations/trimaps/Abyssinian_1.png (skip the "._" Mac files)
        members = [
            m for m in tar.getmembers()
            if m.name.startswith("annotations/trimaps/") and m.name.endswith(".png") and "/._" not in m.name
        ]  # fmt: skip
        (pets / "trimaps").mkdir(exist_ok=True)
        for member in members:
            member.name = Path(member.name).name
            tar.extract(member, pets / "trimaps", filter="data")
    print(f"masks: {len(list((pets / 'trimaps').glob('*.png')))}")
    # the model weights
    for name, size in MODEL_SIZES.items():
        download(MODELS_URL.format(name=name), LAB / "models" / name, size)
    print(f"models: {', '.join(MODEL_SIZES)}")


if __name__ == "__main__":
    main()
