"""Download the photos this lab uses into data/ (not stored in git).

    data/receipts/   12 phone photos of receipts (PNG) from the CORD dataset (CC BY 4.0, by NAVER Clova)
    data/fruits.jpg  a sample photo from the OpenCV project, for the colour detection task

CORD is a public dataset of Indonesian shop receipts photographed with phones. Private details on
the receipts were already blurred by its authors. We take 12 photos from its validation part,
from easy (whole receipt on a plain table) to hard (crumpled paper, a hand, little contrast).

Run it with:  uv run python get_data.py
"""

# io holds the image bytes stored inside the dataset file
import io

# urllib downloads files; it comes with Python
import urllib.request

# Path builds folder and file paths
from pathlib import Path

# pandas reads the dataset file (a Parquet table with one image per row)
import pandas as pd

# this lab's folder and its data folder
LAB = Path(__file__).resolve().parent
DATA = LAB / "data"
# the CORD validation file: 100 receipts, 242 MB
CORD_URL = (
    "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/main/data/"
    "validation-00000-of-00001-cc3c5779fe22e8ca.parquet"
)
# the rows we use, chosen by looking at all 100 photos
RECEIPTS = [1, 5, 13, 17, 23, 26, 37, 60, 62, 72, 82, 95]
# the OpenCV sample photo, from the OpenCV project on GitHub (Apache 2.0 licence)
FRUITS_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/fruits.jpg"


def main():
    """Download what is missing."""
    (DATA / "receipts").mkdir(parents=True, exist_ok=True)
    # the dataset file, kept so a second run doesn't download it again
    cord_file = DATA / "cord_validation.parquet"
    if not cord_file.exists():
        print("downloading CORD validation file (242 MB)...")
        urllib.request.urlretrieve(CORD_URL, cord_file)
    # one row per receipt; the image column holds the PNG bytes
    table = pd.read_parquet(cord_file, columns=["image"])
    for row in RECEIPTS:
        path = DATA / "receipts" / f"cord_val_{row:02d}.png"
        path.write_bytes(io.BytesIO(table.loc[row, "image"]["bytes"]).getvalue())
    print(f"saved {len(RECEIPTS)} receipts in {DATA / 'receipts'}")
    # the fruit photo
    if not (DATA / "fruits.jpg").exists():
        urllib.request.urlretrieve(FRUITS_URL, DATA / "fruits.jpg")
    print("saved", DATA / "fruits.jpg")


# run main() only when the file is started as a script
if __name__ == "__main__":
    main()
