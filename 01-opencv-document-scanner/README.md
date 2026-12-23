# Document scanner with OpenCV

Classic image processing with OpenCV, without deep learning, ending in a document scanner like the ones in phone apps. It finds a receipt in a photo, flattens it as if the camera were straight above, and turns it into a clean black-and-white scan.

**Result:** on 12 real phone photos of receipts it found the right page in 9, said "not found" in 3, and **never drew a wrong outline**. On 100 synthetic photos with known corners it found every page, with an average corner error of **1.9 pixels** on a 1280-pixel photo.

![Page found, flattened and cleaned](outputs/scanner_steps.png)

## The basics: an image is a table of numbers

A photo is a grid of tiny squares called **pixels**. For the computer, each pixel is just a number: 0 is black, 255 is white. A colour photo has three numbers per pixel (blue, green, red), so it's a 3D array of shape (height, width, 3).

![An image is numbers](images/image_as_array.png)

In the window above, the numbers jump from about 90 (the table) to about 170 (the paper). **That jump is an edge.** Every method in this lab is a way of finding or using jumps like this one.

| Word | Meaning |
|---|---|
| **BGR / RGB** | the order of the 3 colour numbers. OpenCV uses BGR, most other tools use RGB. Forgetting to convert swaps red and blue. |
| **grey** | one number per pixel: only brightness |
| **HSV** | colour as hue (which colour), saturation (how colourful) and value (how bright). Good for "find everything green". |
| **blur** | each pixel becomes an average of its neighbours. Removes small noise. |
| **threshold** | each pixel becomes black or white, by comparing it with a limit |
| **Canny** | an edge finder: keeps pixels where the brightness changes fast |
| **morphology** | growing (dilate) or shrinking (erode) white areas, to fill holes or remove specks |
| **contour** | the outline of a white area, as a list of points |
| **perspective warp** | moving the 4 corners of a tilted page to the 4 corners of a flat rectangle, and every pixel with them |

## 1. Image basics

[notebooks/01_image_basics.ipynb](notebooks/01_image_basics.ipynb) loads a photo and shows the array behind it, the BGR mistake, resizing, cropping, the grey and HSV channels, blur, three kinds of threshold, Canny and the four morphology operations.

![Processing steps](outputs/processing_steps.png)

Otsu's threshold splits paper from table, and **close** fills the holes the text leaves, so the receipt becomes one white shape: the first step towards finding the page.

## 2. Find a coloured object

Still in the first notebook: keep the pixels whose hue is green, clean the mask, take the biggest green area and draw its box. The kiwi is green too, but smaller, so the lime wins.

![Colour detection](outputs/colour_detection.png)

This works in a controlled scene, and breaks when the light colour changes or the background has the same colour. A trained detector (lab CV4) doesn't have that problem.

## 3. The document scanner

The code is in [src/scanner.py](src/scanner.py), explained step by step in [notebooks/02_document_scanner.ipynb](notebooks/02_document_scanner.ipynb).

1. **Four masks.** No single trick finds the page in every photo, so the scanner makes four black-and-white masks from different ideas: strong edges, faint edges, brightness (Otsu) and "no colour" (paper is white, a wooden table is orange).

   ![The four masks](outputs/scanner_masks.png)

2. **4-corner shapes.** In each mask it traces the outlines of the biggest white areas, and simplifies each one until 4 corners are left.
3. **The clearest border wins.** A real page has paper inside and table outside **on all 4 sides**. For each side, the scanner compares a thin strip just inside with a thin strip just outside. A shape's score is its **weakest side**, so a shape that is half page and half table scores low. If no shape scores above 10, the answer is "not found", not a guess.
4. **Flatten.** `cv2.getPerspectiveTransform` computes the matrix that moves the 4 corners to an upright rectangle, and `cv2.warpPerspective` applies it to the full-size photo.
5. **Clean.** An adaptive threshold compares each pixel with its own neighbourhood, so shadows don't turn black, only the text does.

## Results

**12 real receipt photos** from the CORD dataset, taken by people with phones, on different tables and in different light. Each outline was checked by eye.

![Results on 12 receipts](outputs/receipts_results.jpg)

| Result | Photos |
|---|---|
| Correct outline | 9 |
| "Not found" | 3 (receipts 05, 23 and 72) |
| Wrong outline | **0** |

Why the three failures fail:

| Photo | Problem |
|---|---|
| 05 | a pale receipt on a pale table: little contrast on any side |
| 23 | curled paper with a shadow: the edges aren't straight lines |
| 72 | curled, on a dark background, and cut off by the photo's edge: there aren't 4 real corners |

All three break the method's basic assumption: a flat page with 4 straight edges that stands out from the table. Lowering the limit would accept receipt 23, but also a wrong outline in receipt 05, so I kept it. "Not found" is the safe answer: an app can then ask the user to tap the corners. A wrong outline would silently cut off part of the receipt.

**100 synthetic photos.** By eye I can say "correct" but not "how close". [src/synthetic.py](src/synthetic.py) makes fake photos: a page tilted at a random angle on a random textured background. The true corners are known, so the error can be measured.

| | Value |
|---|---|
| Pages found | 100 of 100 |
| Average corner error | 1.92 pixels |
| 95% of corners within | 3.22 pixels |
| Worst corner | 3.99 pixels |

![Corner error](outputs/synthetic_accuracy.png)

Synthetic photos are the easy case (straight edges, no shadows), so this is the best the method can do. The real photos show its limits.

**Tests.** [tests/test_scanner.py](tests/test_scanner.py) has 8 tests: corner order, corners within 1% on 5 synthetic photos, the flattened page's shape, and "not found" on a photo with no page.

**Limits.** The lab asked for my own phone photos. I tested on public photos from CORD, so the results above are on other people's photos, not mine. The command below runs the scanner on any folder of photos.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync                                    # install the exact package versions
uv run python get_data.py                  # download the photos into data/ (about 250 MB, not in git)
uv run pytest                              # run the 8 tests
uv run python src/scanner.py data/receipts outputs/scans   # scan a folder of photos
```

To scan your own photos, put them (`.jpg` or `.png`) in a folder and give that folder to the last command. The notebooks are in `notebooks/`. `make_images.py` redraws the picture in `images/`.

## Data

- **CORD v2** receipts by NAVER Clova ([dataset page](https://huggingface.co/datasets/naver-clova-ix/cord-v2)), licence CC BY 4.0. Private details on the receipts were blurred by the dataset's authors. `get_data.py` downloads the validation file and saves 12 photos, from easy to hard.
- **fruits.jpg** from the [OpenCV samples](https://github.com/opencv/opencv/tree/4.x/samples/data), Apache 2.0 licence.

## Tools

Python, OpenCV, NumPy, matplotlib, pandas, pytest, ruff and uv.
