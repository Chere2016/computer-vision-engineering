# Pet segmentation: U-Net vs YOLO26-seg, and SAM 2.1 for labelling

Three ways to find the exact pixels of a cat or dog in a photo, compared on the same 3,669 test photos of Oxford-IIIT Pets: a U-Net with a pretrained encoder, YOLO26n-seg, and SAM 2.1 used as a labelling tool with no training at all.

**Result:** the U-Net reaches **0.970 mean IoU** (Dice 0.982), against 0.926 for YOLO26n-seg. YOLO is 15 times smaller and 3 times faster on a CPU, but its edges are rougher. SAM 2.1, from a detector's box and with no training on pets, scores 0.955 on 50 photos. A quality check and 7 (simulated) correction clicks raise that to 0.970. The 5 "worst" test photos turned out to be **wrong labels in the dataset**, not model errors.

![U-Net and YOLO26n-seg on test photos](outputs/unet_vs_yolo.jpg)

## The basics

**Segmentation** gives an answer for every pixel: here, pet or not pet. Classification gives one answer per photo, detection a box. A box around a lying cat is half background; a mask follows its outline. It's used to measure tumours in scans, find weeds in field photos and find the road for self-driving cars.

![Classification, detection, segmentation](images/tasks.png)

Each photo comes with a **trimap**: every pixel is pet, background, or *border*, a thin unsure strip around the pet. Border pixels are left out of training and scores.

A **U-Net** shrinks the photo to learn *what* is in it, then grows it back to find *where* exactly. Skip connections carry the sharp detail across. Here the shrinking half (the encoder) is a ResNet-34 pretrained on ImageNet.

![U-Net](images/unet.png)

Masks are scored with **IoU** and **Dice**: both 1.0 for a perfect mask, 0 for no overlap.

![IoU and Dice](images/iou_dice.png)

| Word | Meaning |
|---|---|
| **mask** | a picture the size of the photo saying, for each pixel, pet or not |
| **encoder / decoder** | the shrinking half / the growing half of a U-Net |
| **Dice loss** | a training loss that rewards overlap of the whole mask; it helps when the object is small |
| **YOLO-seg** | a YOLO detector with an extra head that gives a mask for each box |
| **SAM** | Segment Anything Model (Meta): makes a mask for any object from a prompt, with no training |
| **prompt** | what you give SAM: a box, or clicks saying "this is the object" / "this is not" |

## 1. Two trained models on the same test photos

Same split as my transfer-learning lab: 3,311 training, 369 validation and the official 3,669 test photos. Both trained at 320 × 320 pixels on an RTX 4060 laptop GPU.

- [src/train_unet.py](src/train_unet.py): U-Net (segmentation-models-pytorch), loss = cross-entropy + Dice, 20 epochs, **10.5 minutes**.
- [src/make_yolo_seg.py](src/make_yolo_seg.py) turns each trimap into outline polygons (7,545 of them), then [src/train_yolo_seg.py](src/train_yolo_seg.py) fine-tunes YOLO26n-seg from COCO weights, 30 epochs, **6.2 minutes**.

[src/evaluate.py](src/evaluate.py) scores both at each photo's own size; [src/speed.py](src/speed.py) times the networks alone on one photo.

| | U-Net (ResNet-34) | YOLO26n-seg |
|---|---|---|
| mean IoU per photo | **0.970** | 0.926 |
| mean Dice per photo | **0.982** | 0.958 |
| IoU over all pixels | **0.963** | 0.923 |
| parameters | 24.4 M | **2.7 M** |
| file size | 98 MB | **6.6 MB** |
| one photo, GPU (RTX 4060) | **4.8 ms** | 7.3 ms |
| one photo, CPU | 94 ms | **31 ms** |

![IoU per photo](outputs/iou_per_photo.png)

**Where YOLO loses: the edges.** Both models badly fail (IoU below 0.5) on a similar few photos (29 and 36). But the U-Net's typical photo is almost perfect (median 0.996) and YOLO's is 0.952. YOLO builds its masks on a grid 4 times coarser than its input and learns from polygons that smooth the outline.

**Speed depends on the hardware.** On the CPU the small YOLO is 3 times faster. On the GPU the U-Net is faster: a GPU handles big layers in one go, while YOLO's many small layers each carry a fixed start-up cost.

## 2. The worst photos are label mistakes

![The U-Net's five worst test photos](outputs/unet_worst.jpg)

All five have a broken trimap: two mark **no pet at all**, three are **inverted** (the pet marked as background). Against the inverted labels, the U-Net's masks score 1.00. Of the 29 photos where the U-Net scores below 0.5, **10 are broken labels** and 19 are real mistakes (often hairless Sphynx cats, and dogs half hidden behind things). The broken labels cost about 0.003 of mean IoU; the scores above keep the official labels.

## 3. SAM 2.1 as a labelling tool

Drawing a mask by hand takes minutes. [src/auto_label.py](src/auto_label.py) runs the workflow labelling teams use, on 50 random test photos:

1. **Box:** the COCO YOLO26n detector finds the cat or dog.
2. **Mask:** SAM 2.1 (base) turns the box into a mask.
3. **Check, with no true mask needed:** if SAM and the U-Net disagree (IoU between them below 0.90), a person should look.
4. **Fix:** on a flagged mask that isn't good enough, click the biggest wrong area ("pet" or "not pet") and SAM redraws, at most 3 clicks.

**The clicks are simulated:** the script finds the biggest wrong area using the true mask and clicks in its middle, as a careful person would. No person clicked these photos. For real hand corrections, [label_tool.py](label_tool.py) is the same workflow as a small local web page: you click, SAM redraws, you save the mask.

| | Value |
|---|---|
| mean IoU, SAM from a box alone | 0.955 |
| flagged for a person | 14 of 50 |
| mean IoU of flagged / not flagged | 0.885 / 0.982 |
| bad masks (IoU < 0.85) caught by the check | 2 of 3 |
| simulated clicks | 7 |
| mean IoU after clicks, all 50 | **0.970** |

![SAM masks before and after clicks](outputs/auto_label_examples.png)

The three bad photos each show a limit:

- **The detector failed:** it called a hairless Sphynx cat a *person*, so SAM got the whole photo as its box and chose the blanket. Clicks only got it to 0.73: the fix is a new box.
- **The box held more than the pet:** a dog lying on a cushion. SAM kept "dog + cushion" even after 3 clicks on the cushion.
- **Both models made the same mistake:** a dog in a sweater. SAM and the U-Net both left out the body, so they agreed and the check said "fine". An agreement check can't catch shared mistakes.

## When would I use each?

| | U-Net | YOLO26n-seg | SAM 2.1 |
|---|---|---|---|
| Test IoU here | **0.970** | 0.926 | 0.955 (50 photos, no training) |
| Needs labelled masks | yes | yes, as polygons | no: a box or clicks |
| One mask per object | no | **yes**, with box and class | one object per prompt |
| Best on | GPU | **CPU, phone, camera** | labelling, offline |

- **U-Net** when **edges matter** and there's one kind of thing to outline: tumour size, leaf area, road surface.
- **YOLO-seg** when you need **each object separately** (count them, track them) or must run on a **small device**. Accept rougher edges.
- **SAM** to **make the labels**: it turns minutes of drawing into seconds of checking. Then train a U-Net or YOLO on them for the product.

**Limits.** The hand corrections in the numbers are simulated, and SAM was tested on 50 photos, not the whole test set. Each model was trained once (one random seed), so small differences, under about 0.005 IoU, could be noise. The 0.04 gap between the U-Net and YOLO is far larger than that.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and, for training, an NVIDIA GPU (8 GB is enough).

```bash
uv sync                                  # install the exact package versions
uv run pytest                            # 7 quick tests, no data or model needed
uv run python get_data.py                # photos (790 MB), masks and 3 models into data/ and models/, not in git
uv run python src/train_unet.py          # about 11 min
uv run python src/make_yolo_seg.py       # masks -> YOLO polygons
uv run python src/train_yolo_seg.py      # about 6 min
uv run python src/evaluate.py            # both models on the 3,669 test photos
uv run python src/speed.py
uv run python src/auto_label.py          # SAM on 50 photos, with simulated clicks
uv run python label_tool.py              # fix masks with your own clicks: http://127.0.0.1:7860
uv run python make_images.py             # the pictures in this README
```

Training loads photos with 2 helper processes, to stay within a laptop's 13 GB of RAM.

The [notebook](notebooks/01_segmentation.ipynb) has every step, number and chart.

## Data and licences

- **Oxford-IIIT Pets** by Parkhi, Vedaldi, Zisserman and Jawahar (University of Oxford, 2012), licence CC BY-SA 4.0. Photos from the [timm copy on Hugging Face](https://huggingface.co/datasets/timm/oxford-iiit-pet), masks from the [original site](https://www.robots.ox.ac.uk/~vgg/data/pets/).
- **Ultralytics YOLO26 and its SAM 2.1 weights**: AGPL-3.0, fine for learning and open projects; a closed commercial product needs an Ultralytics enterprise licence. SAM 2 itself is by Meta (Apache 2.0).
- **segmentation-models-pytorch**: MIT.

## Tools

Python, PyTorch, segmentation-models-pytorch, Ultralytics YOLO26-seg, SAM 2.1, OpenCV, Gradio, pandas, matplotlib, pytest, ruff and uv.
