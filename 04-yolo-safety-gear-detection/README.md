# Safety gear detection and people counting with YOLO26

A YOLO26 detector fine-tuned to find helmets, vests, gloves, boots, goggles and **missing** safety gear on building sites. I measured it with mAP, found what its worst mistakes have in common, and fixed the cause. A second part tracks people in a video and counts who crosses a line.

**Result:** after finding that the mistakes come from small, distant objects, training at 1,280 pixels instead of 640 raised **mAP50 from 0.748 to 0.835** and mAP50-95 from 0.532 to 0.605, at 5.3 ms per photo on a laptop GPU. The people counter runs at 30 to 50 frames per second, tracking included.

![Counting people who cross a line](outputs/counting.gif)

## The basics

**Object detection** finds every object in a photo: a box around it, its class and a confidence from 0 to 1. Classification (labs 02 and 03) gives only one label for the whole photo.

**YOLO** ("you only look once") is the most used family of real-time detectors: one pass of the network gives all the boxes at once. YOLO26n is the smallest version (2.4 million parameters), pretrained by Ultralytics on **COCO**: 118,000 photos with boxes for 80 everyday classes.

How a box is judged: by its **IoU** (intersection over union) with the true box.

![IoU explained](images/iou.png)

| Word | Meaning |
|---|---|
| **precision** | of the boxes the model drew, the share that are correct |
| **recall** | of the real objects, the share the model found |
| **AP** (average precision) | one number for the whole precision-recall trade-off of one class, 0 to 1 |
| **mAP50** | AP at IoU 0.5, averaged over classes. *Does it find the objects, with a roughly right box?* |
| **mAP50-95** | the average over IoU limits 0.50, 0.55 ... 0.95. *Are the boxes also tight?* Always lower |
| **tracking** | linking the boxes of the same object across video frames, giving each one a lasting ID number |

## 1. The pretrained model as it is

The COCO model finds the people on a building site without any training, but not their helmets or vests: those aren't COCO classes. This is why we fine-tune.

![Pretrained COCO model](outputs/pretrained_coco.jpg)

## 2. Fine-tuning on Construction-PPE

[Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) from Ultralytics: 800 training and 200 validation photos of building sites, factories and warehouses, with 12 classes: helmet, vest, gloves, boots, goggles, their "no_" versions (a person *without* that gear), Person and forklift. [src/train.py](src/train.py) fine-tunes YOLO26n for 50 epochs at 640 pixels: 5 minutes on an RTX 4060 laptop GPU.

| | Value |
|---|---|
| mAP50 | 0.748 |
| mAP50-95 | 0.532 |
| precision | 0.851 |
| recall | 0.688 |

![AP per class](outputs/ap_per_class.png)

Person is the easiest class (big, and COCO already knows people). The "no_" classes are the hardest: the model must notice that something is missing, in the right place. **no_goggle** is the worst (AP50 0.25): it's about the eyes, the smallest area on a person, and it has the fewest training boxes.

## 3. The five worst photos, and the fix

[src/failures.py](src/failures.py) matches each photo's predicted boxes with the true ones (IoU 0.5, confidence 0.25) and counts missed objects and false alarms. The 5 photos with the most errors (left: true boxes, right: predictions):

![The 5 worst photos](outputs/worst_five.jpg)

**What they have in common: small objects.** All five are wide shots with many workers far away. In the 20 worst photos, the median object is 0.026 of the photo's height. In the other 180 photos it's 0.088, more than 3 times bigger. The photos are 2,048 pixels wide, and YOLO shrinks each one to 640 pixels: an 11-pixel helmet becomes **about 5 pixels**. The most missed classes are small ones: boots (145 missed) and gloves (94).

**Not the labels.** I first suspected missing labels, because in the worst photo the model's boxes on people count as false alarms. But only 1 of the 1,000 photos has helmet or vest labels without a Person label, and the worst photo does have its 13 Person labels. The model's boxes on tiny people are just a few pixels off, so their IoU falls under 0.5. Better labels would not fix this.

**The fix: bigger input photos.** The same model, trained and evaluated at 1,280 pixels:

| | 640 px | 1,280 px | Change |
|---|---|---|---|
| mAP50 | 0.748 | **0.835** | +0.086 |
| mAP50-95 | 0.532 | **0.605** | +0.073 |
| precision | 0.851 | 0.893 | +0.042 |
| recall | 0.688 | 0.773 | +0.085 |
| time per photo (RTX 4060) | 2.2 ms | 5.3 ms | 2.4 times slower |

![Gain by object size](outputs/gain_by_size.png)

The gain is largest for small objects (gloves +0.12, helmet +0.11, boots +0.10) and smallest for big ones (Person +0.03, forklift +0.01). That is what we expect if size was the cause. The cost: 2.4 times slower per photo and about 5 times longer training (25 minutes instead of 5). Other options: cut big photos into tiles (SAHI), a bigger model (YOLO26s or m), or more labelled photos of distant workers.

## 4. Tracking and counting

[src/count_line.py](src/count_line.py) runs the COCO model with the ByteTrack tracker (`model.track(..., persist=True)`) on OpenCV's sample video of people walking across a square. It counts each person whose feet cross the red line, in each direction. A dead zone of 15 pixels on each side of the line stops a person standing on it from being counted again and again.

| | Value |
|---|---|
| video | 795 frames, 80 seconds, 768 × 576 |
| speed (RTX 4060, tracking included) | 30 to 50 frames per second |
| track IDs | 23 |
| crossings | 14 left to right, 16 right to left |

**How I checked it.** Before the dead zone, 4 people "crossed" 4 times each while standing on the line. After it, I followed the person with the most crossings (ID 22) every 3 seconds in the frames: he really does walk back and forth. In two of those frames the ID moved to a woman walking right next to him. That's an **ID switch**, the classic tracking error when people walk close together. I have no hand count of the true crossings, so the counts are checked on samples, not exact.

**Limits.** The lab asked for my own photos and video. I used the dataset's validation photos and OpenCV's public sample video instead. The same commands work on any photo or video file.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and, for training, an NVIDIA GPU.

```bash
uv sync                                     # install the exact package versions
uv run pytest                               # 7 quick tests, no data or model needed
uv run python get_data.py                   # dataset (650 MB) and video into data/, not in git
uv run python src/train.py                  # 640 px, 50 epochs; runs/ and models/ are not in git
uv run python src/train.py --imgsz 1280 --batch 8 --name ppe_yolo26n_1280
uv run python src/count_line.py data/videos/vtest.avi runs/counting.mp4
```

Training uses 2 helper processes to load photos. With 8 at 1,280 pixels, the photos filled the 13 GB of RAM on my laptop, so the default is 2 (`--workers`). If a run stops, `--resume` continues it from the last saved epoch.

The [notebook](notebooks/01_yolo_detection.ipynb) has every step and number.

## Data and licences

- **Construction-PPE** by Ultralytics, licence AGPL-3.0, downloaded by `get_data.py`.
- **vtest.avi** from the [OpenCV samples](https://github.com/opencv/opencv/tree/4.x/samples/data) (Apache 2.0).
- **Ultralytics YOLO26** is licensed AGPL-3.0: fine for learning and open projects, but a closed commercial product needs an Ultralytics enterprise licence.

## Tools

Python, Ultralytics YOLO26, ByteTrack, PyTorch, OpenCV, pandas, matplotlib, pytest, ruff and uv.
