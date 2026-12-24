# Real-time safety gear detection: ONNX, INT8 and TensorRT

The YOLO26n safety gear detector from my previous lab, made fast enough for live video and small enough for a device: exported to ONNX, run with **ONNX Runtime only (no PyTorch)**, quantised to INT8, compiled with TensorRT, and benchmarked for size, speed and accuracy on one laptop.

**Result:** ONNX Runtime runs the detector **2.6 times faster than PyTorch on the CPU** (21 vs 53 ms per photo) with the same mAP, and the live loop reaches **30 FPS on the CPU alone**. INT8 makes the file 3 times smaller for −0.004 mAP50. On the GPU, **TensorRT float16 takes 1.5 ms per photo**, 5 times faster than PyTorch. Quantising the whole model naively gives **mAP 0**; I found why and fixed it.

![Live detection with FPS on screen](outputs/live_demo.gif)

*OpenCV's sample video, run by [edge/live.py](edge/live.py) on the CPU with no PyTorch. The people wear no safety gear, so they are marked `no_helmet` and `no_vest`.*

## The basics

![Deployment paths](images/deployment_paths.png)

| Word | Meaning |
|---|---|
| **latency** | time to process one photo, in milliseconds (ms) |
| **FPS** | frames per second = 1000 / ms per frame; video looks live from about 15 FPS |
| **inference** | running a trained model on new data (no learning) |
| **ONNX** | a standard file format for neural networks: layers and weights, readable by many tools |
| **ONNX Runtime** | Microsoft's engine that runs ONNX files on CPUs (and other chips), without PyTorch |
| **TensorRT** | NVIDIA's compiler: turns a model into an *engine* tuned for one exact GPU |
| **quantisation / INT8** | storing numbers in 8 bits (256 levels) instead of 32: smaller and often faster, slightly less precise |
| **calibration** | running sample photos through the model to choose the 256 levels for each layer |
| **edge device** | a small computer next to the camera (Raspberry Pi, NVIDIA Jetson, phone) |

## 1. A detector without PyTorch

[src/export.py](src/export.py) exports the model with `model.export(format="onnx")`. Its output is 8,400 candidate boxes with 4 box numbers and 12 class scores each. Ultralytics normally hides the steps around the model, so [edge/detector.py](edge/detector.py) does them with NumPy and OpenCV:

1. **letterbox**: shrink the photo to fit 640 × 640 without stretching, fill the rest with grey;
2. **run** the ONNX model with ONNX Runtime;
3. **decode**: keep scores ≥ 0.25, turn box centres into corners, undo the letterbox;
4. **NMS** (non-maximum suppression): of overlapping boxes of the same class, keep the most confident.

![Letterbox](images/letterbox.png)

**Checked against Ultralytics:** on 50 validation photos, the same number of boxes on all 50, corners at most 0.8 pixels apart.

The [edge/](edge) folder has its own environment with only `onnxruntime`, `numpy` and `opencv-python`: **0.4 GB** instead of 6.2 GB with PyTorch, and `import torch` fails there (CI checks this). That folder plus the `.onnx` file is all a device needs.

## 2. INT8 and the trap

[src/export.py](src/export.py) quantises with ONNX Runtime's `quantize_static`, calibrated on 100 training photos.

**Quantising everything gives mAP 0.** The model's last steps put box coordinates (0 to 640) and class scores (0 to 1) into one output. INT8 gives that output 256 levels over 0 to 640, each 2.5 wide, so every score rounds to 0. The highest class score in a photo drops from 0.957 to exactly 0.000, and no box is ever found.

![INT8 levels](images/int8_levels.png)

**The fix:** keep the head's last 19 steps (after its convolutions) in float32; every convolution stays INT8. The highest score is back to 0.954. Lesson: the file looks fine and runs fast either way, so **always measure accuracy after quantising**.

## 3. Benchmark

[src/benchmark.py](src/benchmark.py) and [src/tensorrt_engine.py](src/tensorrt_engine.py). **mAP** on the 200 validation photos, all at 640 × 640 squares. **Speed**: the model alone, one photo at a time, median of 100 photos. Laptop: Intel i7-14700HX CPU (28 threads), RTX 4060 laptop GPU (8 GB). "4 cores" limits the CPU like a Raspberry Pi 5.

| Model | File | mAP50 | mAP50-95 | CPU, all cores | CPU, 4 cores | GPU |
|---|---|---|---|---|---|---|
| PyTorch, float32 | 5.4 MB | 0.750 | 0.537 | 52.9 ms | 49.9 ms | 7.4 ms |
| ONNX Runtime, float32 | 9.9 MB | 0.750 | 0.537 | **20.7 ms** | 32.8 ms | |
| ONNX Runtime, INT8 (head float32) | **3.1 MB** | 0.746 | 0.522 | 23.5 ms | **25.3 ms** | |
| ONNX Runtime, INT8 everywhere | 3.1 MB | **0.000** | **0.000** | 20.6 ms | 25.2 ms | |
| TensorRT, float32 | 89 MB | 0.750 | 0.536 | | | 2.6 ms |
| TensorRT, float16 | 57 MB | 0.748 | 0.536 | | | **1.5 ms** |
| TensorRT, INT8 (head float32) | 73 MB | 0.739 | 0.505 | | | 2.5 ms |

![Speed](outputs/speed.png)

- **ONNX Runtime is the free win:** 2.6 times faster than PyTorch on the CPU, same accuracy.
- **INT8 helps when the CPU is short of power:** 23% faster on 4 cores, but a bit slower with all 28 threads. The nano model is so small that the time goes to moving data and starting layers, not to the maths INT8 makes cheaper. The file is 3 times smaller either way. (The PyTorch file is small because it stores 16-bit weights.)
- **On the GPU, TensorRT float16 wins:** 5 times faster than PyTorch, same mAP. TensorRT INT8 is not faster for a model this small and costs more accuracy. TensorRT 11 needed the INT8 file in its own form: signed 8-bit values, float biases, only Conv and MatMul layers quantised.
- **Engines are big** (57 to 89 MB) because they hold compiled code for this exact GPU, not only the weights. An engine built here won't run on a different GPU model.

**Live loop** (read frame, detect, draw; [edge/live.py](edge/live.py), sample video, no window):

| | All cores | 4 cores |
|---|---|---|
| ONNX Runtime, float32 | 29.9 FPS | 22.2 FPS |
| ONNX Runtime, INT8 (head float32) | 29.1 FPS | **28.1 FPS** |

**On my webcam** (640 × 480, float32, all cores): 23 FPS on average over 20 seconds, including the camera's first second of warm-up, and 27 to 29 FPS once running. I'm found as Person (confidence 0.84 to 0.90). No gear or missing-gear boxes appear: the model learned from wide building-site photos, where a head is a few dozen pixels, not from close-ups.

![Live webcam demo](outputs/webcam_demo.gif)

My face is pixelated in the GIF for privacy. [src/blur_faces.py](src/blur_faces.py) finds it in every frame with YuNet, a small face detector from OpenCV's model zoo, and covers it with large blocks.

## What I would choose

- **Laptop or server, no GPU:** ONNX Runtime float32. 2.6 times faster than PyTorch, no accuracy lost, a small install.
- **Raspberry Pi or similar:** ONNX Runtime INT8 with the head in float32. A third of the size, faster on few cores; check mAP first.
- **NVIDIA GPU or Jetson:** TensorRT float16. Try INT8 only if that's not fast enough, and measure what it costs.

**Limits.** I did not test on a real Raspberry Pi or phone: the "4 cores" column limits threads on a fast laptop CPU, and a Pi's cores are several times slower. The mAP comes from the 200 validation photos used in lab 04, so it shows the change between versions, not a fresh test score.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), the detector trained in [lab 04](../04-yolo-safety-gear-detection) (5 minutes on a GPU), and for TensorRT an NVIDIA GPU.

```bash
uv sync                                  # install the exact package versions
uv run pytest                            # 3 quick tests, no data or model needed
uv run python get_data.py                # dataset (650 MB) and video into data/; copies lab 04's model into models/
uv run python src/export.py              # ONNX float32 and the two INT8 files
uv run python src/benchmark.py           # outputs/results/benchmark.csv
uv sync --extra tensorrt                 # optional, about 5 GB more
uv run python src/tensorrt_engine.py     # optional: adds the TensorRT rows
uv run python make_images.py             # the pictures in this README

cd edge                                  # the small environment, no PyTorch
uv sync
uv run python live.py --source 0                                   # webcam, press q to stop
uv run python live.py --source ../data/videos/vtest.avi --save ../runs/live.mp4 --no-show
uv run python live.py --source 0 --save ../runs/webcam.mp4 --seconds 20   # record a webcam clip
cd .. && uv run python src/make_gif.py runs/webcam.mp4 outputs/webcam_demo.gif --start 4 --seconds 8
uv run python src/blur_faces.py outputs/webcam_demo.gif outputs/webcam_demo.gif   # hide faces before sharing
```

The [notebook](notebooks/01_realtime_onnx.ipynb) has every step and number.

## Data and licences

- **Construction-PPE** by Ultralytics (AGPL-3.0), downloaded by `get_data.py`; **vtest.avi** from the [OpenCV samples](https://github.com/opencv/opencv/tree/4.x/samples/data) (Apache 2.0).
- **Ultralytics YOLO26** is AGPL-3.0: fine for learning and open projects; a closed commercial product needs an Ultralytics enterprise licence. ONNX Runtime is MIT; TensorRT is under NVIDIA's licence.

## Tools

Python, ONNX, ONNX Runtime (static INT8 quantisation), TensorRT, Ultralytics YOLO26, PyTorch, OpenCV, NumPy, pandas, matplotlib, pytest, ruff and uv.
