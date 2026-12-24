# Computer vision engineering

[![checks](https://github.com/Chere2016/computer-vision-engineering/actions/workflows/checks.yml/badge.svg)](https://github.com/Chere2016/computer-vision-engineering/actions/workflows/checks.yml)

The third track of my path to becoming a machine learning, computer vision and AI engineer. It goes from classic image processing to deep learning models for classifying, detecting and segmenting objects, and to running them fast on small devices.

| Lab | What it shows | Main result |
|---|---|---|
| [01. Document scanner with OpenCV](01-opencv-document-scanner) | Images as arrays, filters, thresholds, edges, colour masks, and a scanner that finds and flattens a receipt in a photo | 9 of 12 real receipt photos scanned and 3 refused, with no wrong outline; 1.9 px average corner error on 100 synthetic photos |
| [02. CNN on CIFAR-10 from scratch](02-cnn-cifar10-from-scratch) | A small CNN written and trained in PyTorch, the effect of augmentation measured over 3 runs, mistakes explained, and Grad-CAM written by hand | 91.9% test accuracy; augmentation adds 3.0 points |
| [03. Transfer learning on pet breeds](03-transfer-learning-pets) | ResNet-50 fine-tuning, a from-scratch CNN and a frozen DINOv2 compared on 37 breeds, with a local Gradio demo | 94.3% test accuracy with frozen DINOv2 after 44 s of training, against 41% from scratch |
| [04. Safety gear detection with YOLO26](04-yolo-safety-gear-detection) | Fine-tuning a detector on 12 classes of safety gear, mAP explained, the worst failures traced to small objects and fixed, and people counting with tracking | mAP50 from 0.748 to 0.835 after the fix; line counting at 30 to 50 frames per second |
| [05. Pet segmentation: U-Net, YOLO26-seg and SAM](05-pet-segmentation) | A U-Net with a pretrained encoder and YOLO26-seg compared on 3,669 test photos for quality and speed, the worst cases traced to broken labels, and SAM 2.1 used to auto-label photos with a quality check and click corrections | 0.970 mean IoU for the U-Net against 0.926 for YOLO26-seg; SAM 0.955 with no training |
| [06. Real-time detection: ONNX, INT8 and TensorRT](06-realtime-onnx-edge) | The lab 04 detector exported to ONNX and run without PyTorch, quantised to INT8 (and a naive INT8 model with mAP 0 explained and fixed), compiled with TensorRT, and benchmarked for size, speed and mAP | 2.6 times faster than PyTorch on the CPU with the same mAP; 30 FPS live on the CPU; 1.5 ms per photo with TensorRT float16 |

![Page found, flattened and cleaned](01-opencv-document-scanner/outputs/scanner_steps.png)

## Run a lab

Each lab folder runs on its own. You need [uv](https://docs.astral.sh/uv/getting-started/installation/). The data is not in this repo. Each lab's README says how to get it.

## Tools

Python, OpenCV, PyTorch, torchvision, timm, segmentation-models-pytorch, Ultralytics YOLO, SAM 2, ByteTrack, ONNX Runtime, TensorRT, Gradio, scikit-learn, NumPy, matplotlib, pandas, pytest, GitHub Actions and uv.
