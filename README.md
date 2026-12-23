# Computer vision engineering

[![checks](https://github.com/Chere2016/computer-vision-engineering/actions/workflows/checks.yml/badge.svg)](https://github.com/Chere2016/computer-vision-engineering/actions/workflows/checks.yml)

The third track of my path to becoming a machine learning, computer vision and AI engineer. It goes from classic image processing to deep learning models for classifying, detecting and segmenting objects, and to running them fast on small devices.

| Lab | What it shows | Main result |
|---|---|---|
| [01. Document scanner with OpenCV](01-opencv-document-scanner) | Images as arrays, filters, thresholds, edges, colour masks, and a scanner that finds and flattens a receipt in a photo | 9 of 12 real receipt photos scanned and 3 refused, with no wrong outline; 1.9 px average corner error on 100 synthetic photos |
| [02. CNN on CIFAR-10 from scratch](02-cnn-cifar10-from-scratch) | A small CNN written and trained in PyTorch, the effect of augmentation measured over 3 runs, mistakes explained, and Grad-CAM written by hand | 91.9% test accuracy; augmentation adds 3.0 points |
| [03. Transfer learning on pet breeds](03-transfer-learning-pets) | ResNet-50 fine-tuning, a from-scratch CNN and a frozen DINOv2 compared on 37 breeds, with a local Gradio demo | 94.3% test accuracy with frozen DINOv2 after 44 s of training, against 41% from scratch |

![Page found, flattened and cleaned](01-opencv-document-scanner/outputs/scanner_steps.png)

## Run a lab

Each lab folder runs on its own. You need [uv](https://docs.astral.sh/uv/getting-started/installation/). The data is not in this repo. Each lab's README says how to get it.

## Tools

Python, OpenCV, PyTorch, torchvision, timm, Gradio, scikit-learn, NumPy, matplotlib, pandas, pytest, GitHub Actions and uv.
