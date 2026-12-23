# Computer vision engineering

[![checks](https://github.com/Chere2016/computer-vision-engineering/actions/workflows/checks.yml/badge.svg)](https://github.com/Chere2016/computer-vision-engineering/actions/workflows/checks.yml)

The third track of my path to becoming a machine learning, computer vision and AI engineer. It goes from classic image processing to deep learning models for classifying, detecting and segmenting objects, and to running them fast on small devices.

| Lab | What it shows | Main result |
|---|---|---|
| [01. Document scanner with OpenCV](01-opencv-document-scanner) | Images as arrays, filters, thresholds, edges, colour masks, and a scanner that finds and flattens a receipt in a photo | 9 of 12 real receipt photos scanned and 3 refused, with no wrong outline; 1.9 px average corner error on 100 synthetic photos |

![Page found, flattened and cleaned](01-opencv-document-scanner/outputs/scanner_steps.png)

## Run a lab

Each lab folder runs on its own. You need [uv](https://docs.astral.sh/uv/getting-started/installation/). The data is not in this repo. Each lab's README says how to get it.

## Tools

Python, OpenCV, NumPy, matplotlib, pandas, pytest, GitHub Actions and uv.
