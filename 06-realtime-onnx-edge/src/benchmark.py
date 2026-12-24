"""PyTorch vs ONNX Runtime vs INT8: file size, accuracy (mAP) and speed, on this laptop.

    uv run python src/benchmark.py

Accuracy: Ultralytics' validation on the 200 validation photos, the same way for every model
(640 x 640 squares, rect=False). Speed: the model alone on 100 validation photos already prepared,
one photo at a time, median time. "4 cores" limits the CPU to 4 cores, like a Raspberry Pi 5.
Saves outputs/results/benchmark.csv.
"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

os.environ["YOLO_AUTOINSTALL"] = "false"  # don't let Ultralytics install packages by itself
from ultralytics import YOLO, settings

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from edge.detector import letterbox

settings.update({"sync": False})
MODELS, DATA = LAB / "models", LAB / "data"
VARIANTS = {
    # name: (file, runs on)
    "PyTorch, float32": ("ppe_yolo26n.pt", "pytorch"),
    "ONNX Runtime, float32": ("ppe_yolo26n.onnx", "onnx"),
    "ONNX Runtime, INT8 (head float)": ("ppe_yolo26n_int8.onnx", "onnx"),
    "ONNX Runtime, INT8 everywhere": ("ppe_yolo26n_int8_all.onnx", "onnx"),
}


def photos(count=100):
    """The first validation photos, letterboxed to the model's input: (1, 3, 640, 640) float32 each."""
    paths = sorted((DATA / "construction-ppe" / "images" / "val").glob("*"))[:count]
    return [letterbox(cv2.imread(str(p)))[0] for p in paths]


def median_ms(run, inputs):
    """Median time of run(input) in milliseconds, after 10 warm-up runs."""
    for blob in inputs[:10]:
        run(blob)
    times = []
    for blob in inputs:
        start = time.perf_counter()
        run(blob)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def pytorch_speed(path, inputs):
    network = YOLO(str(path)).model.fuse().eval().float()
    result = {}
    with torch.inference_mode():
        network.cuda()

        def on_gpu(blob):
            network(torch.from_numpy(blob).cuda())
            torch.cuda.synchronize()  # wait until the GPU has really finished

        result["GPU ms"] = median_ms(on_gpu, inputs)
        network.cpu()
        for label, cores in [("CPU ms", os.cpu_count() // 2), ("CPU ms, 4 cores", 4)]:
            torch.set_num_threads(cores)
            result[label] = median_ms(lambda blob: network(torch.from_numpy(blob)), inputs)
    torch.set_num_threads(os.cpu_count() // 2)
    return result


def onnx_speed(path, inputs):
    result = {}
    for label, cores in [("CPU ms", None), ("CPU ms, 4 cores", 4)]:
        options = ort.SessionOptions()
        if cores:
            options.intra_op_num_threads = cores
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        result[label] = median_ms(lambda blob, s=session, n=name: s.run(None, {n: blob}), inputs)
    return result


def accuracy(path, kind):
    """mAP50 and mAP50-95 on the 200 validation photos."""
    device = "cpu" if kind == "onnx" else 0  # ONNX Runtime here has only the CPU; engines need the GPU
    metrics = YOLO(str(path), task="detect").val(
        data=str(DATA / "construction-ppe.yaml"),
        imgsz=640,
        batch=16 if kind == "pytorch" else 1,  # exported files were made for one photo at a time
        device=device,
        rect=False,
        workers=2,
        plots=False,
        verbose=False,
        project=str(LAB / "runs"),
        name="val",
        exist_ok=True,
    )
    return {"mAP50": metrics.box.map50, "mAP50-95": metrics.box.map}


def main():
    inputs = photos()
    rows = []
    for name, (file, kind) in VARIANTS.items():
        path = MODELS / file
        row = {"model": name, "file MB": path.stat().st_size / 1e6, **accuracy(path, kind)}
        row |= pytorch_speed(path, inputs) if kind == "pytorch" else onnx_speed(path, inputs)
        rows.append(row)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    table = pd.DataFrame(rows).set_index("model")
    table["CPU FPS"] = 1000 / table["CPU ms"]
    (LAB / "outputs" / "results").mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(LAB / "outputs" / "results" / "benchmark.csv")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
