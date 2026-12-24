"""Size and speed of the two models, on the GPU and on the CPU, for one 320 x 320 photo at a time.

    uv run python src/speed.py

Only the network itself is timed here (no reading, resizing or drawing), so both get the same input.
Saves outputs/results/speed.json.
"""

import json
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO, settings

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.data import SIZE
from src.train_unet import make_unet

settings.update({"sync": False})


def per_photo_ms(network, device, repeats):
    """Median time of one forward pass, in milliseconds, after a warm-up."""
    photo = torch.randn(1, 3, SIZE, SIZE, device=device)
    times = []
    with torch.inference_mode():
        for step in range(repeats + 5):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            network(photo)
            if device == "cuda":
                torch.cuda.synchronize()
            if step >= 5:  # the first 5 runs warm up and are not counted
                times.append((time.perf_counter() - start) * 1000)
    return sorted(times)[len(times) // 2]


def main():
    unet = make_unet(pretrained=False)
    unet.load_state_dict(torch.load(LAB / "models" / "unet.pt", map_location="cpu"))
    yolo_file = LAB / "runs" / "yolo_seg" / "weights" / "best.pt"
    yolo = YOLO(str(yolo_file)).model.fuse()  # the bare PyTorch network, as Ultralytics runs it
    results = {}
    for label, network, size_mb in [
        ("U-Net", unet, (LAB / "models" / "unet.pt").stat().st_size / 1e6),
        ("YOLO26n-seg", yolo, yolo_file.stat().st_size / 1e6),
    ]:
        network.eval().float()
        results[label] = {
            "parameters (millions)": round(sum(p.numel() for p in network.parameters()) / 1e6, 1),
            "file size (MB)": round(size_mb, 1),
            "CPU ms per photo": round(per_photo_ms(network.cpu(), "cpu", 30), 1),
        }
        if torch.cuda.is_available():
            results[label]["GPU ms per photo"] = round(per_photo_ms(network.cuda(), "cuda", 100), 1)
    (LAB / "outputs" / "results" / "speed.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
