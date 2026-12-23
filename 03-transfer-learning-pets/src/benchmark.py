"""Measure how fast each trained model is, on the GPU and on the CPU.

    uv run python src/benchmark.py

- GPU: photos per second for batches of 64, in bfloat16 (how fast a server could process a folder).
- CPU: milliseconds for one photo in float32 (what a user would wait without a GPU).
Saves the table to outputs/results/speed.json.
"""

import json
import sys
import time
from pathlib import Path

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.models import count_parameters, make_model


def timed(run, repeats):
    """The median time of some calls, after a few warm-up calls (the first ones are always slower)."""
    for _ in range(3):
        run()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2]


@torch.no_grad()
def measure(name):
    """Speed of one model: GPU photos per second, and CPU milliseconds per photo."""
    model = make_model(name, pretrained=False).eval()
    result = {"model": name, "parameters": count_parameters(model)}
    if torch.cuda.is_available():
        gpu_model = model.cuda()
        batch = torch.randn(64, 3, 224, 224, device="cuda")

        def gpu_run():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gpu_model(batch)
            # the GPU works in the background; wait for it to finish before stopping the clock
            torch.cuda.synchronize()

        result["gpu_photos_per_second"] = 64 / timed(gpu_run, 20)
        model = model.cpu()
    one = torch.randn(1, 3, 224, 224)
    result["cpu_ms_per_photo"] = 1000 * timed(lambda: model(one), 20)
    return result


def main():
    table = [measure(name) for name in ["scratch", "resnet50", "dinov2"]]
    for row in table:
        print(row)
    (LAB / "outputs" / "results").mkdir(parents=True, exist_ok=True)
    (LAB / "outputs" / "results" / "speed.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
