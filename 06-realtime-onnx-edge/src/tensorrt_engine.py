"""Optional: build TensorRT engines for this NVIDIA GPU, and measure them like src/benchmark.py does.

    uv sync --extra tensorrt          (about 5 GB more)
    uv run python src/export.py       (first, for the ONNX files)
    uv run python src/tensorrt_engine.py

TensorRT is NVIDIA's compiler for neural networks: it reads an ONNX model and picks the fastest way to run
every layer on *this* GPU. The result (.engine) works only on the same GPU model and TensorRT version.
TensorRT 11 takes the number format from the ONNX file itself, so each engine starts from its own file:
    float32   models/ppe_yolo26n.onnx
    float16   models/trt/ppe_yolo26n.onnx, exported by Ultralytics with half=True
    INT8      models/trt/ppe_yolo26n_int8.onnx: like src/export.py's INT8 file (same 100 calibration photos,
              head steps kept float32), but with signed, symmetric INT8 (-128 to 127 around 0) for the layer
              outputs too: TensorRT accepts only that, while ONNX Runtime on Intel CPUs prefers 0 to 255;
              biases also stay float32, and only Conv and MatMul layers are quantised
Adds three rows to outputs/results/benchmark.csv.
"""

import ast
import os
import shutil
import sys
from pathlib import Path

import onnx
import pandas as pd
import torch
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

os.environ["YOLO_AUTOINSTALL"] = "false"  # don't let Ultralytics install packages by itself
from ultralytics import YOLO, settings
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils.export.engine import onnx2engine

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.benchmark import MODELS, accuracy, median_ms, photos
from src.export import Photos, head_decoding

settings.update({"sync": False})
TRT = MODELS / "trt"


def float16_onnx():
    """A float16 ONNX file. Exported from a copy of the .pt in models/trt/, so models/*.onnx stay as they are."""
    TRT.mkdir(exist_ok=True)
    shutil.copy(MODELS / "ppe_yolo26n.pt", TRT / "ppe_yolo26n.pt")
    return Path(YOLO(str(TRT / "ppe_yolo26n.pt")).export(format="onnx", imgsz=640, half=True, device=0))


def int8_onnx():
    """A QDQ INT8 ONNX file in the form TensorRT wants: signed and symmetric, for weights and layer outputs."""
    prepared = TRT / "ppe_yolo26n_prepared.onnx"
    quant_pre_process(str(MODELS / "ppe_yolo26n.onnx"), str(prepared))
    target = TRT / "ppe_yolo26n_int8.onnx"
    quantize_static(
        str(prepared),
        str(target),
        Photos(onnx.load(prepared).graph.input[0].name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=head_decoding(prepared),
        op_types_to_quantize=["Conv", "MatMul"],  # only the heavy layers, as NVIDIA advises for TensorRT
        # symmetric: zero stays exactly 0; biases stay float32 (TensorRT can't read 32-bit integer biases)
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True, "QuantizeBias": False},
    )
    quantised = onnx.load(target)
    onnx.helper.set_model_props(
        quantised, {p.key: p.value for p in onnx.load(MODELS / "ppe_yolo26n.onnx").metadata_props}
    )
    onnx.save(quantised, target)
    prepared.unlink()
    return target


def as_value(text):
    """ONNX stores the facts as text ("640", "{0: 'helmet', ...}"); turn them back into numbers and dicts."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text  # plain words, like the author's name


def build(source, name):
    """ONNX -> TensorRT engine, with Ultralytics' facts (class names, image size) at the front of the file."""
    target = TRT / f"ppe_yolo26n_{name}.engine"
    if not target.exists():
        facts = {p.key: as_value(p.value) for p in onnx.load(source, load_external_data=False).metadata_props}
        onnx2engine(str(source), target, quantize=None, shape=(1, 3, 640, 640), metadata=facts)
    return target


def gpu_ms(path, inputs):
    """Median milliseconds per photo for the engine alone on the GPU."""
    engine = AutoBackend(str(path), device=torch.device("cuda:0"))

    def run(blob):
        tensor = torch.from_numpy(blob).cuda()
        engine(tensor.half() if engine.fp16 else tensor)  # a float16 engine takes float16 input
        torch.cuda.synchronize()  # wait until the GPU has really finished

    return median_ms(run, inputs)


def main():
    inputs = photos()
    rows = []
    for label, name, source in [
        ("TensorRT, float32", "fp32", MODELS / "ppe_yolo26n.onnx"),
        ("TensorRT, float16", "fp16", float16_onnx()),
        ("TensorRT, INT8 (head float)", "int8", int8_onnx()),
    ]:
        path = build(source, name)
        row = {"model": label, "file MB": path.stat().st_size / 1e6, **accuracy(path, "engine")}
        row["GPU ms"] = gpu_ms(path, inputs)
        rows.append(row)
        print(row, flush=True)
    results = LAB / "outputs" / "results" / "benchmark.csv"
    table = pd.read_csv(results, index_col="model")
    new = pd.DataFrame(rows).set_index("model")
    table = pd.concat([table.drop(index=new.index, errors="ignore"), new])
    table.round(4).to_csv(results)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
