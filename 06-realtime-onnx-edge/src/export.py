"""Export the detector to ONNX, then make two INT8 versions of it.

    uv run python src/export.py

models/ppe_yolo26n.onnx            float32, the same maths as PyTorch
models/ppe_yolo26n_int8_all.onnx   INT8 everywhere: the naive way, to show what goes wrong
models/ppe_yolo26n_int8.onnx       INT8 everywhere except the last steps of the head (kept float32)

INT8 = numbers stored in 8 bits (256 levels) instead of 32 bits. To choose those 256 levels for each
layer, "static" quantisation first runs 100 training photos through the model and records the range of
values every layer produces: that is calibration.
"""

import os
import sys
from pathlib import Path

import cv2
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

os.environ["YOLO_AUTOINSTALL"] = "false"  # don't let Ultralytics install packages by itself
from ultralytics import YOLO, settings

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from edge.detector import letterbox

settings.update({"sync": False})
MODELS = LAB / "models"
CALIBRATION_PHOTOS = 100


class Photos(CalibrationDataReader):
    """Gives ONNX Runtime the calibration photos one by one, prepared exactly like at run time."""

    def __init__(self, input_name):
        folder = LAB / "data" / "construction-ppe" / "images" / "train"
        paths = sorted(folder.glob("*"))[:: len(list(folder.glob("*"))) // CALIBRATION_PHOTOS]
        self.inputs = iter({input_name: letterbox(cv2.imread(str(p)))[0]} for p in paths[:CALIBRATION_PHOTOS])

    def get_next(self):
        return next(self.inputs, None)  # None tells ONNX Runtime there are no more photos


def head_decoding(model_path):
    """Names of the head's last steps, which turn raw numbers into boxes and scores.

    They join box corners (0 to 640) and class scores (0 to 1) into one output. With one shared set of 256
    levels, a step would be 640 / 255 = 2.5, and every score from 0 to 1 would round to 0 or 2.5.
    The head's convolution layers (names with /cv2. or /cv3.) are still quantised.
    """
    graph = onnx.load(model_path).graph
    return [
        node.name
        for node in graph.node
        if node.name.startswith("/model.23/") and "/cv2." not in node.name and "/cv3." not in node.name
    ]


def main():
    fp32 = MODELS / "ppe_yolo26n.onnx"
    YOLO(str(MODELS / "ppe_yolo26n.pt")).export(format="onnx", imgsz=640, simplify=True, verbose=False)
    print(f"float32 ONNX: {fp32.stat().st_size / 1e6:.1f} MB")
    # shape inference and small graph clean-ups that quantisation needs
    prepared = MODELS / "ppe_yolo26n_prepared.onnx"
    quant_pre_process(str(fp32), str(prepared))
    input_name = onnx.load(prepared).graph.input[0].name
    for name, exclude in [("int8_all", []), ("int8", head_decoding(prepared))]:
        target = MODELS / f"ppe_yolo26n_{name}.onnx"
        quantize_static(
            str(prepared),
            str(target),
            Photos(input_name),
            quant_format=QuantFormat.QDQ,  # insert Quantize/Dequantize pairs: the format CPUs and GPUs run fast
            activation_type=QuantType.QUInt8,  # layer outputs: 0 to 255
            weight_type=QuantType.QInt8,  # weights: -128 to 127
            per_channel=True,  # one scale per output channel of each conv: more precise
            nodes_to_exclude=exclude,
        )
        # copy the class names and other facts Ultralytics stored, so the INT8 files work the same way
        quantised = onnx.load(target)
        onnx.helper.set_model_props(quantised, {p.key: p.value for p in onnx.load(fp32).metadata_props})
        onnx.save(quantised, target)
        print(f"{name}: {target.stat().st_size / 1e6:.1f} MB, {len(exclude)} head steps kept in float32")
    prepared.unlink()


if __name__ == "__main__":
    main()
