"""The safety gear detector with only ONNX Runtime, NumPy and OpenCV: no PyTorch, no Ultralytics.

This is what you copy to a small device. The three steps that Ultralytics normally hides:
1. letterbox: shrink the photo to fit 640 x 640 without stretching it, and fill the rest with grey;
2. run the ONNX model: 8,400 candidate boxes, each with 4 box numbers and 12 class scores;
3. decode: keep confident boxes, map them back to the photo's own pixels, and remove duplicates (NMS).
"""

import ast

import cv2
import numpy as np
import onnxruntime as ort

GREY = 114  # the padding colour YOLO was trained with


def letterbox(image, size=640):
    """Fit a BGR photo into a size x size square, keeping its shape. Returns the model input and the mapping.

    The input is float32, shape (1, 3, size, size), values 0 to 1, RGB.
    The mapping (scale, pad_x, pad_y) turns model pixels back into photo pixels: (x - pad_x) / scale.
    """
    height, width = image.shape[:2]
    scale = min(size / height, size / width)  # the smaller ratio, so both sides fit
    new_w, new_h = round(width * scale), round(height * scale)
    pad_x, pad_y = (size - new_w) / 2, (size - new_h) / 2  # the grey borders, split evenly on both sides
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, left = round(pad_y - 0.1), round(pad_x - 0.1)  # same rounding as Ultralytics
    square = np.full((size, size, 3), GREY, np.uint8)
    square[top : top + new_h, left : left + new_w] = resized
    # BGR -> RGB, (height, width, channels) -> (channels, height, width), 0-255 -> 0-1, add the batch axis
    blob = square[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(blob), (scale, left, top)


def nms(boxes, scores, classes, iou_limit):
    """Non-maximum suppression: of boxes on the same object, keep only the most confident one.

    boxes are (x1, y1, x2, y2). Boxes of different classes never remove each other: each class is moved
    far away from the others first (a common trick that does all classes in one pass).
    """
    shifted = boxes + classes[:, None] * 10_000.0
    order = scores.argsort()[::-1]  # most confident first
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        # overlap of the best box with every remaining box
        x1 = np.maximum(shifted[best, 0], shifted[rest, 0])
        y1 = np.maximum(shifted[best, 1], shifted[rest, 1])
        x2 = np.minimum(shifted[best, 2], shifted[rest, 2])
        y2 = np.minimum(shifted[best, 3], shifted[rest, 3])
        both = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = (shifted[:, 2] - shifted[:, 0]) * (shifted[:, 3] - shifted[:, 1])
        iou = both / (area[best] + area[rest] - both + 1e-9)
        order = rest[iou <= iou_limit]  # drop the boxes that cover the same object
    return np.array(keep, int)


def decode(output, mapping, photo_shape, conf=0.25, iou_limit=0.7):
    """Model output (1, 4 + classes, 8400) -> boxes in photo pixels, scores and class numbers."""
    candidates = output[0].T  # (8400, 16): one row per candidate box
    class_scores = candidates[:, 4:]
    classes = class_scores.argmax(1)
    scores = class_scores.max(1)
    confident = scores >= conf
    centre_x, centre_y, width, height = candidates[confident, :4].T
    scale, pad_x, pad_y = mapping
    # centre + size -> corners, then undo the letterbox
    boxes = np.stack(
        [centre_x - width / 2, centre_y - height / 2, centre_x + width / 2, centre_y + height / 2], 1
    )
    boxes = (boxes - [pad_x, pad_y, pad_x, pad_y]) / scale
    boxes = boxes.clip(0, [photo_shape[1], photo_shape[0], photo_shape[1], photo_shape[0]])
    scores, classes = scores[confident], classes[confident]
    keep = nms(boxes, scores, classes, iou_limit)
    return boxes[keep], scores[keep], classes[keep]


class Detector:
    """Load an ONNX YOLO model once, then call it on BGR photos."""

    def __init__(self, path, threads=None):
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads  # how many CPU cores one photo may use
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[2]
        # Ultralytics stores the class names inside the ONNX file, as the text of a Python dict
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])

    def __call__(self, image, conf=0.25):
        blob, mapping = letterbox(image, self.size)
        output = self.session.run(None, {self.input_name: blob})[0]
        return decode(output, mapping, image.shape, conf)


def draw(image, boxes, scores, classes, names):
    """Draw the boxes: red for missing gear ("no_..."), green for gear, blue for people and forklifts."""
    for (x1, y1, x2, y2), score, cls in zip(boxes.astype(int), scores, classes, strict=True):
        name = names[int(cls)]
        colour = (0, 0, 255) if name.startswith("no_") else (0, 200, 0)
        if name in ("Person", "forklift"):
            colour = (255, 140, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(
            image, f"{name} {score:.2f}", (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2
        )
    return image
