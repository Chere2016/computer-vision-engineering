"""A small labelling tool: SAM makes the mask, you fix it with clicks. Runs only on your computer.

    uv run python label_tool.py        then open http://127.0.0.1:7860

1. Pick a pet photo (or upload one). The detector draws a box and SAM makes a first mask.
2. Choose "pet" or "not pet", then click on a wrong area. SAM runs again with your clicks.
3. "Save mask" writes outputs/hand_labels/<photo>.png (white = pet).
"""

import os
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import SAM, YOLO, settings

from src.auto_label import find_box, run_sam

LAB = Path(__file__).resolve().parent
settings.update({"sync": False})
detector, sam = YOLO(str(LAB / "models" / "yolo26n.pt")), SAM(str(LAB / "models" / "sam2.1_b.pt"))
EXAMPLES = [str(LAB / "data" / "pets" / "images" / f"{name}.jpg") for name in ("Abyssinian_1", "beagle_10")]


def overlay(image, mask, clicks):
    """The photo with the mask in blue and each click as a dot: green = pet, red = not pet."""
    shown = image.astype(float)
    shown[mask] = 0.5 * shown[mask] + 0.5 * np.array([30, 95, 255])
    for x, y, label in clicks:
        colour = [0, 255, 0] if label else [255, 0, 0]
        shown[max(y - 6, 0) : y + 7, max(x - 6, 0) : x + 7] = [255, 255, 255]  # white edge
        shown[max(y - 4, 0) : y + 5, max(x - 4, 0) : x + 5] = colour
    return shown.astype(np.uint8)


def start(image):
    """New photo: find the box, make the first mask, forget old clicks."""
    if image is None:
        return None, None
    box, _ = find_box(detector, image)
    mask = run_sam(sam, image, box, [])
    state = {"image": image, "box": box, "clicks": [], "mask": mask}
    return overlay(image, mask, []), state


def click(state, kind, event: gr.SelectData):
    """One click: add it and let SAM redraw the mask with all clicks so far."""
    if state is None:
        return None, None
    x, y = event.index  # where the person clicked, in pixels of the photo
    state["clicks"].append((int(x), int(y), 1 if kind == "pet" else 0))
    state["mask"] = run_sam(sam, state["image"], state["box"], state["clicks"])
    return overlay(state["image"], state["mask"], state["clicks"]), state


def save(state, name):
    if state is None:
        return "Pick a photo first."
    folder = LAB / "outputs" / "hand_labels"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{Path(name or 'photo').stem}.png"
    Image.fromarray(state["mask"].astype(np.uint8) * 255).save(path)
    return f"Saved {path.relative_to(LAB)} after {len(state['clicks'])} click(s)."


with gr.Blocks(title="Pet mask labelling") as demo:
    gr.Markdown(
        "## Pet mask labelling with SAM 2.1\nPick a photo, then click on mistakes to fix the blue mask."
    )
    state = gr.State()
    with gr.Row():
        photo = gr.Image(label="1. Photo", type="numpy")
        result = gr.Image(label="2. Click on a mistake here", type="numpy", interactive=False)
    kind = gr.Radio(["pet", "not pet"], value="pet", label="My next click means")
    name = gr.Textbox(label="File name for the mask", value="my_pet")
    saved = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=photo)
    photo.change(start, photo, [result, state])
    result.select(click, [state, kind], [result, state])
    gr.Button("Save mask").click(save, [state, name], saved)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", "7860")))
