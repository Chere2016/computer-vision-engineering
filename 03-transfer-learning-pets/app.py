"""A small web page to try the pet breed model: upload a photo, get the 5 most likely breeds.

    uv run python app.py            # then open http://127.0.0.1:7860 in a browser

Gradio builds the page from Python: an image input, a label output, and the function between them.
It runs only on this computer (share=False), nothing is published.
"""

import os
from pathlib import Path

import gradio as gr
import torch

from src.data import BREEDS, make_transform
from src.models import make_model

LAB = Path(__file__).resolve().parent
# four test photos shown under the upload box (all from the test part, never used in training)
EXAMPLE_IDS = ["Bengal_22", "beagle_44", "Sphynx_59", "shiba_inu_8"]
# the model used by the demo: the best one in this lab (see the README); PET_MODEL=resnet50 for the other
MODEL_NAME = os.environ.get("PET_MODEL", "dinov2")
# how each model was trained, for the text on the page
ABOUT = {
    "dinov2": "DINOv2 ViT-S/14, frozen, with a new last layer (94.3% on the test photos)",
    "resnet50": "ResNet-50 pretrained on ImageNet, fine-tuned (93.7% on the test photos)",
    "scratch": "small CNN trained from scratch (41.2% on the test photos)",
}
# breed names like "american_pit_bull_terrier" in the dataset; written nicely for people
NAMES = [name.replace("_", " ") for name in BREEDS]

device = "cuda" if torch.cuda.is_available() else "cpu"
model = make_model(MODEL_NAME, pretrained=False)
model.load_state_dict(torch.load(LAB / "models" / f"{MODEL_NAME}.pt", map_location=device))
model.to(device).eval()
# the same steps as for validation photos: resize, centre crop, normalise
prepare = make_transform(train=False)


@torch.no_grad()
def classify(picture):
    """From an uploaded photo (a PIL image) to {breed: chance} for all 37 breeds."""
    if picture is None:
        return {}
    batch = prepare(picture.convert("RGB")).unsqueeze(0).to(device)
    chances = torch.softmax(model(batch).float(), dim=1)[0].cpu()
    return {name: float(chance) for name, chance in zip(NAMES, chances)}


# a few test photos as clickable examples (the test photos were never used for training)
examples = [[str(LAB / "data" / "pets" / "images" / f"{name}.jpg")] for name in EXAMPLE_IDS]

demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="A photo of a cat or a dog"),
    outputs=gr.Label(num_top_classes=5, label="Most likely breeds"),
    examples=examples,
    title="Which breed is this pet?",
    description=f"37 cat and dog breeds (Oxford-IIIT Pets). Model: {ABOUT[MODEL_NAME]}.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", "7860")), share=False)
