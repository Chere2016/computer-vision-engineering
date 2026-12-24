"""Train a U-Net with a pretrained ResNet-34 encoder to find the pet pixels.

    uv run python src/train_unet.py

A U-Net has two halves. The **encoder** (here a ResNet-34 pretrained on ImageNet) shrinks the photo
step by step into small, rich feature maps: *what* is in the photo. The **decoder** grows them back to
full size, and at each step takes in the encoder's map of the same size through a **skip connection**:
*where* exactly the edges are. The output is one score per pixel: pet or not.

Saves the weights to models/unet.pt (not in git) and the history to outputs/results/unet_history.json.
"""

import json
import sys
import time
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.data import IGNORE, PetMasks, split_ids
from src.metrics import Scores

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_unet(pretrained=True):
    """U-Net, ResNet-34 encoder, one output channel (the pet score of each pixel)."""
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, classes=1)


def loss_fn(logits, target):
    """Binary cross-entropy plus Dice loss, on the pixels that are not border.

    Cross-entropy judges every pixel on its own; the Dice loss judges the overlap of the whole mask,
    so a small pet isn't drowned out by a big background. Using both is a common, robust choice.
    """
    valid = (target != IGNORE).float()
    truth = (target == 1).float()
    logits = logits[:, 0]
    bce = (F.binary_cross_entropy_with_logits(logits, truth, reduction="none") * valid).sum() / valid.sum()
    chance = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (chance * truth).sum() + 1) / (chance.sum() + (truth * valid).sum() + 1)
    return bce + dice


def evaluate(model, loader):
    """IoU and Dice at the training size (320 x 320), border ignored."""
    model.eval()
    scores = Scores()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        for images, targets in loader:
            predictions = model(images.to(DEVICE))[:, 0] > 0
            for prediction, target in zip(predictions.cpu().numpy(), targets.numpy()):
                scores.add(prediction, target)
    return scores.summary()


def main():
    torch.manual_seed(0)
    train_ids, val_ids, _ = split_ids(LAB / "data")
    # 2 workers: enough for 320-pixel photos and kind to a 13 GB laptop
    options = {"batch_size": 16, "num_workers": 2, "pin_memory": True, "persistent_workers": True}
    train_loader = DataLoader(
        PetMasks(LAB / "data", train_ids, train=True), shuffle=True, drop_last=True, **options
    )
    val_loader = DataLoader(PetMasks(LAB / "data", val_ids), **options)
    model = make_unet().to(DEVICE)
    epochs = 20
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
    history, start = [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tick, loss_sum = time.time(), 0.0
        for images, targets in train_loader:
            images, targets = images.to(DEVICE, non_blocking=True), targets.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                logits = model(images)
            loss = loss_fn(logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
        val = evaluate(model, val_loader)
        history.append(
            {"epoch": epoch, "train_loss": loss_sum / len(train_loader), **val, "seconds": time.time() - tick}
        )
        print(f"epoch {epoch:2d}  loss {loss_sum / len(train_loader):.3f}  val IoU {val['mean IoU per photo']:.4f}  "
              f"{time.time() - tick:.0f}s", flush=True)  # fmt: skip
    (LAB / "models").mkdir(exist_ok=True)
    (LAB / "outputs" / "results").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), LAB / "models" / "unet.pt")
    (LAB / "outputs" / "results" / "unet_history.json").write_text(
        json.dumps({"train_minutes": (time.time() - start) / 60, "history": history}, indent=1)
    )


if __name__ == "__main__":
    main()
