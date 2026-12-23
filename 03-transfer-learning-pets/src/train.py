"""Train one of the three models on Oxford-IIIT Pets.

    uv run python src/train.py resnet50   # 1) only the new head, 5 epochs, 2) everything, 10 epochs, lower rate
    uv run python src/train.py dinov2     # frozen DINOv2, only the new head, 10 epochs
    uv run python src/train.py scratch    # the lab 02 CNN from random weights, 60 epochs

Saves the weights to models/<name>.pt and the numbers to outputs/results/<name>.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

# the lab folder, so that "from src..." works when this file is started as a script
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.data import loaders
from src.models import (
    count_parameters,
    freeze_all_but_head,
    head_of,
    make_model,
    set_frozen_batchnorm_to_eval,
    unfreeze,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate(model, loader):
    """Accuracy on a loader."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        for images, labels in loader:
            scores = model(images.to(DEVICE, non_blocking=True))
            correct += (scores.argmax(1).cpu() == labels).sum().item()
            total += len(labels)
    return correct / total


def run_stage(model, stage, groups, epochs, train_loader, val_loader, history, log):
    """Train for some epochs with AdamW and a cosine learning rate. groups: [(parameters, learning rate)]."""
    # AdamW: adapts the step size of every weight; weight decay pulls weights gently towards 0
    optimizer = torch.optim.AdamW([{"params": p, "lr": lr} for p, lr in groups], weight_decay=0.05)
    # cosine: the learning rate falls smoothly from its start value to 0 over all the steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
    # label smoothing: the target is 90% on the right breed, the rest spread over the others,
    # so the model isn't pushed to be 100% sure (some breeds really look alike)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        set_frozen_batchnorm_to_eval(model)
        loss_sum, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                scores = model(images)
                loss = loss_fn(scores.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
            total += len(labels)
        val_acc = evaluate(model, val_loader)
        history.append(
            {
                "stage": stage,
                "epoch": len(history) + 1,
                "train_loss": loss_sum / total,
                "train_acc": correct / total,
                "val_acc": val_acc,
                "seconds": time.time() - start,
            }
        )
        log(
            f"{stage:10} epoch {len(history):2d}  train acc {correct / total:.3f}  val acc {val_acc:.3f}  "
            f"{time.time() - start:.1f}s"
        )


def train(name, seed=0, log=print):
    """Train a model by its recipe. Gives back the model and a dict of results."""
    torch.manual_seed(seed)
    train_loader, val_loader, test_loader = loaders(LAB / "data", seed=seed)
    model = make_model(name).to(DEVICE)
    history, start = [], time.time()
    if name == "resnet50":
        # stage 1: the pretrained layers are frozen, only the new head learns (fast, and it can't
        # damage the good pretrained features while the head is still random)
        freeze_all_but_head(model)
        run_stage(
            model,
            "head only",
            [(head_of(model).parameters(), 1e-3)],
            5,
            train_loader,
            val_loader,
            history,
            log,
        )
        # stage 2: everything learns; the pretrained layers with a 10 times lower rate than the head,
        # so they only adjust a little to the new task
        unfreeze(model)
        head_ids = {id(p) for p in head_of(model).parameters()}
        body = [p for p in model.parameters() if id(p) not in head_ids]
        run_stage(
            model,
            "fine-tune",
            [(body, 1e-4), (head_of(model).parameters(), 1e-3)],
            10,
            train_loader,
            val_loader,
            history,
            log,
        )
    elif name == "dinov2":
        # a "linear probe": the DINOv2 features stay exactly as they are, only the head learns
        freeze_all_but_head(model)
        run_stage(
            model,
            "head only",
            [(head_of(model).parameters(), 1e-3)],
            10,
            train_loader,
            val_loader,
            history,
            log,
        )
    elif name == "scratch":
        # no pretrained knowledge: every weight starts random and learns, for many more epochs
        run_stage(model, "scratch", [(model.parameters(), 2e-3)], 60, train_loader, val_loader, history, log)
    train_seconds = time.time() - start
    val_acc, test_acc = evaluate(model, val_loader), evaluate(model, test_loader)
    log(
        f"{name}: validation accuracy {val_acc:.4f}, test accuracy {test_acc:.4f}, {train_seconds / 60:.1f} min"
    )
    return model, {
        "model": name,
        "seed": seed,
        "parameters": count_parameters(model),
        "val_acc": val_acc,
        "test_acc": test_acc,
        "train_minutes": train_seconds / 60,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", choices=["resnet50", "dinov2", "scratch"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    model, result = train(args.model, args.seed)
    (LAB / "models").mkdir(exist_ok=True)
    (LAB / "outputs" / "results").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), LAB / "models" / f"{args.model}.pt")
    (LAB / "outputs" / "results" / f"{args.model}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
