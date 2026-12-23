"""Train the small CNN on CIFAR-10, with or without augmentation.

    uv run python src/train.py --augment --seed 0      # with random crop and flip
    uv run python src/train.py --no-augment --seed 0   # without

Saves the weights to models/<name>.pt and the history and test accuracy to outputs/runs/<name>.json.
Everything else (model, epochs, learning rate, seed) is the same for both, so the difference in
test accuracy is the effect of augmentation.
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
from src.model import SmallCNN, count_parameters


def evaluate(model, loader, device):
    """Average loss and accuracy on a loader, without changing the model."""
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    # no gradients needed: faster and uses less memory
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            scores = model(images)
            # reduction="sum" so the batches add up, then divide by the number of photos
            loss_sum += nn.functional.cross_entropy(scores.float(), labels, reduction="sum").item()
            correct += (scores.argmax(1) == labels).sum().item()
            total += len(labels)
    return loss_sum / total, correct / total


def train(augment, epochs=30, seed=0, batch_size=128, lr=0.1, device=None, data_dir=None, log=print):
    """Train one model. Gives back the model and a dict with the history and the test accuracy."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # the same seed gives the same starting weights and the same order of batches
    torch.manual_seed(seed)
    train_loader, val_loader, test_loader = loaders(data_dir or LAB / "data", augment, batch_size, seed)
    model = SmallCNN().to(device)
    # SGD with momentum: each step keeps 90% of the previous direction, so it rolls past small bumps.
    # weight decay pulls the weights a little towards 0 at each step, against overfitting
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
    # one-cycle: the learning rate rises for the first 20% of the steps, then falls slowly to almost 0
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader), pct_start=0.2
    )
    loss_fn = nn.CrossEntropyLoss()
    history = []
    log(
        f"{'with' if augment else 'without'} augmentation, seed {seed}, {count_parameters(model):,} parameters"
    )
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            # bfloat16 for the heavy maths: about twice as fast on this GPU, same accuracy
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                scores = model(images)
                loss = loss_fn(scores.float(), labels)
            # the usual three steps: clear old gradients, compute new ones, move the weights
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
            total += len(labels)
        val_loss, val_acc = evaluate(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / total,
                "train_acc": correct / total,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "seconds": time.time() - start,
            }
        )
        log(
            f"epoch {epoch:2d}  train acc {correct / total:.3f}  val acc {val_acc:.3f}  "
            f"val loss {val_loss:.3f}  {time.time() - start:.1f}s"
        )
    # the test set, once, at the end
    test_loss, test_acc = evaluate(model, test_loader, device)
    log(f"test accuracy {test_acc:.4f}")
    result = {
        "augment": augment,
        "seed": seed,
        "epochs": epochs,
        "parameters": count_parameters(model),
        "test_loss": test_loss,
        "test_acc": test_acc,
        "history": history,
    }
    return model, result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    name = f"{'aug' if args.augment else 'noaug'}_seed{args.seed}"
    model, result = train(args.augment, args.epochs, args.seed)
    # weights in models/ (not in git), the numbers in outputs/runs/ (in git)
    (LAB / "models").mkdir(exist_ok=True)
    (LAB / "outputs" / "runs").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), LAB / "models" / f"{name}.pt")
    (LAB / "outputs" / "runs" / f"{name}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
