from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import avalanche as av
from avalanche import Tensor


def evaluate_avalanche(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0

    with av.no_grad():
        for xb, yb in loader:
            logits = model(Tensor(xb, requires_grad=False))
            loss = criterion(logits, yb)
            bs = len(yb)
            total_loss += float(loss.item()) * bs
            preds = np.argmax(logits.data, axis=1)
            correct += int(np.sum(preds == yb))
            count += bs

    return total_loss / count, 100.0 * correct / count


def evaluate_pytorch(model, loader, criterion):
    import torch

    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0

    with torch.no_grad():
        for xb, yb in loader:
            logits = model(torch.from_numpy(xb))
            loss = criterion(logits, torch.from_numpy(yb))
            bs = len(yb)
            total_loss += float(loss.item()) * bs
            preds = logits.argmax(dim=1).numpy()
            correct += int(np.sum(preds == yb))
            count += bs

    return total_loss / count, 100.0 * correct / count


def plot_training_curves(av_history, pt_history, save_path, title, target_acc=None):
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1, len(av_history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    ax_loss.plot(epochs, av_history["train_loss"], label="Avalanche Train", color="#1f77b4", lw=2)
    ax_loss.plot(epochs, av_history["val_loss"], label="Avalanche Val", color="#1f77b4", lw=2, ls="--")
    if pt_history is not None:
        ax_loss.plot(epochs, pt_history["train_loss"], label="PyTorch Train", color="#ff7f0e", lw=2, alpha=0.85)
        ax_loss.plot(epochs, pt_history["val_loss"], label="PyTorch Val", color="#ff7f0e", lw=2, ls="--", alpha=0.85)
    ax_loss.set_title("Cross-Entropy Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(frameon=True)

    ax_acc.plot(epochs, av_history["train_acc"], label="Avalanche Train", color="#1f77b4", lw=2)
    ax_acc.plot(epochs, av_history["val_acc"], label="Avalanche Val", color="#1f77b4", lw=2, ls="--")
    if pt_history is not None:
        ax_acc.plot(epochs, pt_history["train_acc"], label="PyTorch Train", color="#ff7f0e", lw=2, alpha=0.85)
        ax_acc.plot(epochs, pt_history["val_acc"], label="PyTorch Val", color="#ff7f0e", lw=2, ls="--", alpha=0.85)
    if target_acc is not None:
        ax_acc.axhline(target_acc, color="#2ca02c", ls=":", lw=2, label=f"Target ({target_acc:.0f}%)")
    ax_acc.set_title("Classification Accuracy (%)")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(frameon=True, loc="lower right")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
