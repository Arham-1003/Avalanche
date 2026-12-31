import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as tnn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avalanche import Tensor, nn, optim
from experiments.data import DataLoader, load_fashion_mnist
from experiments.utils import evaluate_avalanche, evaluate_pytorch, plot_training_curves


def build_cnns(seed):
    rng = np.random.default_rng(seed)

    av_model = nn.Sequential(
        nn.Conv2D(1, 16, kernel_size=3, padding=1, init="kaiming", rng=rng),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2D(2),
        nn.Conv2D(16, 32, kernel_size=3, padding=1, init="kaiming", rng=rng),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2D(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 128, init="kaiming", rng=rng),
        nn.ReLU(),
        nn.Linear(128, 10, init="kaiming", rng=rng),
    )

    pt_model = tnn.Sequential(
        tnn.Conv2d(1, 16, kernel_size=3, padding=1),
        tnn.BatchNorm2d(16),
        tnn.ReLU(),
        tnn.MaxPool2d(2),
        tnn.Conv2d(16, 32, kernel_size=3, padding=1),
        tnn.BatchNorm2d(32),
        tnn.ReLU(),
        tnn.MaxPool2d(2),
        tnn.Flatten(),
        tnn.Linear(32 * 7 * 7, 128),
        tnn.ReLU(),
        tnn.Linear(128, 10),
    )

    with torch.no_grad():
        for i in (0, 4):
            pt_model[i].weight.copy_(torch.from_numpy(av_model[i].weight.data.copy()))
            pt_model[i].bias.copy_(torch.from_numpy(av_model[i].bias.data.copy()))
        for i in (9, 11):
            pt_model[i].weight.copy_(torch.from_numpy(av_model[i].weight.data.T.copy()))
            pt_model[i].bias.copy_(torch.from_numpy(av_model[i].bias.data.copy()))

    return av_model, pt_model


def train_avalanche(model, train_loader, val_loader, epochs, lr, weight_decay):
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time_s": []}
    best_val = -1.0
    best_ep = 0
    best_state = {}

    print("\n=== Training Avalanche CNN (NumPy im2col/col2im) ===", flush=True)
    n_batches = len(train_loader)
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        count = 0

        t0 = time.perf_counter()
        for step, (xb, yb) in enumerate(train_loader, start=1):
            opt.zero_grad()
            logits = model(Tensor(xb, requires_grad=False))
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()

            bs = len(yb)
            total_loss += float(loss.item()) * bs
            correct += int(np.sum(np.argmax(logits.data, axis=1) == yb))
            count += bs
            if step % 100 == 0 or step == n_batches:
                print(
                    f"  [ep {ep:02d} batch {step:3d}/{n_batches}] "
                    f"loss={total_loss/count:.4f} acc={100*correct/count:.2f}% "
                    f"elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
        dt = time.perf_counter() - t0

        tr_loss = total_loss / count
        tr_acc = 100.0 * correct / count
        val_loss, val_acc = evaluate_avalanche(model, val_loader, criterion)

        hist["train_loss"].append(tr_loss)
        hist["train_acc"].append(tr_acc)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        hist["epoch_time_s"].append(dt)

        if val_acc > best_val:
            best_val = val_acc
            best_ep = ep
            best_state = model.state_dict()

        print(
            f"Epoch {ep:02d}/{epochs} | train_loss={tr_loss:.4f} train_acc={tr_acc:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}% | time={dt:.3f}s",
            flush=True,
        )
    return hist, best_state, best_ep, best_val


def train_pytorch(model, train_loader, val_loader, epochs, lr, weight_decay):
    criterion = tnn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time_s": []}
    best_val = -1.0
    best_ep = 0
    best_state = {}

    print("\n=== Training PyTorch CNN (CPU reference) ===")
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        count = 0

        t0 = time.perf_counter()
        for xb, yb in train_loader:
            opt.zero_grad()
            logits = model(torch.from_numpy(xb))
            loss = criterion(logits, torch.from_numpy(yb))
            loss.backward()
            opt.step()

            bs = len(yb)
            total_loss += float(loss.item()) * bs
            correct += int(np.sum(logits.detach().argmax(dim=1).numpy() == yb))
            count += bs
        dt = time.perf_counter() - t0

        tr_loss = total_loss / count
        tr_acc = 100.0 * correct / count
        val_loss, val_acc = evaluate_pytorch(model, val_loader, criterion)

        hist["train_loss"].append(tr_loss)
        hist["train_acc"].append(tr_acc)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        hist["epoch_time_s"].append(dt)

        if val_acc > best_val:
            best_val = val_acc
            best_ep = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {ep:02d}/{epochs} | train_loss={tr_loss:.4f} train_acc={tr_acc:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}% | time={dt:.3f}s",
            flush=True,
        )
    return hist, best_state, best_ep, best_val


def main():
    parser = argparse.ArgumentParser(description="Train Fashion-MNIST CNN: Avalanche vs PyTorch")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    data = load_fashion_mnist(data_dir=args.data_dir, flatten=False, normalize=True, seed=args.seed)
    print(
        f"Fashion-MNIST loaded: train={len(data['X_train'])}, val={len(data['X_val'])}, "
        f"test={len(data['X_test'])}, mean={data['mean']:.4f}, std={data['std']:.4f}",
        flush=True,
    )
    if args.download_only:
        return

    torch.set_num_threads(args.torch_threads)
    av_model, pt_model = build_cnns(args.seed)
    n_params = sum(p.size for p in av_model.parameters())
    openblas = os.environ.get("OPENBLAS_NUM_THREADS")
    print(
        f"CNN params: {n_params:,} | OPENBLAS_NUM_THREADS={openblas or 'default'} | "
        f"torch_threads={torch.get_num_threads()}",
        flush=True,
    )

    av_loader = DataLoader(data["X_train"], data["y_train"], batch_size=args.batch_size, shuffle=True, seed=args.seed + 100)
    pt_loader = DataLoader(data["X_train"], data["y_train"], batch_size=args.batch_size, shuffle=True, seed=args.seed + 100)
    val_loader = DataLoader(data["X_val"], data["y_val"], batch_size=256, shuffle=False)
    test_loader = DataLoader(data["X_test"], data["y_test"], batch_size=256, shuffle=False)

    av_hist, av_best_state, av_best_ep, av_best_val = train_avalanche(
        av_model, av_loader, val_loader, args.epochs, args.lr, args.weight_decay
    )
    pt_hist, pt_best_state, pt_best_ep, pt_best_val = train_pytorch(
        pt_model, pt_loader, val_loader, args.epochs, args.lr, args.weight_decay
    )

    av_test_loss, av_test_acc = evaluate_avalanche(av_model, test_loader, nn.CrossEntropyLoss())
    pt_test_loss, pt_test_acc = evaluate_pytorch(pt_model, test_loader, tnn.CrossEntropyLoss())

    av_model.load_state_dict(av_best_state)
    av_best_test_loss, av_best_test_acc = evaluate_avalanche(av_model, test_loader, nn.CrossEntropyLoss())
    pt_model.load_state_dict(pt_best_state)
    pt_best_test_loss, pt_best_test_acc = evaluate_pytorch(pt_model, test_loader, tnn.CrossEntropyLoss())

    av_avg = float(np.mean(av_hist["epoch_time_s"]))
    pt_avg = float(np.mean(pt_hist["epoch_time_s"]))
    av_total = float(np.sum(av_hist["epoch_time_s"]))
    pt_total = float(np.sum(pt_hist["epoch_time_s"]))
    ratio = av_avg / pt_avg if pt_avg > 0 else float("inf")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    curves_path = plot_training_curves(
        av_hist,
        pt_hist,
        results_dir / "fashion_cnn_curves.png",
        title=f"Fashion-MNIST CNN (2×Conv+BN+Pool → FC, Adam lr={args.lr}, bs={args.batch_size})",
        target_acc=90.0,
    )
    np.savez(results_dir / "fashion_cnn_avalanche.npz", **av_best_state)

    summary = {
        "architecture": (
            "Conv2D(1,16,3,p=1)->BN->ReLU->Pool(2)->"
            "Conv2D(16,32,3,p=1)->BN->ReLU->Pool(2)->"
            "Flatten->Linear(1568,128)->ReLU->Linear(128,10)"
        ),
        "num_params": n_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "target_test_acc_pct": 90.0,
        "openblas_num_threads": openblas,
        "torch_num_threads": torch.get_num_threads(),
        "avalanche": {
            "final_test_loss": av_test_loss,
            "final_test_acc_pct": av_test_acc,
            "best_val_epoch": av_best_ep,
            "best_val_acc_pct": av_best_val,
            "best_test_loss": av_best_test_loss,
            "best_test_acc_pct": av_best_test_acc,
            "avg_epoch_time_s": av_avg,
            "total_train_time_s": av_total,
            "history": av_hist,
        },
        "pytorch": {
            "final_test_loss": pt_test_loss,
            "final_test_acc_pct": pt_test_acc,
            "best_val_epoch": pt_best_ep,
            "best_val_acc_pct": pt_best_val,
            "best_test_loss": pt_best_test_loss,
            "best_test_acc_pct": pt_best_test_acc,
            "avg_epoch_time_s": pt_avg,
            "total_train_time_s": pt_total,
            "history": pt_hist,
        },
        "avalanche_vs_pytorch_time_ratio": ratio,
        "passed_target": av_best_test_acc >= 90.0,
    }
    json_path = results_dir / "fashion_cnn_benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Final Held-Out Test Summary ===")
    print(
        f"Avalanche: final_test={av_test_acc:.2f}% (loss={av_test_loss:.4f}) | "
        f"best_val@ep{av_best_ep}={av_best_val:.2f}% -> best_test={av_best_test_acc:.2f}% "
        f"(loss={av_best_test_loss:.4f}) | avg_epoch={av_avg:.3f}s, total={av_total:.2f}s"
    )
    print(
        f"PyTorch:   final_test={pt_test_acc:.2f}% (loss={pt_test_loss:.4f}) | "
        f"best_val@ep{pt_best_ep}={pt_best_val:.2f}% -> best_test={pt_best_test_acc:.2f}% "
        f"(loss={pt_best_test_loss:.4f}) | avg_epoch={pt_avg:.3f}s, total={pt_total:.2f}s"
    )
    print(f"Time ratio (Avalanche / PyTorch): {ratio:.2f}x")
    print(f"Target (>= 90.0%): {'PASSED' if av_best_test_acc >= 90.0 else 'MISSED'}")
    print(f"Saved curves:    {curves_path}")
    print(f"Saved benchmark: {json_path}")


if __name__ == "__main__":
    main()
