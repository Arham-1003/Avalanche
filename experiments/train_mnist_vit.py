import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as tF

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avalanche import Tensor, nn, optim
from experiments.data import DataLoader, load_mnist
from experiments.utils import evaluate_avalanche, evaluate_pytorch, plot_training_curves


def patchify(images, patch_size=7):
    n, _, h, w = images.shape
    gh = h // patch_size
    gw = w // patch_size
    patches = images.reshape(n, gh, patch_size, gw, patch_size).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(patches.reshape(n, gh * gw, patch_size * patch_size))


class AvalancheMiniViT(nn.Module):
    def __init__(self, patch_dim=49, num_patches=16, embed_dim=64, num_heads=4, num_layers=2, num_classes=10, seed=42):
        self.training = True
        rng = np.random.default_rng(seed)
        self.patch_embed = nn.Linear(patch_dim, embed_dim, init="xavier", rng=rng)
        self.pos_embed = nn.Parameter(
            rng.normal(0.0, 0.02, size=(1, num_patches, embed_dim)).astype(np.float32)
        )
        self.blocks = [
            nn.TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio=2, rng=rng)
            for _ in range(num_layers)
        ]
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes, init="xavier", rng=rng)

    def forward(self, x):
        h = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return self.head(h.mean(axis=1))


class TorchMHSA(tnn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = float(1.0 / np.sqrt(self.head_dim))
        self.q_proj = tnn.Linear(embed_dim, embed_dim)
        self.k_proj = tnn.Linear(embed_dim, embed_dim)
        self.v_proj = tnn.Linear(embed_dim, embed_dim)
        self.out_proj = tnn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        b, t, d = x.shape
        h = self.num_heads
        dk = self.head_dim
        q = self.q_proj(x).reshape(b, t, h, dk).transpose(1, 2)
        k = self.k_proj(x).reshape(b, t, h, dk).transpose(1, 2)
        v = self.v_proj(x).reshape(b, t, h, dk).transpose(1, 2)
        attn = tF.softmax((q @ k.transpose(-1, -2)) * self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, t, d)
        return self.out_proj(out)


class TorchBlock(tnn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=2):
        super().__init__()
        self.ln1 = tnn.LayerNorm(embed_dim)
        self.attn = TorchMHSA(embed_dim, num_heads)
        self.ln2 = tnn.LayerNorm(embed_dim)
        self.fc1 = tnn.Linear(embed_dim, embed_dim * mlp_ratio)
        self.fc2 = tnn.Linear(embed_dim * mlp_ratio, embed_dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(tF.relu(self.fc1(self.ln2(x))))
        return x


class PyTorchMiniViT(tnn.Module):
    def __init__(self, patch_dim=49, num_patches=16, embed_dim=64, num_heads=4, num_layers=2, num_classes=10):
        super().__init__()
        self.patch_embed = tnn.Linear(patch_dim, embed_dim)
        self.pos_embed = tnn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.blocks = tnn.ModuleList(
            [TorchBlock(embed_dim, num_heads, mlp_ratio=2) for _ in range(num_layers)]
        )
        self.norm = tnn.LayerNorm(embed_dim)
        self.head = tnn.Linear(embed_dim, num_classes)

    def forward(self, x):
        h = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return self.head(h.mean(dim=1))


def sync_weights(av_model, pt_model):
    def copy_linear(av_l, pt_l):
        pt_l.weight.copy_(torch.from_numpy(av_l.weight.data.T.copy()))
        pt_l.bias.copy_(torch.from_numpy(av_l.bias.data.copy()))

    with torch.no_grad():
        copy_linear(av_model.patch_embed, pt_model.patch_embed)
        pt_model.pos_embed.copy_(torch.from_numpy(av_model.pos_embed.data.copy()))
        for av_b, pt_b in zip(av_model.blocks, pt_model.blocks):
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                copy_linear(getattr(av_b.attn, name), getattr(pt_b.attn, name))
            copy_linear(av_b.fc1, pt_b.fc1)
            copy_linear(av_b.fc2, pt_b.fc2)
        copy_linear(av_model.head, pt_model.head)


def train_avalanche(model, train_loader, val_loader, epochs, lr, weight_decay):
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time_s": []}
    best_val = -1.0
    best_ep = 0
    best_state = {}

    print("\n=== Training Avalanche Mini-ViT (NumPy Self-Attention) ===", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        count = 0

        t0 = time.perf_counter()
        for xb, yb in train_loader:
            opt.zero_grad()
            logits = model(Tensor(xb, requires_grad=False))
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            bs = len(yb)
            total_loss += float(loss.item()) * bs
            correct += int(np.sum(np.argmax(logits.data, axis=1) == yb))
            count += bs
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

    print("\n=== Training PyTorch Mini-ViT (CPU reference) ===", flush=True)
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
    parser = argparse.ArgumentParser(description="Bonus A: MNIST Mini-ViT (Avalanche vs PyTorch)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    torch.set_num_threads(args.torch_threads)
    data = load_mnist(data_dir=args.data_dir, flatten=False, normalize=True, seed=args.seed)
    X_train = patchify(data["X_train"], patch_size=7)
    X_val = patchify(data["X_val"], patch_size=7)
    X_test = patchify(data["X_test"], patch_size=7)

    av_model = AvalancheMiniViT(seed=args.seed)
    pt_model = PyTorchMiniViT()
    sync_weights(av_model, pt_model)
    n_params = sum(p.size for p in av_model.parameters())
    openblas = os.environ.get("OPENBLAS_NUM_THREADS")
    print(
        f"Mini-ViT (16 tokens x 7x7 patches, D=64, H=4, L=2) | params={n_params:,} | "
        f"OPENBLAS_NUM_THREADS={openblas or 'default'} | torch_threads={torch.get_num_threads()}",
        flush=True,
    )

    av_loader = DataLoader(X_train, data["y_train"], batch_size=args.batch_size, shuffle=True, seed=args.seed + 100)
    pt_loader = DataLoader(X_train, data["y_train"], batch_size=args.batch_size, shuffle=True, seed=args.seed + 100)
    val_loader = DataLoader(X_val, data["y_val"], batch_size=256, shuffle=False)
    test_loader = DataLoader(X_test, data["y_test"], batch_size=256, shuffle=False)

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
    ratio = av_avg / pt_avg if pt_avg > 0 else float("inf")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    curves_path = plot_training_curves(
        av_hist,
        pt_hist,
        results_dir / "mnist_vit_curves.png",
        title=f"Bonus A: MNIST Mini-ViT (16 tokens, D=64, H=4, L=2, Adam lr={args.lr})",
        target_acc=97.0,
    )
    np.savez(results_dir / "mnist_vit_avalanche.npz", **av_best_state)

    summary = {
        "architecture": "Mini-ViT: Patch(7x7->16 tokens) -> Linear(49,64)+PosEmbed -> 2xTransformerBlock(D=64,H=4,MLP=128) -> LN -> MeanPool -> Linear(64,10)",
        "num_params": n_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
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
            "total_train_time_s": float(np.sum(av_hist["epoch_time_s"])),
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
            "total_train_time_s": float(np.sum(pt_hist["epoch_time_s"])),
            "history": pt_hist,
        },
        "avalanche_vs_pytorch_time_ratio": ratio,
    }
    json_path = results_dir / "mnist_vit_benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Final Held-Out Test Summary ===")
    print(
        f"Avalanche: final_test={av_test_acc:.2f}% (loss={av_test_loss:.4f}) | "
        f"best_val@ep{av_best_ep}={av_best_val:.2f}% -> best_test={av_best_test_acc:.2f}% "
        f"(loss={av_best_test_loss:.4f}) | avg_epoch={av_avg:.3f}s"
    )
    print(
        f"PyTorch:   final_test={pt_test_acc:.2f}% (loss={pt_test_loss:.4f}) | "
        f"best_val@ep{pt_best_ep}={pt_best_val:.2f}% -> best_test={pt_best_test_acc:.2f}% "
        f"(loss={pt_best_test_loss:.4f}) | avg_epoch={pt_avg:.3f}s"
    )
    print(f"Time ratio (Avalanche / PyTorch): {ratio:.2f}x")
    print(f"Saved curves:    {curves_path}")
    print(f"Saved benchmark: {json_path}")


if __name__ == "__main__":
    main()
