import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as tF

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avalanche import Tensor, nn, optim


def _naive_conv2d(x, w, b, pad=1):
    n, c_in, h, width = x.shape
    c_out, _, kh, kw = w.shape
    h_out = h + 2 * pad - kh + 1
    w_out = width + 2 * pad - kw + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((n, c_out, h_out, w_out), dtype=x.dtype)
    for ni in range(n):
        for co in range(c_out):
            for hi in range(h_out):
                for wi in range(w_out):
                    total = b[co]
                    for ci in range(c_in):
                        for ki in range(kh):
                            for kj in range(kw):
                                total += x_pad[ni, ci, hi + ki, wi + kj] * w[co, ci, ki, kj]
                    out[ni, co, hi, wi] = total
    return out


def bench_conv_race():
    rng = np.random.default_rng(0)
    x_np = rng.normal(size=(8, 3, 14, 14)).astype(np.float32)
    w_np = rng.normal(scale=0.2, size=(8, 3, 3, 3)).astype(np.float32)
    b_np = np.zeros(8, dtype=np.float32)

    t0 = time.perf_counter()
    ref = _naive_conv2d(x_np, w_np, b_np, pad=1)
    naive_ms = (time.perf_counter() - t0) * 1000.0

    conv_av = nn.Conv2D(3, 8, 3, padding=1)
    conv_av.weight.data = w_np.copy()
    conv_av.bias.data = b_np.copy()
    x_av = Tensor(x_np, requires_grad=False)
    out_av = conv_av(x_av)
    np.testing.assert_allclose(out_av.data, ref, rtol=1e-4, atol=1e-5)

    t0 = time.perf_counter()
    for _ in range(50):
        conv_av(x_av)
    im2col_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    conv_pt = tnn.Conv2d(3, 8, 3, padding=1)
    with torch.no_grad():
        conv_pt.weight.copy_(torch.from_numpy(w_np))
        conv_pt.bias.copy_(torch.from_numpy(b_np))
    x_pt = torch.from_numpy(x_np)
    with torch.no_grad():
        conv_pt(x_pt)
        t0 = time.perf_counter()
        for _ in range(50):
            conv_pt(x_pt)
    pt_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    return {
        "naive_6loop_ms": naive_ms,
        "avalanche_im2col_ms": im2col_ms,
        "pytorch_conv2d_ms": pt_ms,
        "im2col_speedup_vs_naive": naive_ms / im2col_ms,
    }


def _time_fn(fn, warmup=3, iters=20):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_ops():
    rng = np.random.default_rng(1)
    torch.set_num_threads(4)
    results = {}

    x_np = rng.normal(size=(128, 784)).astype(np.float32)
    up_np = rng.normal(size=(128, 256)).astype(np.float32)
    lin_av = nn.Linear(784, 256)
    lin_pt = tnn.Linear(784, 256)
    x_pt = torch.from_numpy(x_np)
    up_pt = torch.from_numpy(up_np)

    def lin_av_step():
        lin_av.zero_grad()
        lin_av(Tensor(x_np)).backward(up_np)

    def lin_pt_step():
        lin_pt.zero_grad()
        lin_pt(x_pt).backward(up_pt)

    results["Linear\n(128, 784→256)"] = {
        "avalanche_ms": _time_fn(lin_av_step),
        "pytorch_ms": _time_fn(lin_pt_step),
    }

    xc_np = rng.normal(size=(128, 16, 14, 14)).astype(np.float32)
    upc_np = rng.normal(size=(128, 32, 14, 14)).astype(np.float32)
    conv_av = nn.Conv2D(16, 32, 3, padding=1)
    conv_pt = tnn.Conv2d(16, 32, 3, padding=1)
    xc_pt = torch.from_numpy(xc_np)
    upc_pt = torch.from_numpy(upc_np)

    def conv_av_step():
        conv_av.zero_grad()
        conv_av(Tensor(xc_np, requires_grad=True)).backward(upc_np)

    def conv_pt_step():
        conv_pt.zero_grad()
        conv_pt(xc_pt.clone().requires_grad_(True)).backward(upc_pt)

    results["Conv2D\n(128, 16→32, 14×14)"] = {
        "avalanche_ms": _time_fn(conv_av_step, iters=10),
        "pytorch_ms": _time_fn(conv_pt_step, iters=10),
    }

    xp_np = rng.normal(size=(128, 16, 28, 28)).astype(np.float32)
    upp_np = rng.normal(size=(128, 16, 14, 14)).astype(np.float32)
    pool_av = nn.MaxPool2D(2)
    pool_pt = tnn.MaxPool2d(2)
    xp_pt = torch.from_numpy(xp_np)
    upp_pt = torch.from_numpy(upp_np)

    def pool_av_step():
        pool_av(Tensor(xp_np, requires_grad=True)).backward(upp_np)

    def pool_pt_step():
        pool_pt(xp_pt.clone().requires_grad_(True)).backward(upp_pt)

    results["MaxPool2D\n(128, 16, 28×28)"] = {
        "avalanche_ms": _time_fn(pool_av_step, iters=15),
        "pytorch_ms": _time_fn(pool_pt_step, iters=15),
    }

    xa_np = rng.normal(size=(128, 16, 64)).astype(np.float32)
    upa_np = rng.normal(size=(128, 16, 64)).astype(np.float32)
    attn_av = nn.MultiHeadSelfAttention(64, 4)

    class TorchAttn(tnn.Module):
        def __init__(self):
            super().__init__()
            self.q = tnn.Linear(64, 64)
            self.k = tnn.Linear(64, 64)
            self.v = tnn.Linear(64, 64)
            self.o = tnn.Linear(64, 64)

        def forward(self, z):
            b, t, d = z.shape
            q = self.q(z).reshape(b, t, 4, 16).transpose(1, 2)
            k = self.k(z).reshape(b, t, 4, 16).transpose(1, 2)
            v = self.v(z).reshape(b, t, 4, 16).transpose(1, 2)
            a = tF.softmax((q @ k.transpose(-1, -2)) * 0.25, dim=-1)
            return self.o((a @ v).transpose(1, 2).reshape(b, t, d))

    attn_pt = TorchAttn()
    xa_pt = torch.from_numpy(xa_np)
    upa_pt = torch.from_numpy(upa_np)

    def attn_av_step():
        attn_av.zero_grad()
        attn_av(Tensor(xa_np, requires_grad=True)).backward(upa_np)

    def attn_pt_step():
        attn_pt.zero_grad()
        attn_pt(xa_pt.clone().requires_grad_(True)).backward(upa_pt)

    results["MHSA\n(128, 16, 64, H=4)"] = {
        "avalanche_ms": _time_fn(attn_av_step, iters=15),
        "pytorch_ms": _time_fn(attn_pt_step, iters=15),
    }

    mlp_av = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))
    opt_av = optim.Adam(mlp_av.parameters(), lr=1e-3, weight_decay=1e-4)
    for p in mlp_av.parameters():
        p.grad = rng.normal(size=p.shape).astype(np.float32)

    mlp_pt = tnn.Sequential(tnn.Linear(784, 256), tnn.ReLU(), tnn.Linear(256, 128), tnn.ReLU(), tnn.Linear(128, 10))
    opt_pt = torch.optim.Adam(mlp_pt.parameters(), lr=1e-3, weight_decay=1e-4)
    for p in mlp_pt.parameters():
        p.grad = torch.from_numpy(rng.normal(size=tuple(p.shape)).astype(np.float32))

    results["Adam.step()\n(235k params)"] = {
        "avalanche_ms": _time_fn(opt_av.step, iters=50),
        "pytorch_ms": _time_fn(opt_pt.step, iters=50),
    }

    for vals in results.values():
        vals["ratio"] = vals["avalanche_ms"] / vals["pytorch_ms"]
    return results


def bench_threads():
    threads = [1, 2, 4, 8, 14]
    av_times = []
    pt_times = []

    av_code = (
        "import time, numpy as np\n"
        "from avalanche import Tensor, nn, optim\n"
        "rng = np.random.default_rng(0)\n"
        "x = rng.normal(size=(128, 784)).astype(np.float32)\n"
        "y = rng.integers(0, 10, size=(128,)).astype(np.int64)\n"
        "m = nn.Sequential(nn.Linear(784,256), nn.ReLU(), nn.Linear(256,128), nn.ReLU(), nn.Linear(128,10))\n"
        "c = nn.CrossEntropyLoss(); o = optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)\n"
        "for _ in range(5): o.zero_grad(); c(m(Tensor(x)), y).backward(); o.step()\n"
        "t0 = time.perf_counter()\n"
        "for _ in range(100): o.zero_grad(); c(m(Tensor(x)), y).backward(); o.step()\n"
        "print(f'{(time.perf_counter()-t0)*10:.4f}')\n"
    )
    pt_code = (
        "import time, numpy as np, torch, torch.nn as tnn\n"
        "torch.set_num_threads({nt})\n"
        "rng = np.random.default_rng(0)\n"
        "x = torch.from_numpy(rng.normal(size=(128, 784)).astype(np.float32))\n"
        "y = torch.from_numpy(rng.integers(0, 10, size=(128,)).astype(np.int64))\n"
        "m = tnn.Sequential(tnn.Linear(784,256), tnn.ReLU(), tnn.Linear(256,128), tnn.ReLU(), tnn.Linear(128,10))\n"
        "c = tnn.CrossEntropyLoss(); o = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)\n"
        "for _ in range(5): o.zero_grad(); c(m(x), y).backward(); o.step()\n"
        "t0 = time.perf_counter()\n"
        "for _ in range(100): o.zero_grad(); c(m(x), y).backward(); o.step()\n"
        "print(f'{{(time.perf_counter()-t0)*10:.4f}}')\n"
    )

    for nt in threads:
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = str(nt)
        out_av = subprocess.check_output([sys.executable, "-c", av_code], env=env, text=True)
        out_pt = subprocess.check_output([sys.executable, "-c", pt_code.format(nt=nt)], env=env, text=True)
        av_ms = float(out_av.strip())
        pt_ms = float(out_pt.strip())
        av_times.append(av_ms)
        pt_times.append(pt_ms)
        print(
            f"  threads={nt:2d} | Avalanche={av_ms:6.2f} ms/step | PyTorch={pt_ms:6.2f} ms/step | ratio={av_ms/pt_ms:.2f}x",
            flush=True,
        )

    return {"threads": threads, "avalanche_ms_per_step": av_times, "pytorch_ms_per_step": pt_times}


def plot_speed_race(data, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9), dpi=150)

    ax0 = axes[0]
    cv = data["conv_vectorization"]
    labels = ["Naive\n6-Loop", "Avalanche\nim2col", "PyTorch\nConv2d"]
    vals = [cv["naive_6loop_ms"], cv["avalanche_im2col_ms"], cv["pytorch_conv2d_ms"]]
    colors = ["#dc2626", "#1f77b4", "#ff7f0e"]
    bars = ax0.bar(labels, vals, color=colors, edgecolor="#1e293b", lw=0.8)
    ax0.set_yscale("log")
    ax0.set_ylabel("Forward Time (ms, log scale)")
    ax0.set_title(f"Conv2D Race ({cv['im2col_speedup_vs_naive']:.0f}x vs Naive)")
    ax0.grid(axis="y", alpha=0.3, which="both")
    for bar, v in zip(bars, vals):
        ax0.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1 = axes[1]
    ops = data["op_latencies"]
    short_labels = {
        "Linear\n(128, 784→256)": "Linear\n784→256",
        "Conv2D\n(128, 16→32, 14×14)": "Conv2D\n16→32",
        "MaxPool2D\n(128, 16, 28×28)": "MaxPool\n28×28",
        "MHSA\n(128, 16, 64, H=4)": "MHSA\nD=64, H=4",
        "Adam.step()\n(235k params)": "Adam\n235k",
    }
    names = list(ops.keys())
    av_vals = [ops[n]["avalanche_ms"] for n in names]
    pt_vals = [ops[n]["pytorch_ms"] for n in names]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax1.bar(x - w / 2, av_vals, w, label="Avalanche (4 thr)", color="#1f77b4")
    b2 = ax1.bar(x + w / 2, pt_vals, w, label="PyTorch (4 thr)", color="#ff7f0e")
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_labels.get(n, n) for n in names], fontsize=8.5)
    ax1.set_ylabel("Fwd + Bwd Time (ms)")
    ax1.set_title("Op-by-Op Latency (Matched 4 Threads)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(frameon=True, fontsize=8)
    for bar, v in zip(b1, av_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color="#1e3a8a")
    for bar, v in zip(b2, pt_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color="#9a3412")

    ax2 = axes[2]
    ts = data["thread_sweep"]
    ax2.plot(ts["threads"], ts["avalanche_ms_per_step"], marker="o", lw=2, color="#1f77b4", label="Avalanche (OpenBLAS)")
    ax2.plot(ts["threads"], ts["pytorch_ms_per_step"], marker="s", lw=2, color="#ff7f0e", label="PyTorch (oneDNN/MKL)")
    ax2.set_xticks(ts["threads"])
    ax2.set_xlabel("Thread Count")
    ax2.set_ylabel("Time per MLP Step (ms)")
    ax2.set_title("Hybrid-CPU Thread Scaling (Core Ultra 5)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True, fontsize=8)

    fig.suptitle("Bonus B: Avalanche vs. PyTorch CPU — Structured Speed Race", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("1/3 Running Conv2D Vectorization Race (Naive 6-Loop vs im2col vs PyTorch)...", flush=True)
    conv_race = bench_conv_race()
    print(
        f"  Naive={conv_race['naive_6loop_ms']:.2f}ms | im2col={conv_race['avalanche_im2col_ms']:.2f}ms "
        f"({conv_race['im2col_speedup_vs_naive']:.1f}x faster) | PyTorch={conv_race['pytorch_conv2d_ms']:.2f}ms",
        flush=True,
    )

    print("2/3 Running Op-by-Op Fwd+Bwd Latency Benchmark (4 threads)...", flush=True)
    op_lat = bench_ops()
    for name, vals in op_lat.items():
        clean = name.replace("\n", " ")
        print(f"  {clean:26s} | Avalanche={vals['avalanche_ms']:6.2f}ms | PyTorch={vals['pytorch_ms']:6.2f}ms | ratio={vals['ratio']:.2f}x", flush=True)

    print("3/3 Running Hybrid-CPU Thread Sweep (1, 2, 4, 8, 14)...", flush=True)
    thread_sweep = bench_threads()

    end_to_end = {}
    for key, fname in [
        ("mnist_mlp", "mnist_mlp_benchmark.json"),
        ("fashion_cnn", "fashion_cnn_benchmark.json"),
        ("mnist_vit", "mnist_vit_benchmark.json"),
    ]:
        p = results_dir / fname
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            end_to_end[key] = {
                "avalanche_final_test_acc_pct": d["avalanche"]["final_test_acc_pct"],
                "pytorch_final_test_acc_pct": d["pytorch"]["final_test_acc_pct"],
                "avalanche_avg_epoch_s": d["avalanche"]["avg_epoch_time_s"],
                "pytorch_avg_epoch_s": d["pytorch"]["avg_epoch_time_s"],
                "ratio": d["avalanche_vs_pytorch_time_ratio"],
                "num_params": d["num_params"],
            }

    summary = {
        "cpu_count": os.cpu_count(),
        "conv_vectorization": conv_race,
        "op_latencies": op_lat,
        "thread_sweep": thread_sweep,
        "end_to_end_models": end_to_end,
    }
    json_path = results_dir / "speed_race.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    chart_path = results_dir / "speed_race_chart.png"
    plot_speed_race(summary, chart_path)
    print(f"\nSaved speed race data:  {json_path}")
    print(f"Saved speed race chart: {chart_path}")


if __name__ == "__main__":
    main()
