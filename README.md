# Project: Avalanche

A clean, fast, **NumPy-only** deep learning library with reverse-mode automatic differentiation, built from scratch for the **Scale Winter Capstone Project '26**.

Every module inside `avalanche/` imports **only** the Python standard library and `numpy` (enforced automatically by an AST check in `tests/test_autograd.py`). PyTorch is used strictly for gradient verification and benchmarking.

Repository: https://github.com/Arham-1003/Project-Avalanche

---

## Table of Contents
1. [Basics & Key Concepts](#1-basics--key-concepts)
2. [Headline Results (Measured on Local CPU)](#2-headline-results-measured-on-local-cpu)
3. [Architecture & Data Flow](#3-architecture--data-flow)
4. [Core Theory & Math](#4-core-theory--math)
   - [Reverse-Mode Autograd Engine](#reverse-mode-autograd-engine)
   - [Neural Network Layers, Stability & Optimizers](#neural-network-layers-stability--optimizers)
   - [MLP on MNIST & Systems Optimization](#mlp-on-mnist--systems-optimization)
   - [Vectorized CNN (`im2col` / `col2im`) on Fashion-MNIST](#vectorized-cnn-im2col--col2im-on-fashion-mnist)
   - [Multi-Head Self-Attention & Mini-ViT](#multi-head-self-attention--mini-vit)
   - [Speed Race & CPU Performance Analysis](#speed-race--cpu-performance-analysis)
5. [Engineering Bugs Caught & Fixed](#5-engineering-bugs-caught--fixed)
6. [Project Structure](#6-project-structure)
7. [Quickstart & Developing With Avalanche](#7-quickstart--developing-with-avalanche)
8. [Training Curves & Benchmark Charts](#8-training-curves--benchmark-charts)

---

## 1. Basics & Key Concepts

If you are newer to deep learning or brushing up on terminology, here are the core terms used across this project:

- **Tensor:** An N-dimensional array of numbers (like a NumPy `ndarray`). A 0-D tensor is a scalar, 1-D is a vector, 2-D is a matrix, and 4-D holds image batches as `(N, C, H, W)` — batch size, channels, height, and width. In Avalanche, `Tensor` wraps a NumPy array and also tracks gradients.
- **Computational Graph (DAG — Directed Acyclic Graph):** A flowchart of math operations built automatically during the forward pass. Each node is a `Tensor`, and arrows connect inputs to outputs with no loops.
- **Autograd (Automatic Differentiation) & Backpropagation:** The algorithm that walks the computational graph backwards from the final error (loss) and uses the calculus chain rule to compute how much each parameter contributed to the error. Those numbers are **gradients**.
- **MLP (Multi-Layer Perceptron):** The classic feedforward neural network made of stacked dense (`Linear`) layers separated by non-linear activations (`ReLU`). It flattens an image into a long 1-D vector of pixel values before classifying it.
- **CNN (Convolutional Neural Network):** A neural network built for images. Instead of looking at flattened pixels separately, it slides small learnable filters (`3x3` grids) across the image to detect edges, shapes, and textures, then shrinks spatial size with pooling (`MaxPool2D`).
- **`im2col` and `col2im` (Image-to-Column / Column-to-Image):** A standard trick that rearranges overlapping image patches into rows of one large 2-D matrix (`im2col`) so convolution becomes a single fast matrix multiply instead of six slow nested loops. `col2im` folds the gradients back into image shape during backpropagation.
- **ViT (Vision Transformer) & MHSA (Multi-Head Self-Attention):** A modern alternative to CNNs. A ViT chops an image into small square patches (like words in a sentence) and feeds them into Transformer blocks. **Multi-Head Self-Attention** lets every patch look at and weigh information from every other patch in parallel.
- **MNIST (Modified National Institute of Standards and Technology database):** A classic dataset of handwritten digits (`0`–`9`). It contains **60,000 training** and **10,000 test** grayscale images, each `28x28` pixels.
- **Fashion-MNIST:** A harder drop-in replacement for MNIST containing **60,000 training** and **10,000 test** `28x28` grayscale images of 10 clothing categories (T-shirt, trouser, sneaker, coat, bag, etc.).
- **Softmax & Cross-Entropy Loss:** `Softmax` converts raw model scores (logits) into probabilities that add up to `1`. `Cross-Entropy Loss` measures how far those predicted probabilities are from the true label—penalizing confident wrong guesses heavily.
- **Optimizers — SGD (Stochastic Gradient Descent) & Adam (Adaptive Moment Estimation):** Algorithms that actually update model weights using the gradients. `SGD` steps opposite the gradient (optionally with momentum to smooth noisy steps). `Adam` adapts a separate step size per parameter using running averages of past gradients and squared gradients.
- **BatchNorm & LayerNorm:** Normalization layers that keep intermediate layer values centered and scaled so deep networks train faster and more reliably. `BatchNorm2d` normalizes across a batch for each image channel; `LayerNorm` normalizes across features for each token.
- **BLAS (Basic Linear Algebra Subprograms) / OpenBLAS / oneDNN:** Low-level C/assembly math libraries that speed up matrix multiplications on CPUs. NumPy bundles `scipy-openblas`; PyTorch uses Intel `oneDNN`/`MKL`. Choosing the right CPU thread count matters heavily on modern hybrid P-core/E-core laptops.

---

## 2. Headline Results (Measured on Local CPU)

Hardware: **Intel Core Ultra 5 225H (14 hybrid cores: P/E/LP-E), Windows, Python 3.14.3, NumPy 2.4.2 (`scipy-openblas`), PyTorch 2.10.0+cpu.**

| Model / Task | Params | Target | Avalanche Test Acc | PyTorch Test Acc | Avalanche Avg Epoch | PyTorch Avg Epoch | Time Ratio |
|---|---:|---|---:|---:|---:|---:|---:|
| **MNIST MLP** *(784→256→128→10, 12 ep)* | `235,146` | >= 97% (pass) | **98.00%** (`loss=0.0735`) | `97.88%` (`loss=0.0854`) | `1.744s` | `1.247s` | **1.40x** |
| **Fashion-MNIST CNN** *(2xConv+BN+Pool→FC, 8 ep)* | `207,018` | >= 90% (pass) | **91.31%** (`loss=0.2522`) | `91.16%` (`loss=0.2575`) | `70.531s` *(min `51.592s`)* | `16.614s` | **4.25x** |
| **MNIST Mini-ViT** *(16x7x7 tokens, D=64, H=4, L=2, 10 ep)* | `71,946` | Extended | **97.03%** *(best-val: **97.19%**)* | `96.22%` *(best-val: `97.07%`)* | `19.644s` | `4.269s` | **4.60x** |

**Microbenchmark Highlights:**
- **`im2col` Conv2D vs. Naive 6-Loop Python:** **`0.18 ms`** vs. **`78.32 ms`** (**`426.5x` faster**) — practically tied with PyTorch's `0.17 ms` forward pass.
- **Zero-Alloc In-Place `Adam.step()` (235k params):** **`0.39 ms`** vs. PyTorch's **`0.43 ms`** (**`0.91x` — 9% faster than PyTorch**).
- **PyTorch Verification Suite:** **`91/91` tests passing** in `8.86s` (`float64`, `rtol=1e-6/1e-7`, `atol=1e-8/1e-9`), plus an automated AST check verifying zero non-NumPy imports inside `avalanche/`.

---

## 3. Architecture & Data Flow

```mermaid
flowchart TD
    subgraph User["Training & Benchmark Scripts (experiments/)"]
        DL["DataLoader<br/>(MNIST / Fashion-MNIST / Patchify)"]
        TR["Training Loop<br/>(zero_grad → forward → loss → backward → step)"]
    end

    subgraph Lib["Core Library — Strictly NumPy Only (avalanche/)"]
        T["tensor.py<br/>Tensor · no_grad · _unbroadcast · _accumulate_grad<br/>Iterative Post-Order DFS · retain_graph=False"]
        F["functional.py<br/>linear · relu · softmax · log_softmax · cross_entropy<br/>im2col / col2im · conv2d · max_pool2d · batch_norm2d · layer_norm"]
        NN["nn.py<br/>Parameter · Module · Sequential · Linear · ReLU · Softmax<br/>Conv2D · MaxPool2D · BatchNorm2d · Flatten<br/>LayerNorm · MultiHeadSelfAttention · TransformerEncoderBlock"]
        OPT["optim.py<br/>Optimizer · SGD (momentum + L2) · Adam (in-place zero-alloc)"]
    end

    subgraph Verify["Verification & Outputs"]
        PT["tests/ (91 pytest checks vs PyTorch float64)"]
        RES["results/ (PNG curves & JSON metrics)"]
    end

    DL --> TR
    TR --> NN
    NN --> F
    F --> T
    TR --> OPT
    OPT --> T
    Lib -.verified by.-> PT
    TR --> RES
```

**What happens on every mini-batch training step:**
1. **Forward Pass:** A batch of images `xb` is wrapped in `Tensor(xb, requires_grad=False)`. Each layer runs vectorized NumPy math and (if gradients are enabled) returns a new `Tensor` linking to its parent inputs (`_prev`) and a tiny `_backward()` function.
2. **Loss:** `CrossEntropyLoss` compares the predicted class scores to the true labels and outputs one scalar error number.
3. **Backward Pass:** `loss.backward()` sorts the graph with an **iterative post-order DFS**, sets `loss.grad = 1`, walks backwards calling every `_backward()`, unbroadcasts and adds (`+=`) gradients into parent `.grad` arrays, then **breaks closure reference cycles** and **drops intermediate gradients** to free memory immediately.
4. **Parameter Update:** `Adam.step()` or `SGD.step()` updates every weight array in-place using pre-allocated scratch buffers.
5. **Evaluation:** Validation and test loops run inside `with avalanche.no_grad():`, which skips building the graph entirely so inference uses minimal memory and runs faster.

---

## 4. Core Theory & Math

### Reverse-Mode Autograd Engine
**File:** `avalanche/tensor.py`

- **Why Reverse-Mode?** A neural network maps many parameters ($P \gg 1$) to **one** scalar loss $L$. Forward-mode autodiff would need $P$ separate passes to compute every derivative. Reverse-mode starts at $L$ and computes $\frac{\partial L}{\partial \theta}$ for **every** parameter in just **1 forward pass + 1 backward pass**.
- **Chain Rule & Gradient Accumulation:** If a tensor feeds into multiple places (for example, `x * x` or a residual skip connection `x + f(x)`), its total gradient is the **sum** of the gradients coming back from every branch. Avalanche always uses `+=` (never `=`). On the first write to `tensor.grad`, it copies the array (`copy=True`) so future `+=` updates never accidentally mutate a shared NumPy view.
- **Reversing NumPy Broadcasting (`_unbroadcast`):** When NumPy adds a bias of shape `(128,)` to a batch of shape `(64, 128)`, the same bias value is effectively copied 64 times. Copying in the forward pass means **summing** in the backward pass:
  1. Sum out any extra leading dimensions added during broadcasting (`while grad.ndim > len(target_shape)`).
  2. Sum out any axis that was stretched from size `1` (`keepdims=True`).
- **Iterative Topological Sort:** Walking backwards in an arbitrary order could propagate gradients out of a node *before* all of its children have finished contributing. An explicit stack runs post-order Depth-First Search (DFS) so every node is visited only after all downstream nodes—avoiding Python's ~1000-frame recursion limit (tested up to 1,500 chained ops).
- **Vector-Jacobian Products (VJPs) for Key Ops:**
  - Matrix multiplication $Y = XW$: $\bar{X} \mathrel{+}= \bar{Y}W^\top$ and $\bar{W} \mathrel{+}= X^\top\bar{Y}$ (generalized with `np.swapaxes(..., -1, -2)` so 3-D and 4-D batched attention works seamlessly).
  - Elementwise multiply $Z = X \odot Y$: $\bar{X} \mathrel{+}= \bar{Z} \odot Y$ and $\bar{Y} \mathrel{+}= \bar{Z} \odot X$.
  - Power $Y = X^p$: only computes $\ln(X)$ if the exponent tracks gradients, so negative inputs raised to constant powers (like `x ** 2`) never produce `NaN`.
  - Transpose: stores `np.argsort(perm)` so non-self-inverse 4-D permutations like `(0, 2, 3, 1)` reverse cleanly to `(0, 3, 1, 2)`.
- **Skipping Unused Work:** Every backward branch checks `if parent.requires_grad:`. Input image batches on Layer 1 have `requires_grad=False`, so Avalanche never wastes time computing and discarding `grad_X`.
- **Precision Hygiene:** Defaults to `float32` for speed and lower memory usage, while preserving explicit `float64` arrays so tests can check gradients to tight tolerances.

---

### Neural Network Layers, Stability & Optimizers
**Files:** `avalanche/functional.py`, `avalanche/nn.py`, `avalanche/optim.py`

- **Weight Initialization (Keeping Signal Scale Healthy):** If initial weights are too big, numbers explode; too small, they shrink to zero. For a weighted sum of $n_{\text{in}}$ inputs, preserving variance gives:
  - **Xavier / Glorot:** $\sigma = \sqrt{\frac{2}{n_{\text{in}} + n_{\text{out}}}}$ (balanced for forward and backward flow; used for attention/output projections).
  - **He / Kaiming:** $\sigma = \sqrt{\frac{2}{n_{\text{in}}}}$ (factor of `2` compensates for `ReLU` zeroing out half of the activations).
- **Why Naive Softmax Breaks (and the Log-Sum-Exp Trick):** Computing $e^z$ directly overflows to `inf` in `float32` once $z > 88.7$, producing `inf / inf = NaN`. Subtracting the row maximum $m = \max_j z_j$ leaves the probabilities mathematically unchanged while capping the largest exponent at $e^0 = 1$:
  $$\log\text{softmax}(z)_i = (z_i - m) - \log \sum_j e^{z_j - m}$$
  Verified against PyTorch even at extreme `+-1000` logits with zero `NaN` or `Inf` values.
- **Fused `CrossEntropyLoss`:** Combining `log_softmax` and negative log-likelihood analytically gives one clean gradient for sample $i$ and class $c$ with true label $y_i$:
  $$\frac{\partial \mathcal{L}}{\partial z_{i,c}} = \frac{1}{N}\big(p_{i,c} - \mathbb{1}[c = y_i]\big)$$
  Wrong classes are pushed down by their probability $p_{i,c}$; the true class is pushed up by $1 - p_{i,y_i}$.
- **Fused `linear(x, W, b)`:** Stores `W` as `(in_features, out_features)` to avoid transposing weights every forward pass, merges matrix multiply and bias into a single autograd node, adds bias in-place, and sums bias gradients directly over batch dimensions.
- **`SGD` with Momentum & Weight Decay:** Smooths noisy mini-batch updates with velocity $v_t = \mu v_{t-1} + (\nabla + \lambda \theta)$ and updates $\theta \leftarrow \theta - \eta v_t$ (matching PyTorch `dampening=0`).
- **Zero-Allocation In-Place `Adam`:** Tracks running averages of gradients ($m_t$) and squared gradients ($v_t$). Since both start at zero, early steps divide by $(1 - \beta_1^t)$ and $(1 - \beta_2^t)$ to remove zero-bias. Avalanche folds those corrections into two scalars:
  $$\text{step\_size} = \frac{\eta}{1 - \beta_1^t}, \qquad \text{inv\_sqrt\_bc2} = \frac{1}{\sqrt{1 - \beta_2^t}}$$
  and performs every update in-place inside two pre-allocated scratch arrays (`_buf1`, `_buf2`). That eliminates temporary memory allocations completely—making `Adam.step()` **9% faster than PyTorch** on 235k parameters.
- **`Module` Design:** Supports recursive `parameters()` and `named_parameters()` (deduplicating tied weights by `id()`), `named_buffers()` for non-trainable state like BatchNorm running stats, `state_dict()` / `load_state_dict()`, `train()` / `eval()` switching, and `Sequential` containers.

---

### MLP on MNIST & Systems Optimization
**Files:** `experiments/data.py`, `experiments/utils.py`, `experiments/train_mnist_mlp.py`

- **Leak-Free Data Split:** The 60,000 official training images are split deterministically into **55,000 train** and **5,000 validation** images, keeping the **10,000 test** images untouched until final scoring. Pixel `mean` (`0.1307`) and `std` (`0.3081`) are computed **only on the training split**.
- **Model:** `784 -> 256 (ReLU) -> 128 (ReLU) -> 10` (`235,146` parameters), He initialization, `Adam(lr=1e-3, weight_decay=1e-4)`, `batch_size=128`, `12 epochs`, matched initial weights and shuffle seeds against PyTorch.
- **Measured Optimization Impact (Before vs. After):**

| Metric | Avalanche (Initial) | Avalanche (Optimized) | PyTorch CPU (Run 2) |
|---|---:|---:|---:|
| **Avg Epoch Time** | `10.142s` | **`1.744s`** *(5.82x faster)* | `1.247s` |
| **Total 12-Epoch Time** | `121.70s` | **`20.93s`** | `14.96s` |
| **Time Ratio vs. PyTorch** | `4.00x` *(+300%)* | **`1.40x`** *(+40%)* | `1.00x` |
| **Final Test Accuracy** | `97.58%` | **`98.00%`** (`loss=0.0735`) | `97.88%` (`loss=0.0854`) |
| **Best-Val Test Accuracy** | *(not tracked)* | **`98.00%`** (ep 12) | `98.14%` (ep 8) |

Optimizations applied: `requires_grad` backward guards, fused `linear`, zero-alloc in-place `Adam`/`SGD`, and pinning `OPENBLAS_NUM_THREADS=4`. *(Note: PyTorch's own epoch time also shifted from `2.533s` to `1.247s` between runs due to lighter background CPU load, so the fairest comparison is the ratio vs. PyTorch: overhead dropped from `+300%` to `+40%`.)*

---

### Vectorized CNN (`im2col` / `col2im`) on Fashion-MNIST
**Files:** `avalanche/functional.py`, `avalanche/nn.py`, `experiments/train_fashion_cnn.py`

- **Turning Convolution Into Matrix Multiplication:** A naive 6-loop Python convolution takes **`78.32 ms`** on just `8 x 3 x 14 x 14`. Using NumPy's zero-copy `sliding_window_view`, `im2col` reshapes patches into $X_{\text{col}} \in \mathbb{R}^{(NH_{\text{out}}W_{\text{out}}) \times (C_{\text{in}}K_hK_w)}$ and filters into $W_{\text{col}} \in \mathbb{R}^{C_{\text{out}} \times (C_{\text{in}}K_hK_w)}$, turning the entire forward pass into one BLAS call: $Y_{2D} = X_{\text{col}} W_{\text{col}}^\top + b$ — **`0.18 ms`** (**`426.5x` faster**, matching PyTorch's `0.17 ms`).
- **Fast `col2im` Backward Pass:** Weight gradients ($\bar{Y}_{2D}^\top X_{\text{col}}$) and patch gradients ($\bar{Y}_{2D} W_{\text{col}}$) are each a single matrix multiply. Instead of calling slow unbuffered `np.add.at` to scatter overlapping patches back into image space, `col2im` loops only over the tiny kernel offsets (`3x3 = 9` iterations) using fast strided slices:
  `dx_pad[:, :, i:i_end:sh, j:j_end:sw] += cols_6d[:, :, :, :, i, j]`
- **`MaxPool2D`:** Uses a direct reshape fast-path when windows do not overlap and divide height/width evenly (`k=2, s=2, p=0`), plus a general `-inf`-padded sliding-window path for arbitrary strides/padding. During backprop, gradients route strictly to each window's winning `argmax` pixel.
- **`BatchNorm2d`:** In-place optimized. Uses biased batch variance during training while tracking unbiased exponential moving `running_mean` and `running_var` buffers (saved in `state_dict()`), matching PyTorch's convention.
- **Model (`207,018` parameters):**
  `Conv2D(1->16, 3x3, p=1) -> BN(16) -> ReLU -> MaxPool2D(2) -> Conv2D(16->32, 3x3, p=1) -> BN(32) -> ReLU -> MaxPool2D(2) -> Flatten -> Linear(1568->128) -> ReLU -> Linear(128->10)`
- **Measured Results (8 epochs, matched 4 threads: `OPENBLAS_NUM_THREADS=4`, `torch_threads=4`):**
  - **Avalanche:** final test **`91.31%`** (`loss=0.2522`), best-val `91.62%` (ep 7 -> `90.76%` test), avg epoch `70.531s` (min `51.592s` on ep 4).
  - **PyTorch CPU:** final test **`91.16%`** (`loss=0.2575`), best-val `91.84%` (ep 7 -> `91.20%` test), avg epoch `16.614s`.
  - Training loss matched PyTorch to 3 decimal places across all 8 epochs (Ep 1: `0.4464` vs. `0.4467`, Ep 4: `0.2257` vs. `0.2262`, Ep 8: `0.1572` vs. `0.1580`), crossing 90% validation accuracy by **Epoch 2** (`90.16%`).

---

### Multi-Head Self-Attention & Mini-ViT
**Files:** `avalanche/functional.py`, `avalanche/nn.py`, `experiments/train_mnist_vit.py`

- **`LayerNorm`:** Normalizes each token across its embedding dimension (`axis=-1`) with learnable scale/shift and exact analytical backward pass.
- **`MultiHeadSelfAttention`:** Built entirely from Avalanche autograd ops—projects inputs to Query (`Q`), Key (`K`), and Value (`V`), splits into `H` heads of shape `(B, H, T, d_k)`, computes scaled dot-product attention $\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$ (with an optional upper-triangular causal mask $M$), merges heads back, and runs a final output projection.
- **`TransformerEncoderBlock`:** Uses the Pre-LayerNorm layout with residual skip connections:
  `x = x + attn(ln1(x))` followed by `x = x + mlp(ln2(x))`.
- **MNIST Mini-ViT (`71,946` parameters — 3.3x smaller than the MLP):** Splits each `28x28` image into 16 non-overlapping `7x7` patches (49 pixels per patch), projects to dim `64`, adds learnable positional embeddings `(1, 16, 64)`, runs 2 Transformer blocks (`H=4`, MLP hidden `128`), applies `LayerNorm`, averages across the 16 tokens, and classifies into 10 digits.
- **Measured Results (10 epochs, `Adam lr=2e-3`, matched 4 threads):**
  - **Avalanche:** final test **`97.03%`** (`loss=0.0902`), best-val `96.84%` (ep 9 -> **`97.19%` test**), avg epoch `19.644s` (steady state `~16.4s/ep`).
  - **PyTorch CPU:** final test **`96.22%`** (`loss=0.1144`), best-val `97.32%` (ep 7 -> `97.07%` test), avg epoch `4.269s`.

---

### Speed Race & CPU Performance Analysis
**File:** `experiments/speed_race.py` -> `results/speed_race.json`, `results/speed_race_chart.png`

**1. Conv2D Vectorization Race (forward, `8x3x14x14`, `k=3, p=1`):**

| Implementation | Time (ms) | Speedup vs. Naive |
|---|---:|---:|
| Naive 6-Loop Python | `78.32 ms` | `1.0x` |
| **Avalanche `im2col`** | **`0.18 ms`** | **`426.5x`** |
| PyTorch `Conv2d` | `0.17 ms` | `453.2x` |

**2. Op-by-Op Forward + Backward Latency (matched 4 threads):**

| Operation | Avalanche (ms) | PyTorch (ms) | Ratio (Av / PT) |
|---|---:|---:|---:|
| **`Adam.step()` (235k params)** | **`0.39 ms`** | `0.43 ms` | **`0.91x` (faster)** |
| `Linear (128, 784->256)` | `0.70 ms` | `0.53 ms` | `1.34x` |
| `MHSA (128, 16, 64, H=4)` | `8.10 ms` | `1.80 ms` | `4.49x` |
| `MaxPool2D (128, 16, 28x28)` | `24.91 ms` | `3.54 ms` | `7.03x` |
| `Conv2D (128, 16->32, 14x14)` | `27.59 ms` | `2.82 ms` | `9.77x` |

**3. Hybrid-CPU Thread Sweep (Core Ultra 5 225H, 100 MNIST MLP steps):**

| Threads | Avalanche (OpenBLAS) | PyTorch (oneDNN/MKL) | Ratio |
|---:|---:|---:|---:|
| `1` | `2.77 ms/step` | `2.27 ms/step` | `1.22x` |
| `2` | **`2.54 ms/step`** | `1.42 ms/step` | `1.79x` |
| `4` | `2.95 ms/step` | **`1.15 ms/step`** | `2.56x` |
| `8` | `3.88 ms/step` | `1.39 ms/step` | `2.79x` |
| `14` | `3.85 ms/step` | `2.11 ms/step` | `1.82x` |

**Why PyTorch Still Leads on Heavy 4-D Ops:**
- **Cross-op register fusion:** NumPy executes one array operation at a time, writing intermediate results back to CPU cache between steps. On heavy 4-D `Conv2D` backward and `MaxPool2D`, `col2im`, transposes, and reshapes add extra memory traffic.
- **Intel oneDNN/MKL vs. `scipy-openblas`:** PyTorch uses direct fused SIMD/Winograd convolution kernels and schedules hybrid P-core/E-core threads more smoothly than OpenBLAS.

---

## 5. Engineering Bugs Caught & Fixed

1. **Closure Reference-Cycle Memory Leak (`retain_graph=False`):**
   - *Symptom:* The first Fashion-MNIST CNN run crashed with `ArrayMemoryError: Unable to allocate 6.12 MiB`.
   - *Root Cause:* Every op's `_backward` closure captured `out` (to read `out.grad`), forming `out -> _backward -> out` reference cycles that kept old CNN activations and `im2col` matrices alive across batches until cyclic garbage collection ran.
   - *Fix:* In `Tensor.backward(retain_graph=False)` (`avalanche/tensor.py`), break cycles (`node._backward = _empty`, `node._prev = ()`) and clear non-leaf `node.grad = None` right after each node runs—matching PyTorch's default behavior.
   - *Result:* Live RAM dropped to **`0.8 MB`** (**`84.6 MB` peak** over 25 full CNN batches).

2. **Hybrid-Core Thread Contention (Even in PyTorch):**
   - *Symptom:* Default 14-thread PyTorch CNN ran at `110.73 ms/batch` (~`47.6s/epoch`) on the 14-core hybrid Intel Core Ultra 5 225H.
   - *Root Cause:* Asymmetric P-cores, E-cores, and LP-E cores stall waiting at OpenMP/BLAS barriers when all 14 threads synchronize on medium-sized matrices.
   - *Fix:* Pinning **`4` threads** sped PyTorch CNN up by **5.8x** (`110.73 -> 19.03 ms/batch`) and sped Avalanche's MLP up massively as well, producing a fair benchmark.

---

## 6. Project Structure

```text
Project-Avalanche/
├── avalanche/                 # Core NumPy-only deep learning library
│   ├── __init__.py            # Public exports (Tensor, no_grad, functional, nn, optim)
│   ├── tensor.py              # Autograd Tensor, no_grad, _unbroadcast, retain_graph=False
│   ├── functional.py          # linear, relu, softmax, log_softmax, cross_entropy,
│   │                          # im2col/col2im, conv2d, max_pool2d, batch_norm2d, layer_norm
│   ├── nn.py                  # Module, Parameter, Sequential, Linear, ReLU, Softmax,
│   │                          # CrossEntropyLoss, Conv2D, MaxPool2D, BatchNorm2d, Flatten,
│   │                          # LayerNorm, MultiHeadSelfAttention, TransformerEncoderBlock
│   └── optim.py               # Optimizer, SGD (momentum + L2), zero-alloc in-place Adam
├── experiments/               # Dataset loader, training loops & PyTorch benchmarks
│   ├── data.py                # IDX downloader (MNIST & Fashion-MNIST) + DataLoader
│   ├── utils.py               # Evaluation helpers & matplotlib curve plotting
│   ├── train_mnist_mlp.py     # MNIST MLP vs PyTorch
│   ├── train_fashion_cnn.py   # Fashion-MNIST CNN vs PyTorch
│   ├── train_mnist_vit.py     # MNIST Mini-ViT vs PyTorch
│   └── speed_race.py          # Conv2D race, op-by-op latencies & thread sweep
├── tests/                     # 91 PyTorch-verified pytest tests
│   ├── test_autograd.py       # 38 tests (ops, broadcasting, deep graph, NumPy-only AST)
│   ├── test_nn_and_optim.py   # 29 tests (ReLU, +-1000 softmax/CE, Linear, init, SGD/Adam)
│   ├── test_mnist_pipeline.py # 4 tests (DataLoader, eval mode, synthetic convergence)
│   ├── test_cnn.py            # 14 tests (Conv2D, 6-loop ref, MaxPool2D, BN2d, CNN Adam)
│   └── test_attention.py      # 6 tests (LayerNorm, causal/non-causal MHSA, Transformer)
├── results/                   # Saved training curves (.png) & measured metrics (.json)
│   ├── mnist_mlp_curves.png
│   ├── mnist_mlp_benchmark.json
│   ├── fashion_cnn_curves.png
│   ├── fashion_cnn_benchmark.json
│   ├── mnist_vit_curves.png
│   ├── mnist_vit_benchmark.json
│   ├── speed_race_chart.png
│   └── speed_race.json
├── pyproject.toml             # Package metadata & pytest configuration
├── .gitignore                 # Ignores .venv, caches, raw datasets & binary weights
└── README.md
```

---

## 7. Quickstart & Developing With Avalanche

### Clone & Install

**Windows (PowerShell):**
```powershell
git clone https://github.com/Arham-1003/Project-Avalanche.git
cd Project-Avalanche
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**Linux / macOS (Bash):**
```bash
git clone https://github.com/Arham-1003/Project-Avalanche.git
cd Project-Avalanche
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*(If you only want the NumPy-only library without `pytest`, `matplotlib`, or `torch`, run `pip install -e .` instead.)*

### Run the Test Suite

```bash
pytest -v
```

### Reproduce All Training Runs & Benchmarks

Datasets download automatically into `data/` on first run. Pin BLAS threads to `4` for best speed on modern hybrid CPUs:

**Windows (PowerShell):**
```powershell
$env:OPENBLAS_NUM_THREADS='4'
python experiments/train_mnist_mlp.py --epochs 12 --batch-size 128
python experiments/train_fashion_cnn.py --epochs 8 --batch-size 128 --torch-threads 4
python experiments/train_mnist_vit.py --epochs 10 --batch-size 128 --torch-threads 4
python experiments/speed_race.py
```

**Linux / macOS (Bash):**
```bash
export OPENBLAS_NUM_THREADS=4
python experiments/train_mnist_mlp.py --epochs 12 --batch-size 128
python experiments/train_fashion_cnn.py --epochs 8 --batch-size 128 --torch-threads 4
python experiments/train_mnist_vit.py --epochs 10 --batch-size 128 --torch-threads 4
python experiments/speed_race.py
```

### Build Your Own Model

```python
import numpy as np
import avalanche as av
from avalanche import Tensor, nn, optim

# Dummy batch: 32 samples, 16 input features, 3 classes
rng = np.random.default_rng(0)
x = Tensor(rng.normal(size=(32, 16)).astype(np.float32))
y = rng.integers(0, 3, size=(32,), dtype=np.int64)

model = nn.Sequential(
    nn.Linear(16, 32, init="kaiming", rng=rng),
    nn.ReLU(),
    nn.Linear(32, 3, init="xavier", rng=rng),
)
loss_fn = nn.CrossEntropyLoss()
opt = optim.Adam(model.parameters(), lr=1e-2)

for step in range(5):
    opt.zero_grad()
    logits = model(x)
    loss = loss_fn(logits, y)
    loss.backward()
    opt.step()
    print(f"step {step + 1}: loss={loss.item():.4f}")

# Inference without building a computation graph
model.eval()
with av.no_grad():
    preds = np.argmax(model(x).data, axis=1)
```

---

## 8. Training Curves & Benchmark Charts

| MNIST MLP | Fashion-MNIST CNN |
|---|---|
| ![MNIST MLP Curves](results/mnist_mlp_curves.png) | ![Fashion-MNIST CNN Curves](results/fashion_cnn_curves.png) |

| MNIST Mini-ViT | Structured Speed Race |
|---|---|
| ![MNIST Mini-ViT Curves](results/mnist_vit_curves.png) | ![Speed Race Chart](results/speed_race_chart.png) |
