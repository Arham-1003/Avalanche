"""PyTorch-verified tests for Checkpoint 4 CNN layers (im2col/col2im, Conv2D, MaxPool2D, BatchNorm2d)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as tnn

from avalanche import Tensor, functional as F, nn, optim


def _rng(seed: int = 7) -> np.random.Generator:
    return np.random.default_rng(seed)


# ----------------------------------------------------------------------
# 1. Conv2D vs PyTorch (symmetric, strided, 1x1, 5x5, asymmetric, bias/no-bias)
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "kernel,stride,padding,h,w,bias",
    [
        (3, 1, 1, 8, 8, True),
        (3, 2, 1, 9, 9, True),
        (1, 1, 0, 7, 6, False),
        (5, 1, 2, 8, 8, True),
        ((3, 2), (1, 2), (1, 0), 7, 8, True),
    ],
)
def test_conv2d_vs_pytorch(kernel, stride, padding, h, w, bias):
    rng = _rng(10)
    k_h, k_w = (kernel, kernel) if isinstance(kernel, int) else kernel
    x_np = rng.normal(size=(3, 4, h, w)).astype(np.float64)
    w_np = rng.normal(scale=0.3, size=(5, 4, k_h, k_w)).astype(np.float64)
    b_np = rng.normal(scale=0.1, size=(5,)).astype(np.float64)

    conv_av = nn.Conv2D(4, 5, kernel_size=kernel, stride=stride, padding=padding, bias=bias, dtype=np.float64)
    conv_av.weight.data = w_np.copy()
    if bias:
        conv_av.bias.data = b_np.copy()

    conv_th = tnn.Conv2d(4, 5, kernel_size=kernel, stride=stride, padding=padding, bias=bias, dtype=torch.float64)
    with torch.no_grad():
        conv_th.weight.copy_(torch.tensor(w_np))
        if bias:
            conv_th.bias.copy_(torch.tensor(b_np))

    x_av = Tensor(x_np.copy(), requires_grad=True, dtype=np.float64)
    x_th = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)

    y_av = conv_av(x_av)
    y_th = conv_th(x_th)
    assert y_av.shape == tuple(y_th.shape)
    np.testing.assert_allclose(y_av.data, y_th.detach().numpy(), rtol=1e-7, atol=1e-9)

    up = rng.normal(size=y_av.shape).astype(np.float64)
    y_av.backward(up)
    y_th.backward(torch.tensor(up))

    np.testing.assert_allclose(x_av.grad, x_th.grad.numpy(), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(conv_av.weight.grad, conv_th.weight.grad.numpy(), rtol=1e-7, atol=1e-9)
    if bias:
        np.testing.assert_allclose(conv_av.bias.grad, conv_th.bias.grad.numpy(), rtol=1e-7, atol=1e-9)


def test_conv2d_frozen_input_skips_grad_x():
    rng = _rng(11)
    x_np = rng.normal(size=(4, 1, 10, 10)).astype(np.float64)
    w_np = rng.normal(scale=0.3, size=(3, 1, 3, 3)).astype(np.float64)
    b_np = rng.normal(scale=0.1, size=(3,)).astype(np.float64)

    conv_av = nn.Conv2D(1, 3, 3, padding=1, dtype=np.float64)
    conv_av.weight.data = w_np.copy()
    conv_av.bias.data = b_np.copy()

    conv_th = tnn.Conv2d(1, 3, 3, padding=1, dtype=torch.float64)
    with torch.no_grad():
        conv_th.weight.copy_(torch.tensor(w_np))
        conv_th.bias.copy_(torch.tensor(b_np))

    x_av = Tensor(x_np.copy(), requires_grad=False, dtype=np.float64)
    y_av = conv_av(x_av)
    y_th = conv_th(torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=False))

    up = rng.normal(size=y_av.shape).astype(np.float64)
    y_av.backward(up)
    y_th.backward(torch.tensor(up))

    assert x_av.grad is None
    np.testing.assert_allclose(conv_av.weight.grad, conv_th.weight.grad.numpy(), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(conv_av.bias.grad, conv_th.bias.grad.numpy(), rtol=1e-7, atol=1e-9)


def test_im2col_matches_naive_six_loop():
    rng = _rng(12)
    x = rng.normal(size=(2, 3, 6, 6)).astype(np.float64)
    w = rng.normal(scale=0.5, size=(4, 3, 3, 3)).astype(np.float64)
    b = rng.normal(scale=0.2, size=(4,)).astype(np.float64)
    stride, pad = 1, 1

    # Naive reference convolution with 6 loops
    n, c_in, h, ww = x.shape
    c_out, _, kh, kw = w.shape
    h_out = h + 2 * pad - kh + 1
    w_out = ww + 2 * pad - kw + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    ref = np.zeros((n, c_out, h_out, w_out), dtype=np.float64)
    for ni in range(n):
        for co in range(c_out):
            for hi in range(h_out):
                for wi in range(w_out):
                    acc = b[co]
                    for ci in range(c_in):
                        for ki in range(kh):
                            for kj in range(kw):
                                acc += x_pad[ni, ci, hi * stride + ki, wi * stride + kj] * w[co, ci, ki, kj]
                    ref[ni, co, hi, wi] = acc

    y_av = F.conv2d(Tensor(x, dtype=np.float64), Tensor(w, dtype=np.float64), Tensor(b, dtype=np.float64), stride=stride, padding=pad)
    np.testing.assert_allclose(y_av.data, ref, rtol=1e-12, atol=1e-12)


# ----------------------------------------------------------------------
# 2. MaxPool2D vs PyTorch (fast path, overlapping, non-divisible, asymmetric)
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "kernel,stride,padding,h,w",
    [
        (2, 2, 0, 8, 8),               # fast path
        (3, 2, 1, 7, 7),               # overlapping + padding
        (2, 2, 0, 7, 7),               # non-divisible dims
        ((2, 3), (2, 1), (0, 1), 6, 7),  # asymmetric
    ],
)
def test_max_pool2d_vs_pytorch(kernel, stride, padding, h, w):
    rng = _rng(20)
    # Add distinct tiny offsets to avoid ambiguous tie-breaking across libraries.
    x_np = rng.normal(size=(3, 4, h, w)).astype(np.float64)
    pool_av = nn.MaxPool2D(kernel_size=kernel, stride=stride, padding=padding)
    pool_th = tnn.MaxPool2d(kernel_size=kernel, stride=stride, padding=padding)

    x_av = Tensor(x_np.copy(), requires_grad=True, dtype=np.float64)
    x_th = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)

    y_av = pool_av(x_av)
    y_th = pool_th(x_th)
    assert y_av.shape == tuple(y_th.shape)
    np.testing.assert_allclose(y_av.data, y_th.detach().numpy(), rtol=1e-12, atol=1e-12)

    up = rng.normal(size=y_av.shape).astype(np.float64)
    y_av.backward(up)
    y_th.backward(torch.tensor(up))
    np.testing.assert_allclose(x_av.grad, x_th.grad.numpy(), rtol=1e-12, atol=1e-12)


# ----------------------------------------------------------------------
# 3. BatchNorm2d (train, eval, running stats, state_dict round-trip)
# ----------------------------------------------------------------------
def test_batch_norm2d_vs_pytorch():
    rng = _rng(30)
    x_np = rng.normal(loc=1.5, scale=2.0, size=(5, 4, 6, 6)).astype(np.float64)
    g_np = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float64)
    b_np = rng.normal(scale=0.3, size=(4,)).astype(np.float64)
    up_np = rng.normal(size=x_np.shape).astype(np.float64)

    bn_av = nn.BatchNorm2d(4, eps=1e-5, momentum=0.1, dtype=np.float64)
    bn_av.weight.data = g_np.copy()
    bn_av.bias.data = b_np.copy()

    bn_th = tnn.BatchNorm2d(4, eps=1e-5, momentum=0.1, dtype=torch.float64)
    with torch.no_grad():
        bn_th.weight.copy_(torch.tensor(g_np))
        bn_th.bias.copy_(torch.tensor(b_np))

    # Training mode (2 consecutive batches check running stats accumulation)
    for _ in range(2):
        batch = rng.normal(loc=-0.5, scale=1.7, size=(5, 4, 6, 6)).astype(np.float64)
        x_av = Tensor(batch.copy(), requires_grad=True, dtype=np.float64)
        x_th = torch.tensor(batch.copy(), dtype=torch.float64, requires_grad=True)

        y_av = bn_av(x_av)
        y_th = bn_th(x_th)
        np.testing.assert_allclose(y_av.data, y_th.detach().numpy(), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(bn_av.running_mean, bn_th.running_mean.numpy(), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(bn_av.running_var, bn_th.running_var.numpy(), rtol=1e-7, atol=1e-9)

        bn_av.zero_grad()
        bn_th.zero_grad()
        y_av.backward(up_np)
        y_th.backward(torch.tensor(up_np))

        np.testing.assert_allclose(x_av.grad, x_th.grad.numpy(), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(bn_av.weight.grad, bn_th.weight.grad.numpy(), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(bn_av.bias.grad, bn_th.bias.grad.numpy(), rtol=1e-7, atol=1e-9)

    # Eval mode
    bn_av.eval()
    bn_th.eval()
    x_av = Tensor(x_np.copy(), requires_grad=True, dtype=np.float64)
    x_th = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)
    y_av = bn_av(x_av)
    y_th = bn_th(x_th)
    np.testing.assert_allclose(y_av.data, y_th.detach().numpy(), rtol=1e-7, atol=1e-9)
    bn_av.zero_grad()
    bn_th.zero_grad()
    y_av.backward(up_np)
    y_th.backward(torch.tensor(up_np))
    np.testing.assert_allclose(x_av.grad, x_th.grad.numpy(), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(bn_av.weight.grad, bn_th.weight.grad.numpy(), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(bn_av.bias.grad, bn_th.bias.grad.numpy(), rtol=1e-7, atol=1e-9)

    # state_dict round-trip includes buffers
    snap = bn_av.state_dict()
    assert "running_mean" in snap and "running_var" in snap
    bn_copy = nn.BatchNorm2d(4, dtype=np.float64)
    bn_copy.load_state_dict(snap)
    np.testing.assert_array_equal(bn_copy.running_mean, bn_av.running_mean)
    np.testing.assert_array_equal(bn_copy.running_var, bn_av.running_var)


# ----------------------------------------------------------------------
# 4. Flatten & End-to-End CNN 3-step Adam trajectory vs PyTorch
# ----------------------------------------------------------------------
def test_flatten_forward_backward():
    rng = _rng(40)
    x_np = rng.normal(size=(3, 4, 5, 2)).astype(np.float64)
    up_np = rng.normal(size=(3, 40)).astype(np.float64)
    x_av = Tensor(x_np, requires_grad=True, dtype=np.float64)
    y_av = nn.Flatten()(x_av)
    assert y_av.shape == (3, 40)
    y_av.backward(up_np)
    np.testing.assert_array_equal(x_av.grad, up_np.reshape(x_np.shape))


def test_full_cnn_adam_trajectory_vs_pytorch():
    rng = _rng(50)

    av_model = nn.Sequential(
        nn.Conv2D(1, 4, 3, padding=1, dtype=np.float64, rng=rng),
        nn.BatchNorm2d(4, dtype=np.float64),
        nn.ReLU(),
        nn.MaxPool2D(2),
        nn.Conv2D(4, 6, 3, padding=1, dtype=np.float64, rng=rng),
        nn.BatchNorm2d(6, dtype=np.float64),
        nn.ReLU(),
        nn.MaxPool2D(2),
        nn.Flatten(),
        nn.Linear(6 * 4 * 4, 5, dtype=np.float64, rng=rng),
    )

    pt_model = tnn.Sequential(
        tnn.Conv2d(1, 4, 3, padding=1, dtype=torch.float64),
        tnn.BatchNorm2d(4, dtype=torch.float64),
        tnn.ReLU(),
        tnn.MaxPool2d(2),
        tnn.Conv2d(4, 6, 3, padding=1, dtype=torch.float64),
        tnn.BatchNorm2d(6, dtype=torch.float64),
        tnn.ReLU(),
        tnn.MaxPool2d(2),
        tnn.Flatten(),
        tnn.Linear(6 * 4 * 4, 5, dtype=torch.float64),
    )

    with torch.no_grad():
        for idx in (0, 4):
            pt_model[idx].weight.copy_(torch.tensor(av_model[idx].weight.data))
            pt_model[idx].bias.copy_(torch.tensor(av_model[idx].bias.data))
        pt_model[9].weight.copy_(torch.tensor(av_model[9].weight.data.T))
        pt_model[9].bias.copy_(torch.tensor(av_model[9].bias.data))

    opt_av = optim.Adam(av_model.parameters(), lr=1e-2, weight_decay=1e-4)
    opt_pt = torch.optim.Adam(pt_model.parameters(), lr=1e-2, weight_decay=1e-4)
    crit_av = nn.CrossEntropyLoss()
    crit_pt = tnn.CrossEntropyLoss()

    for _ in range(3):
        x_np = rng.normal(size=(6, 1, 16, 16)).astype(np.float64)
        y_np = rng.integers(0, 5, size=(6,)).astype(np.int64)

        opt_av.zero_grad()
        loss_av = crit_av(av_model(Tensor(x_np, dtype=np.float64)), y_np)
        loss_av.backward()
        opt_av.step()

        opt_pt.zero_grad()
        loss_pt = crit_pt(pt_model(torch.tensor(x_np)), torch.tensor(y_np))
        loss_pt.backward()
        opt_pt.step()

        np.testing.assert_allclose(loss_av.item(), loss_pt.item(), rtol=1e-6, atol=1e-8)
        for idx in (0, 4):
            np.testing.assert_allclose(
                av_model[idx].weight.data,
                pt_model[idx].weight.detach().numpy(),
                rtol=1e-6,
                atol=1e-8,
            )
        np.testing.assert_allclose(
            av_model[9].weight.data,
            pt_model[9].weight.detach().numpy().T,
            rtol=1e-6,
            atol=1e-8,
        )
