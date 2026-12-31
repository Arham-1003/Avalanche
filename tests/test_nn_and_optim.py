"""PyTorch-verified tests for Avalanche NN building blocks & optimizers (Checkpoint 2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as tnn
import torch.nn.functional as tF

import avalanche as av
from avalanche import Tensor, functional as F, nn, optim


def _rng(seed: int = 123) -> np.random.Generator:
    return np.random.default_rng(seed)


# ----------------------------------------------------------------------
# 1. ReLU
# ----------------------------------------------------------------------
def test_relu_forward_and_backward():
    rng = _rng(1)
    x_np = rng.uniform(-3.0, 3.0, size=(4, 5)).astype(np.float64)
    x_np[0, 0] = 0.0  # exact zero boundary
    w_np = rng.normal(size=(4, 5)).astype(np.float64)

    x_av = Tensor(x_np.copy(), requires_grad=True, dtype=np.float64)
    y_av = nn.ReLU()(x_av)
    (y_av * w_np).sum().backward()

    x_th = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)
    y_th = tnn.ReLU()(x_th)
    (y_th * torch.tensor(w_np)).sum().backward()

    np.testing.assert_allclose(y_av.data, y_th.detach().numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(x_av.grad, x_th.grad.numpy(), rtol=1e-12, atol=1e-12)


# ----------------------------------------------------------------------
# 2. Softmax & log_softmax (including ±1000 extreme magnitude stability)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("axis", [-1, 0, 1])
@pytest.mark.parametrize("shape", [(4, 6), (2, 3, 5)])
def test_softmax_and_log_softmax_vs_pytorch(axis, shape):
    rng = _rng(2)
    x_np = rng.normal(scale=2.0, size=shape).astype(np.float64)
    w_np = rng.normal(size=shape).astype(np.float64)

    for av_fn, th_fn in [
        (lambda x: F.softmax(x, axis=axis), lambda x: tF.softmax(x, dim=axis)),
        (lambda x: F.log_softmax(x, axis=axis), lambda x: tF.log_softmax(x, dim=axis)),
    ]:
        x_av = Tensor(x_np.copy(), requires_grad=True, dtype=np.float64)
        y_av = av_fn(x_av)
        (y_av * w_np).sum().backward()

        x_th = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)
        y_th = th_fn(x_th)
        (y_th * torch.tensor(w_np)).sum().backward()

        assert np.all(np.isfinite(y_av.data))
        assert np.all(np.isfinite(x_av.grad))
        np.testing.assert_allclose(y_av.data, y_th.detach().numpy(), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(x_av.grad, x_th.grad.numpy(), rtol=1e-7, atol=1e-9)


def test_softmax_and_log_softmax_extreme_logits():
    x_np = np.array(
        [
            [1000.0, 1001.0, 999.0],
            [-1000.0, -999.0, -1001.0],
        ],
        dtype=np.float64,
    )
    w_np = np.array([[0.3, -0.5, 0.2], [1.0, -0.4, 0.7]], dtype=np.float64)

    for av_fn, th_fn in [
        (lambda x: nn.Softmax(axis=-1)(x), lambda x: tF.softmax(x, dim=-1)),
        (lambda x: F.log_softmax(x, axis=-1), lambda x: tF.log_softmax(x, dim=-1)),
    ]:
        x_av = Tensor(x_np.copy(), requires_grad=True, dtype=np.float64)
        y_av = av_fn(x_av)
        (y_av * w_np).sum().backward()

        x_th = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)
        y_th = th_fn(x_th)
        (y_th * torch.tensor(w_np)).sum().backward()

        assert np.all(np.isfinite(y_av.data))
        assert np.all(np.isfinite(x_av.grad))
        np.testing.assert_allclose(y_av.data, y_th.detach().numpy(), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(x_av.grad, x_th.grad.numpy(), rtol=1e-7, atol=1e-9)


# ----------------------------------------------------------------------
# 3. CrossEntropyLoss
# ----------------------------------------------------------------------
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("shift", [0.0, 1000.0, -1000.0])
def test_cross_entropy_vs_pytorch(reduction, shift):
    rng = _rng(3)
    logits_np = rng.normal(scale=1.5, size=(8, 5)).astype(np.float64) + shift
    targets_np = rng.integers(0, 5, size=(8,)).astype(np.int64)

    l_av = Tensor(logits_np.copy(), requires_grad=True, dtype=np.float64)
    loss_av = nn.CrossEntropyLoss(reduction=reduction)(l_av, targets_np)

    l_th = torch.tensor(logits_np.copy(), dtype=torch.float64, requires_grad=True)
    loss_th = tnn.CrossEntropyLoss(reduction=reduction)(l_th, torch.tensor(targets_np))

    assert loss_av.shape == tuple(loss_th.shape)
    assert np.all(np.isfinite(loss_av.data))
    np.testing.assert_allclose(
        loss_av.data, loss_th.detach().numpy(), rtol=1e-7, atol=1e-9
    )

    if reduction == "none":
        up = rng.uniform(0.5, 2.0, size=(8,)).astype(np.float64)
        loss_av.backward(up)
        loss_th.backward(torch.tensor(up))
    else:
        (3.5 * loss_av).backward()
        (3.5 * loss_th).backward()

    assert np.all(np.isfinite(l_av.grad))
    np.testing.assert_allclose(l_av.grad, l_th.grad.numpy(), rtol=1e-7, atol=1e-9)


def test_cross_entropy_validation():
    logits = Tensor(np.zeros((4, 3), dtype=np.float32), requires_grad=True)
    with pytest.raises(ValueError):
        F.cross_entropy(logits, np.array([0, 1], dtype=np.int64))
    with pytest.raises(ValueError):
        F.cross_entropy(logits, np.array([0, 1, 2, 0]), reduction="invalid")
    with pytest.raises(IndexError):
        F.cross_entropy(logits, np.array([0, 1, 3, 0], dtype=np.int64))
    with pytest.raises(ValueError):
        F.cross_entropy(Tensor(np.zeros((2, 3, 4))), np.array([0, 1]))


# ----------------------------------------------------------------------
# 4. Linear & Sequential MLP gradients vs PyTorch
# ----------------------------------------------------------------------
def test_linear_variants_vs_pytorch():
    rng = _rng(4)
    for bias in (True, False):
        for x_shape in ((6, 4), (2, 3, 4)):
            x_np = rng.normal(size=x_shape).astype(np.float64)
            w_np = rng.normal(size=(4, 5)).astype(np.float64)
            b_np = rng.normal(size=(5,)).astype(np.float64)
            up_np = rng.normal(size=x_shape[:-1] + (5,)).astype(np.float64)

            layer_av = nn.Linear(4, 5, bias=bias, dtype=np.float64)
            layer_av.weight.data = w_np.copy()
            if bias:
                layer_av.bias.data = b_np.copy()

            layer_th = tnn.Linear(4, 5, bias=bias, dtype=torch.float64)
            with torch.no_grad():
                layer_th.weight.copy_(torch.tensor(w_np.T))
                if bias:
                    layer_th.bias.copy_(torch.tensor(b_np))

            x_av = Tensor(x_np.copy(), requires_grad=True, dtype=np.float64)
            x_th = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)

            out_av = layer_av(x_av)
            out_th = layer_th(x_th)
            np.testing.assert_allclose(
                out_av.data, out_th.detach().numpy(), rtol=1e-7, atol=1e-9
            )

            out_av.backward(up_np)
            out_th.backward(torch.tensor(up_np))

            np.testing.assert_allclose(x_av.grad, x_th.grad.numpy(), rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(
                layer_av.weight.grad, layer_th.weight.grad.numpy().T, rtol=1e-7, atol=1e-9
            )
            if bias:
                np.testing.assert_allclose(
                    layer_av.bias.grad, layer_th.bias.grad.numpy(), rtol=1e-7, atol=1e-9
                )


def _build_matched_mlp(
    dims: tuple[int, int, int], seed: int = 10
) -> tuple[nn.Sequential, tnn.Sequential]:
    rng = _rng(seed)
    d_in, d_hid, d_out = dims

    w1 = rng.normal(scale=0.3, size=(d_in, d_hid)).astype(np.float64)
    b1 = rng.normal(scale=0.1, size=(d_hid,)).astype(np.float64)
    w2 = rng.normal(scale=0.3, size=(d_hid, d_out)).astype(np.float64)
    b2 = rng.normal(scale=0.1, size=(d_out,)).astype(np.float64)

    fc1_av = nn.Linear(d_in, d_hid, dtype=np.float64)
    fc2_av = nn.Linear(d_hid, d_out, dtype=np.float64)
    fc1_av.weight.data = w1.copy()
    fc1_av.bias.data = b1.copy()
    fc2_av.weight.data = w2.copy()
    fc2_av.bias.data = b2.copy()
    model_av = nn.Sequential(fc1_av, nn.ReLU(), fc2_av)

    fc1_th = tnn.Linear(d_in, d_hid, dtype=torch.float64)
    fc2_th = tnn.Linear(d_hid, d_out, dtype=torch.float64)
    with torch.no_grad():
        fc1_th.weight.copy_(torch.tensor(w1.T))
        fc1_th.bias.copy_(torch.tensor(b1))
        fc2_th.weight.copy_(torch.tensor(w2.T))
        fc2_th.bias.copy_(torch.tensor(b2))
    model_th = tnn.Sequential(fc1_th, tnn.ReLU(), fc2_th)

    return model_av, model_th


def test_sequential_mlp_loss_and_grads_vs_pytorch():
    rng = _rng(5)
    model_av, model_th = _build_matched_mlp((6, 12, 4), seed=5)
    x_np = rng.normal(size=(10, 6)).astype(np.float64)
    y_np = rng.integers(0, 4, size=(10,)).astype(np.int64)

    loss_av = nn.CrossEntropyLoss()(model_av(Tensor(x_np, dtype=np.float64)), y_np)
    loss_th = tnn.CrossEntropyLoss()(model_th(torch.tensor(x_np)), torch.tensor(y_np))

    np.testing.assert_allclose(loss_av.item(), loss_th.item(), rtol=1e-7, atol=1e-9)
    loss_av.backward()
    loss_th.backward()

    np.testing.assert_allclose(
        model_av[0].weight.grad, model_th[0].weight.grad.numpy().T, rtol=1e-7, atol=1e-9
    )
    np.testing.assert_allclose(
        model_av[0].bias.grad, model_th[0].bias.grad.numpy(), rtol=1e-7, atol=1e-9
    )
    np.testing.assert_allclose(
        model_av[2].weight.grad, model_th[2].weight.grad.numpy().T, rtol=1e-7, atol=1e-9
    )
    np.testing.assert_allclose(
        model_av[2].bias.grad, model_th[2].bias.grad.numpy(), rtol=1e-7, atol=1e-9
    )


# ----------------------------------------------------------------------
# 5. Weight initialization variance checks
# ----------------------------------------------------------------------
def test_weight_initialization_variances():
    d_in, d_out = 512, 256
    rng = _rng(99)

    l_he = nn.Linear(d_in, d_out, init="kaiming", rng=rng)
    assert np.isclose(l_he.weight.data.var(), 2.0 / d_in, rtol=0.05)
    np.testing.assert_array_equal(l_he.bias.data, np.zeros(d_out, dtype=np.float32))

    l_xv = nn.Linear(d_in, d_out, init="xavier", rng=rng)
    assert np.isclose(l_xv.weight.data.var(), 2.0 / (d_in + d_out), rtol=0.05)

    l_xu = nn.Linear(d_in, d_out, init="xavier_uniform", rng=rng)
    limit = np.sqrt(6.0 / (d_in + d_out))
    assert np.all(np.abs(l_xu.weight.data) <= limit + 1e-7)
    assert np.isclose(l_xu.weight.data.var(), 2.0 / (d_in + d_out), rtol=0.05)

    with pytest.raises(ValueError):
        nn.Linear(4, 4, init="unknown")


# ----------------------------------------------------------------------
# 6. Module utilities (parameters, dedup, train/eval, zero_grad, state_dict)
# ----------------------------------------------------------------------
def test_module_utilities():
    class TiedNet(nn.Module):
        def __init__(self):
            self.training = True
            self.fc = nn.Linear(4, 4)
            self.alias = self.fc  # shared module / tied weights
            self.block = {"relu": nn.ReLU(), "out": nn.Linear(4, 2)}

        def forward(self, x):
            return self.block["out"](self.block["relu"](self.alias(self.fc(x))))

    net = TiedNet()
    named = net.named_parameters()
    names = [n for n, _ in named]
    assert len(names) == 4  # deduplicated (no duplicate alias.weight / alias.bias)
    assert len(net.parameters()) == 4

    net.eval()
    assert net.training is False
    assert net.fc.training is False
    assert net.block["relu"].training is False
    assert net.block["out"].training is False
    net.train()
    assert net.training is True
    assert net.block["out"].training is True

    # state_dict round-trip
    snap = net.state_dict()
    net2 = TiedNet()
    net2.load_state_dict(snap)
    for k, v in snap.items():
        np.testing.assert_array_equal(net2.state_dict()[k], v)

    # zero_grad
    loss = net(Tensor(np.ones((3, 4), dtype=np.float32))).sum()
    loss.backward()
    assert all(p.grad is not None for p in net.parameters())
    net.zero_grad()
    assert all(p.grad is None for p in net.parameters())


# ----------------------------------------------------------------------
# 7 & 8. Step-by-step SGD and Adam trajectories vs PyTorch
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "momentum,weight_decay",
    [
        (0.0, 0.0),
        (0.9, 0.0),
        (0.9, 1e-2),
    ],
)
def test_sgd_trajectory_vs_pytorch(momentum, weight_decay):
    rng = _rng(21)
    model_av, model_th = _build_matched_mlp((8, 10, 4), seed=21)
    opt_av = optim.SGD(
        model_av.parameters(), lr=0.05, momentum=momentum, weight_decay=weight_decay
    )
    opt_th = torch.optim.SGD(
        model_th.parameters(), lr=0.05, momentum=momentum, weight_decay=weight_decay
    )
    crit_av = nn.CrossEntropyLoss()
    crit_th = tnn.CrossEntropyLoss()

    for _ in range(8):
        x_np = rng.normal(size=(12, 8)).astype(np.float64)
        y_np = rng.integers(0, 4, size=(12,)).astype(np.int64)

        opt_av.zero_grad()
        loss_av = crit_av(model_av(Tensor(x_np, dtype=np.float64)), y_np)
        loss_av.backward()
        opt_av.step()

        opt_th.zero_grad()
        loss_th = crit_th(model_th(torch.tensor(x_np)), torch.tensor(y_np))
        loss_th.backward()
        opt_th.step()

        np.testing.assert_allclose(loss_av.item(), loss_th.item(), rtol=1e-7, atol=1e-9)
        for layer_idx in (0, 2):
            np.testing.assert_allclose(
                model_av[layer_idx].weight.data,
                model_th[layer_idx].weight.detach().numpy().T,
                rtol=1e-7,
                atol=1e-9,
            )
            np.testing.assert_allclose(
                model_av[layer_idx].bias.data,
                model_th[layer_idx].bias.detach().numpy(),
                rtol=1e-7,
                atol=1e-9,
            )


@pytest.mark.parametrize("weight_decay", [0.0, 1e-2])
def test_adam_trajectory_vs_pytorch(weight_decay):
    rng = _rng(22)
    model_av, model_th = _build_matched_mlp((8, 10, 4), seed=22)
    opt_av = optim.Adam(
        model_av.parameters(),
        lr=1e-2,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=weight_decay,
    )
    opt_th = torch.optim.Adam(
        model_th.parameters(),
        lr=1e-2,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=weight_decay,
    )
    crit_av = nn.CrossEntropyLoss()
    crit_th = tnn.CrossEntropyLoss()

    for _ in range(8):
        x_np = rng.normal(size=(12, 8)).astype(np.float64)
        y_np = rng.integers(0, 4, size=(12,)).astype(np.int64)

        opt_av.zero_grad()
        loss_av = crit_av(model_av(Tensor(x_np, dtype=np.float64)), y_np)
        loss_av.backward()
        opt_av.step()

        opt_th.zero_grad()
        loss_th = crit_th(model_th(torch.tensor(x_np)), torch.tensor(y_np))
        loss_th.backward()
        opt_th.step()

        np.testing.assert_allclose(loss_av.item(), loss_th.item(), rtol=1e-7, atol=1e-9)
        for layer_idx in (0, 2):
            np.testing.assert_allclose(
                model_av[layer_idx].weight.data,
                model_th[layer_idx].weight.detach().numpy().T,
                rtol=1e-7,
                atol=1e-9,
            )
            np.testing.assert_allclose(
                model_av[layer_idx].bias.data,
                model_th[layer_idx].bias.detach().numpy(),
                rtol=1e-7,
                atol=1e-9,
            )


def test_adam_and_sgd_preserve_float32():
    model = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))
    x = Tensor(np.random.default_rng(7).normal(size=(4, 6)).astype(np.float32))
    y = np.array([0, 2, 1, 0], dtype=np.int64)

    for opt in (
        optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-3),
        optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3),
    ):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        assert loss.dtype == np.float32
        loss.backward()
        opt.step()
        for p in model.parameters():
            assert p.dtype == np.float32
            assert p.grad.dtype == np.float32


def test_top_level_exports():
    assert av.nn is nn
    assert av.optim is optim
    assert av.functional is F
