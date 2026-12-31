"""PyTorch-verified unit tests for the Avalanche autograd engine (Checkpoint 1)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from avalanche import Tensor, is_grad_enabled, no_grad

RNG = np.random.default_rng(42)


def _rand(*shape: int, low: float = -2.0, high: float = 2.0) -> np.ndarray:
    return RNG.uniform(low, high, size=shape).astype(np.float64)


def _rand_pos(*shape: int, low: float = 0.25, high: float = 3.0) -> np.ndarray:
    return RNG.uniform(low, high, size=shape).astype(np.float64)


def check_grad(
    av_fn,
    torch_fn,
    arrays: list[np.ndarray],
    *,
    upstream: np.ndarray | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> None:
    """Assert forward output and every input gradient match PyTorch in shape and value."""
    av_inputs = [Tensor(a.copy(), requires_grad=True, dtype=np.float64) for a in arrays]
    th_inputs = [
        torch.tensor(a.copy(), dtype=torch.float64, requires_grad=True) for a in arrays
    ]

    av_out = av_fn(*av_inputs)
    th_out = torch_fn(*th_inputs)

    assert av_out.shape == tuple(th_out.shape)
    np.testing.assert_allclose(
        av_out.data, th_out.detach().numpy(), rtol=rtol, atol=atol
    )

    if upstream is None:
        av_out.backward()
        th_out.backward()
    else:
        av_out.backward(upstream.copy())
        th_out.backward(torch.tensor(upstream.copy(), dtype=torch.float64))

    for i, (av_t, th_t) in enumerate(zip(av_inputs, th_inputs)):
        if th_t.grad is None:
            assert av_t.grad is None, f"Input {i}: expected None grad, got {av_t.grad}"
        else:
            assert av_t.grad is not None, f"Input {i}: expected grad, got None"
            assert av_t.grad.shape == tuple(th_t.grad.shape), (
                f"Input {i}: shape mismatch {av_t.grad.shape} vs {tuple(th_t.grad.shape)}"
            )
            assert np.all(np.isfinite(av_t.grad)), f"Input {i}: non-finite grad"
            np.testing.assert_allclose(
                av_t.grad, th_t.grad.numpy(), rtol=rtol, atol=atol
            )


# ----------------------------------------------------------------------
# 1. Elementwise ops, reverse ops, and NumPy interop (__array_ufunc__)
# ----------------------------------------------------------------------
def test_elementwise_ops():
    a = _rand(3, 4)
    b = _rand_pos(3, 4)  # keep positive to avoid near-zero division instability
    w = _rand(3, 4)

    check_grad(lambda x, y: (x + y).sum(), lambda x, y: (x + y).sum(), [a, b])
    check_grad(lambda x, y: (x - y).sum(), lambda x, y: (x - y).sum(), [a, b])
    check_grad(lambda x: (-x).sum(), lambda x: (-x).sum(), [a])
    check_grad(lambda x, y: (x * y).sum(), lambda x, y: (x * y).sum(), [a, b])
    check_grad(lambda x, y: (x / y).sum(), lambda x, y: (x / y).sum(), [a, b])

    # Non-trivial upstream weights verify per-element scaling.
    check_grad(
        lambda x, y: ((x * y - x / y) * w).sum(),
        lambda x, y: ((x * y - x / y) * torch.tensor(w)).sum(),
        [a, b],
    )


def test_reverse_scalar_and_numpy_left_ops():
    a = _rand_pos(2, 3)
    np_rhs = _rand(2, 3)

    check_grad(lambda x: (2.0 + x).sum(), lambda x: (2.0 + x).sum(), [a])
    check_grad(lambda x: (2.0 - x).sum(), lambda x: (2.0 - x).sum(), [a])
    check_grad(lambda x: (2.5 * x).sum(), lambda x: (2.5 * x).sum(), [a])
    check_grad(lambda x: (3.0 / x).sum(), lambda x: (3.0 / x).sum(), [a])

    # Verifies __array_ufunc__ = None delegates left-hand NumPy scalars/arrays to Tensor.
    check_grad(
        lambda x: (np.float64(3.0) * x).sum(),
        lambda x: (3.0 * x).sum(),
        [a],
    )
    check_grad(
        lambda x: (np_rhs + x).sum(),
        lambda x: (torch.tensor(np_rhs) + x).sum(),
        [a],
    )
    check_grad(
        lambda x: (np_rhs - x).sum(),
        lambda x: (torch.tensor(np_rhs) - x).sum(),
        [a],
    )
    check_grad(
        lambda x: (np_rhs * x).sum(),
        lambda x: (torch.tensor(np_rhs) * x).sum(),
        [a],
    )
    check_grad(
        lambda x: (np_rhs / x).sum(),
        lambda x: (torch.tensor(np_rhs) / x).sum(),
        [a],
    )


# ----------------------------------------------------------------------
# 2. Broadcasting
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "shape_a,shape_b,op_name",
    [
        ((), (3, 4), "add"),
        ((4, 5), (5,), "add"),
        ((3, 1, 4), (2, 4), "add"),
        ((3, 1, 4), (1, 5, 1), "mul"),
        ((2, 1, 4), (1, 3, 1), "sub"),
        ((2, 3, 4), (4,), "div"),
    ],
)
def test_broadcasting_ops(shape_a, shape_b, op_name):
    a = _rand(*shape_a)
    b = _rand_pos(*shape_b)
    w_shape = np.broadcast_shapes(shape_a, shape_b)
    w = _rand(*w_shape)

    ops = {
        "add": lambda x, y: x + y,
        "sub": lambda x, y: x - y,
        "mul": lambda x, y: x * y,
        "div": lambda x, y: x / y,
    }
    fn = ops[op_name]

    check_grad(
        lambda x, y: (fn(x, y) * w).sum(),
        lambda x, y: (fn(x, y) * torch.tensor(w)).sum(),
        [a, b],
    )


# ----------------------------------------------------------------------
# 3. Matrix multiplication (1D, 2D, batched ND, broadcast-batched, rmatmul)
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((5,), (5,)),                    # 1D @ 1D
        ((3, 4), (4, 2)),                # 2D @ 2D
        ((3, 4), (4,)),                  # 2D @ 1D
        ((2, 3, 4), (4,)),               # 3D @ 1D
        ((4,), (4, 3)),                  # 1D @ 2D
        ((4,), (2, 4, 3)),               # 1D @ 3D
        ((2, 3, 4), (2, 4, 5)),          # batched 3D @ 3D
        ((2, 3, 4), (4, 5)),             # broadcast 3D @ 2D
        ((2, 1, 4, 3), (1, 3, 3, 5)),    # broadcast-batched 4D @ 4D
    ],
)
def test_matmul_shapes(shape_a, shape_b):
    a = _rand(*shape_a)
    b = _rand(*shape_b)
    out_shape = np.matmul(a, b).shape
    upstream = _rand(*out_shape) if out_shape != () else None

    check_grad(
        lambda x, y: x @ y,
        lambda x, y: x @ y,
        [a, b],
        upstream=upstream,
    )


def test_rmatmul():
    a = _rand(3, 4)
    b = _rand(4, 2)
    upstream = _rand(3, 2)

    check_grad(
        lambda y: a @ y,
        lambda y: torch.tensor(a) @ y,
        [b],
        upstream=upstream,
    )


# ----------------------------------------------------------------------
# 4. Powers, exp, log
# ----------------------------------------------------------------------
def test_pow_exp_log():
    pos = _rand_pos(3, 4)
    mixed = _rand(3, 4)
    exp_arr = _rand(1, 4, low=-1.5, high=2.0)

    # Positive base with scalar exponents (float, negative, zero)
    for p in (2.5, -1.5, 0.0, 1.0):
        check_grad(lambda x, _p=p: (x ** _p).sum(), lambda x, _p=p: (x ** _p).sum(), [pos])

    # Zero base with exponent 0 must not yield NaN
    zero_t = Tensor([0.0, 2.0, -3.0], requires_grad=True, dtype=np.float64)
    (zero_t ** 0.0).sum().backward()
    assert zero_t.grad is not None
    np.testing.assert_allclose(zero_t.grad, np.zeros(3))

    # Negative base with constant integer exponents must stay NaN-free
    check_grad(lambda x: (x ** 2).sum(), lambda x: (x ** 2).sum(), [mixed])
    check_grad(lambda x: (x ** 3).sum(), lambda x: (x ** 3).sum(), [mixed])

    # Tensor ** Tensor with broadcasting
    check_grad(
        lambda x, e: (x ** e).sum(),
        lambda x, e: (x ** e).sum(),
        [pos, exp_arr],
    )

    # Scalar ** Tensor (__rpow__)
    check_grad(lambda e: (2.0 ** e).sum(), lambda e: (2.0 ** e).sum(), [exp_arr])

    # exp() and log()
    check_grad(lambda x: x.exp().sum(), lambda x: torch.exp(x).sum(), [mixed])
    check_grad(lambda x: x.log().sum(), lambda x: torch.log(x).sum(), [pos])


# ----------------------------------------------------------------------
# 5. Reductions (sum, mean)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("axis", [None, 0, -1, (0, 2), (-1, 0)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_sum_and_mean(axis, keepdims):
    a = _rand(2, 3, 4)
    out_shape = a.sum(axis=axis, keepdims=keepdims).shape
    w = _rand(*out_shape) if out_shape != () else np.array(1.7, dtype=np.float64)

    check_grad(
        lambda x: (x.sum(axis=axis, keepdims=keepdims) * w).sum(),
        lambda x: (x.sum(dim=axis, keepdim=keepdims) * torch.tensor(w)).sum(),
        [a],
    )
    check_grad(
        lambda x: (x.mean(axis=axis, keepdims=keepdims) * w).sum(),
        lambda x: (x.mean(dim=axis, keepdim=keepdims) * torch.tensor(w)).sum(),
        [a],
    )


def test_self_centering():
    a = _rand(4, 5)
    check_grad(
        lambda x: ((x - x.mean(axis=-1, keepdims=True)) ** 2).mean(),
        lambda x: ((x - x.mean(dim=-1, keepdim=True)) ** 2).mean(),
        [a],
    )


# ----------------------------------------------------------------------
# 6. Shape ops (reshape, transpose)
# ----------------------------------------------------------------------
def test_reshape_and_transpose():
    a = _rand(2, 3, 4)
    w_2d = _rand(6, 4)
    check_grad(
        lambda x: (x.reshape(6, 4) * w_2d).sum(),
        lambda x: (x.reshape(6, 4) * torch.tensor(w_2d)).sum(),
        [a],
    )

    w_flat = _rand(2, 12)
    check_grad(
        lambda x: (x.reshape((2, -1)) * w_flat).sum(),
        lambda x: (x.reshape((2, -1)) * torch.tensor(w_flat)).sum(),
        [a],
    )

    # 2D .T
    m = _rand(3, 5)
    w_mt = _rand(5, 3)
    check_grad(
        lambda x: (x.T * w_mt).sum(),
        lambda x: (x.T * torch.tensor(w_mt)).sum(),
        [m],
    )

    # 3D transpose
    w_3d = _rand(2, 4, 3)
    check_grad(
        lambda x: (x.transpose(0, 2, 1) * w_3d).sum(),
        lambda x: (x.permute(0, 2, 1) * torch.tensor(w_3d)).sum(),
        [a],
    )

    # Non-self-inverse 4D permutation: (0, 2, 3, 1) has inverse (0, 3, 1, 2)
    b = _rand(2, 3, 4, 5)
    w_4d = _rand(2, 4, 5, 3)
    check_grad(
        lambda x: (x.transpose((0, 2, 3, 1)) * w_4d).sum(),
        lambda x: (x.permute(0, 2, 3, 1) * torch.tensor(w_4d)).sum(),
        [b],
    )
    check_grad(
        lambda x: (x.transpose(0, -2, -1, 1) * w_4d).sum(),
        lambda x: (x.permute(0, -2, -1, 1) * torch.tensor(w_4d)).sum(),
        [b],
    )


# ----------------------------------------------------------------------
# 7. Fan-out, diamond DAGs, and composite neural-net-like graph
# ----------------------------------------------------------------------
def test_fanout_and_diamond_dags():
    a = _rand_pos(3, 3)

    check_grad(lambda x: (x + x).sum(), lambda x: (x + x).sum(), [a])
    check_grad(lambda x: (x * x).sum(), lambda x: (x * x).sum(), [a])
    check_grad(lambda x: (x @ x.T).sum(), lambda x: (x @ x.T).sum(), [a])
    check_grad(lambda x: (x / x).sum(), lambda x: (x / x).sum(), [a])

    # Phase 1 worked example
    x_val = np.array([2.0, 3.0], dtype=np.float64)
    w_val = np.array([4.0, -1.0], dtype=np.float64)
    b_val = np.array([1.0], dtype=np.float64)
    check_grad(
        lambda x, w, b: ((x * w + b) * x).sum(),
        lambda x, w, b: ((x * w + b) * x).sum(),
        [x_val, w_val, b_val],
    )

    # Composite two-layer MLP-like expression with fan-out & broadcasting
    X = _rand(8, 5)
    W1 = _rand(5, 6)
    b1 = _rand(6)
    W2 = _rand(6, 3)
    b2 = _rand(1, 3)
    check_grad(
        lambda x, w1, bias1, w2, bias2: (
            (((x @ w1 + bias1) ** 2) @ w2 + bias2).mean()
        ),
        lambda x, w1, bias1, w2, bias2: (
            (((x @ w1 + bias1) ** 2) @ w2 + bias2).mean()
        ),
        [X, W1, b1, W2, b2],
    )


# ----------------------------------------------------------------------
# 8. Deep graph (iterative topological sort avoids RecursionError)
# ----------------------------------------------------------------------
def test_deep_graph_no_recursion_error():
    depth = 1500
    a = np.array([0.5, 1.0, -0.5], dtype=np.float64)

    def chain(x):
        y = x
        for i in range(depth):
            y = y + 0.001 if i % 2 == 0 else y * 1.0005
        return y.sum()

    check_grad(chain, chain, [a], rtol=1e-5, atol=1e-7)


# ----------------------------------------------------------------------
# 9. Non-scalar backward (VJP)
# ----------------------------------------------------------------------
def test_non_scalar_backward_vjp():
    a = _rand(3, 4)
    b = _rand(4, 2)
    upstream = _rand(3, 2)

    check_grad(
        lambda x, y: (x @ y).exp(),
        lambda x, y: torch.exp(x @ y),
        [a, b],
        upstream=upstream,
    )


# ----------------------------------------------------------------------
# 10. Engine behavior, dtype preservation, error handling & NumPy-only rule
# ----------------------------------------------------------------------
def test_no_grad_nested_detach_zero_grad_and_accumulation():
    x = Tensor([2.0, 3.0], requires_grad=True)
    assert is_grad_enabled() is True

    with no_grad():
        assert is_grad_enabled() is False
        y = x * 3.0
        assert y.requires_grad is False
        assert y._prev == ()
        with no_grad():
            assert is_grad_enabled() is False
            z = y + x
            assert z.requires_grad is False
        assert is_grad_enabled() is False

    assert is_grad_enabled() is True

    d = x.detach()
    assert d.requires_grad is False
    np.testing.assert_array_equal(d.data, x.data)

    # Gradient accumulation across two backward passes
    (x * 2.0).sum().backward()
    np.testing.assert_allclose(x.grad, [2.0, 2.0])
    (x * 3.0).sum().backward()
    np.testing.assert_allclose(x.grad, [5.0, 5.0])

    x.zero_grad()
    assert x.grad is None


def test_float32_dtype_preservation():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    assert x.dtype == np.float32
    y = ((x + 2.0) * 3.0 - 1.0) / 2.0
    assert y.dtype == np.float32
    loss = y.mean()
    assert loss.dtype == np.float32
    loss.backward()
    assert x.grad is not None and x.grad.dtype == np.float32


def test_error_handling():
    no_req = Tensor([1.0, 2.0], requires_grad=False)
    with pytest.raises(RuntimeError):
        no_req.backward()

    vec = Tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(RuntimeError):
        vec.backward()

    with pytest.raises(ValueError):
        vec.backward(np.array([1.0, 2.0, 3.0], dtype=np.float32))

    with pytest.raises(TypeError):
        Tensor([1, 2, 3], requires_grad=True, dtype=np.int64)


def test_avalanche_package_is_numpy_only():
    pkg_dir = Path(__file__).resolve().parent.parent / "avalanche"
    forbidden = {"torch", "tensorflow", "jax", "cupy", "scipy"}
    for py_file in pkg_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (
                        f"Forbidden import {alias.name} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in forbidden, (
                    f"Forbidden import {node.module} in {py_file}"
                )
