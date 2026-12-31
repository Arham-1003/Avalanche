"""PyTorch-verified tests for Bonus A (LayerNorm, MultiHeadSelfAttention, TransformerEncoderBlock)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as tnn
import torch.nn.functional as tF

from avalanche import Tensor, nn, optim


class _TorchMHSA(tnn.Module):
    def __init__(self, embed_dim: int, num_heads: int, bias: bool = True, causal: bool = False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / np.sqrt(self.head_dim)
        self.causal = causal
        self.q_proj = tnn.Linear(embed_dim, embed_dim, bias=bias, dtype=torch.float64)
        self.k_proj = tnn.Linear(embed_dim, embed_dim, bias=bias, dtype=torch.float64)
        self.v_proj = tnn.Linear(embed_dim, embed_dim, bias=bias, dtype=torch.float64)
        self.out_proj = tnn.Linear(embed_dim, embed_dim, bias=bias, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, dk = self.num_heads, self.head_dim
        q = self.q_proj(x).reshape(b, t, h, dk).transpose(1, 2)
        k = self.k_proj(x).reshape(b, t, h, dk).transpose(1, 2)
        v = self.v_proj(x).reshape(b, t, h, dk).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) * self.scale
        if self.causal:
            mask = torch.triu(torch.full((t, t), -1e9, dtype=x.dtype), diagonal=1)
            scores = scores + mask
        attn = tF.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, t, d)
        return self.out_proj(out)


class _TorchBlock(tnn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: int = 2, causal: bool = False):
        super().__init__()
        self.ln1 = tnn.LayerNorm(embed_dim, dtype=torch.float64)
        self.attn = _TorchMHSA(embed_dim, num_heads, causal=causal)
        self.ln2 = tnn.LayerNorm(embed_dim, dtype=torch.float64)
        self.fc1 = tnn.Linear(embed_dim, embed_dim * mlp_ratio, dtype=torch.float64)
        self.fc2 = tnn.Linear(embed_dim * mlp_ratio, embed_dim, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(tF.relu(self.fc1(self.ln2(x))))
        return x


def _copy_linear(av_lin: nn.Linear, pt_lin: tnn.Linear) -> None:
    with torch.no_grad():
        pt_lin.weight.copy_(torch.tensor(av_lin.weight.data.T))
        if av_lin.bias is not None:
            pt_lin.bias.copy_(torch.tensor(av_lin.bias.data))


@pytest.mark.parametrize("shape", [(6, 8), (3, 5, 8)])
def test_layer_norm_vs_pytorch(shape):
    rng = np.random.default_rng(101)
    x_np = rng.normal(loc=1.2, scale=2.3, size=shape).astype(np.float64)
    g_np = rng.uniform(0.5, 1.5, size=(shape[-1],)).astype(np.float64)
    b_np = rng.normal(scale=0.3, size=(shape[-1],)).astype(np.float64)
    up_np = rng.normal(size=shape).astype(np.float64)

    ln_av = nn.LayerNorm(shape[-1], dtype=np.float64)
    ln_av.weight.data = g_np.copy()
    ln_av.bias.data = b_np.copy()

    ln_pt = tnn.LayerNorm(shape[-1], dtype=torch.float64)
    with torch.no_grad():
        ln_pt.weight.copy_(torch.tensor(g_np))
        ln_pt.bias.copy_(torch.tensor(b_np))

    x_av = Tensor(x_np.copy(), requires_grad=True, dtype=np.float64)
    x_pt = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)

    y_av = ln_av(x_av)
    y_pt = ln_pt(x_pt)
    np.testing.assert_allclose(y_av.data, y_pt.detach().numpy(), rtol=1e-7, atol=1e-9)

    y_av.backward(up_np)
    y_pt.backward(torch.tensor(up_np))

    np.testing.assert_allclose(x_av.grad, x_pt.grad.numpy(), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(ln_av.weight.grad, ln_pt.weight.grad.numpy(), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(ln_av.bias.grad, ln_pt.bias.grad.numpy(), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("causal", [False, True])
def test_mhsa_vs_pytorch(causal):
    rng = np.random.default_rng(102)
    b, t, d, h = 2, 6, 16, 4
    x_np = rng.normal(size=(b, t, d)).astype(np.float64)
    up_np = rng.normal(size=(b, t, d)).astype(np.float64)

    av_attn = nn.MultiHeadSelfAttention(d, h, bias=True, causal=causal, dtype=np.float64, rng=rng)
    pt_attn = _TorchMHSA(d, h, bias=True, causal=causal)
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        _copy_linear(getattr(av_attn, name), getattr(pt_attn, name))

    x_av = Tensor(x_np.copy(), requires_grad=True, dtype=np.float64)
    x_pt = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)

    y_av = av_attn(x_av)
    y_pt = pt_attn(x_pt)
    np.testing.assert_allclose(y_av.data, y_pt.detach().numpy(), rtol=1e-6, atol=1e-8)

    y_av.backward(up_np)
    y_pt.backward(torch.tensor(up_np))

    np.testing.assert_allclose(x_av.grad, x_pt.grad.numpy(), rtol=1e-6, atol=1e-8)
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        av_l = getattr(av_attn, name)
        pt_l = getattr(pt_attn, name)
        np.testing.assert_allclose(av_l.weight.grad, pt_l.weight.grad.numpy().T, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(av_l.bias.grad, pt_l.bias.grad.numpy(), rtol=1e-6, atol=1e-8)


def test_transformer_block_adam_trajectory_vs_pytorch():
    rng = np.random.default_rng(103)
    d, h = 16, 4

    av_blk = nn.TransformerEncoderBlock(d, h, mlp_ratio=2, dtype=np.float64, rng=rng)
    pt_blk = _TorchBlock(d, h, mlp_ratio=2)
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        _copy_linear(getattr(av_blk.attn, name), getattr(pt_blk.attn, name))
    _copy_linear(av_blk.fc1, pt_blk.fc1)
    _copy_linear(av_blk.fc2, pt_blk.fc2)

    opt_av = optim.Adam(av_blk.parameters(), lr=1e-2, weight_decay=1e-4)
    opt_pt = torch.optim.Adam(pt_blk.parameters(), lr=1e-2, weight_decay=1e-4)

    for _ in range(3):
        x_np = rng.normal(size=(4, 5, d)).astype(np.float64)
        w_np = rng.normal(size=(4, 5, d)).astype(np.float64)

        opt_av.zero_grad()
        loss_av = (av_blk(Tensor(x_np, dtype=np.float64)) * w_np).mean()
        loss_av.backward()
        opt_av.step()

        opt_pt.zero_grad()
        loss_pt = (pt_blk(torch.tensor(x_np)) * torch.tensor(w_np)).mean()
        loss_pt.backward()
        opt_pt.step()

        np.testing.assert_allclose(loss_av.item(), loss_pt.item(), rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(
            av_blk.attn.q_proj.weight.data,
            pt_blk.attn.q_proj.weight.detach().numpy().T,
            rtol=1e-6,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            av_blk.fc2.weight.data,
            pt_blk.fc2.weight.detach().numpy().T,
            rtol=1e-6,
            atol=1e-8,
        )


def test_mhsa_validation():
    with pytest.raises(ValueError):
        nn.MultiHeadSelfAttention(embed_dim=10, num_heads=3)
    attn = nn.MultiHeadSelfAttention(embed_dim=8, num_heads=2)
    with pytest.raises(ValueError):
        attn(Tensor(np.zeros((4, 8), dtype=np.float32)))
