"""Synthetic unit tests for Checkpoint 3 DataLoader, eval helper, and training loop."""

from __future__ import annotations

import numpy as np

import avalanche as av
from avalanche import Tensor, nn, optim
from experiments.data import DataLoader
from experiments.utils import evaluate_avalanche


def test_dataloader_shapes_coverage_and_drop_last():
    X = np.arange(25 * 4, dtype=np.float32).reshape(25, 4)
    y = np.arange(25, dtype=np.int64)

    loader = DataLoader(X, y, batch_size=8, shuffle=False, drop_last=False)
    assert len(loader) == 4
    batches = list(loader)
    assert [len(bx) for bx, _ in batches] == [8, 8, 8, 1]
    np.testing.assert_array_equal(np.concatenate([by for _, by in batches]), y)

    loader_drop = DataLoader(X, y, batch_size=8, shuffle=False, drop_last=True)
    assert len(loader_drop) == 3
    assert [len(bx) for bx, _ in loader_drop] == [8, 8, 8]


def test_dataloader_reproducible_shuffle():
    X = np.arange(50 * 2, dtype=np.float32).reshape(50, 2)
    y = np.arange(50, dtype=np.int64)

    l1 = DataLoader(X, y, batch_size=10, shuffle=True, seed=7)
    l2 = DataLoader(X, y, batch_size=10, shuffle=True, seed=7)
    order1 = np.concatenate([by for _, by in l1])
    order2 = np.concatenate([by for _, by in l2])

    np.testing.assert_array_equal(order1, order2)
    assert not np.array_equal(order1, y)
    np.testing.assert_array_equal(np.sort(order1), y)


def test_evaluate_avalanche_mode_and_grad_restoration():
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3))
    X = np.random.default_rng(0).normal(size=(20, 4)).astype(np.float32)
    y = np.random.default_rng(1).integers(0, 3, size=(20,)).astype(np.int64)
    loader = DataLoader(X, y, batch_size=8, shuffle=False)

    assert av.is_grad_enabled() is True
    loss, acc = evaluate_avalanche(model, loader, nn.CrossEntropyLoss())
    assert np.isfinite(loss) and 0.0 <= acc <= 100.0
    assert model.training is False
    assert av.is_grad_enabled() is True


def test_tiny_mlp_converges_on_synthetic_data():
    rng = np.random.default_rng(42)
    n_per_class = 80
    centers = rng.normal(scale=3.0, size=(4, 16)).astype(np.float32)
    X_list, y_list = [], []
    for cls in range(4):
        X_list.append(centers[cls] + rng.normal(scale=0.6, size=(n_per_class, 16)).astype(np.float32))
        y_list.append(np.full(n_per_class, cls, dtype=np.int64))
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    model = nn.Sequential(
        nn.Linear(16, 32, init="kaiming", rng=rng),
        nn.ReLU(),
        nn.Linear(32, 4, init="kaiming", rng=rng),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-2)
    loader = DataLoader(X, y, batch_size=32, shuffle=True, seed=123)

    for _ in range(15):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(Tensor(xb)), yb)
            loss.backward()
            optimizer.step()

    eval_loader = DataLoader(X, y, batch_size=64, shuffle=False)
    _, acc = evaluate_avalanche(model, eval_loader, criterion)
    assert acc >= 95.0, f"Expected synthetic MLP accuracy >= 95%, got {acc:.2f}%"
