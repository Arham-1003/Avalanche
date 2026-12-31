"""Avalanche: a NumPy-only deep learning library built from scratch."""

from . import functional, nn, optim
from .tensor import Tensor, is_grad_enabled, no_grad

__all__ = ["Tensor", "no_grad", "is_grad_enabled", "functional", "nn", "optim"]
