from __future__ import annotations

from typing import Iterable, List

# from .tensor import Tensor


class Optimizer:
    """Base optimizer interface."""

    def step(self) -> None:
        raise NotImplementedError

    def zero_grad(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, params: Iterable["Tensor"], lr: float = 0.1, momentum: float = 0.0):
        """Stochastic Gradient Descent with optional momentum."""
        raise NotImplementedError

    def step(self) -> None:
        raise NotImplementedError

    def zero_grad(self) -> None:
        raise NotImplementedError
