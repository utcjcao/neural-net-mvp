"""Numerical gradient checker helpers (starter stub)."""

from __future__ import annotations

from typing import Callable, Iterable, Tuple

import numpy as np

# from simplenn.tensor import Tensor


def numerical_grad(
    f: Callable[[np.ndarray], float],
    x: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray:
    """Return finite-difference gradient approximation for f at x."""
    raise NotImplementedError


def gradcheck(
    tensor_inputs: Iterable["Tensor"],
    func: Callable[..., "Tensor"],
    atol: float = 1e-4,
    rtol: float = 1e-2,
) -> Tuple[bool, str]:
    """Compare autograd gradients to numerical gradients."""
    raise NotImplementedError
