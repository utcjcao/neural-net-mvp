from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

# from .tensor import Tensor

# NOTE: Each op should:
#  1) compute forward value (numpy)
#  2) allocate output Tensor with parents set
#  3) define _backward(upstream_grad) to accumulate into parent.grads


def add(a: "Tensor", b: "Tensor") -> "Tensor":
    """Elementwise addition: a + b (supports broadcasting)."""
    raise NotImplementedError


def mul(a: "Tensor", b: "Tensor") -> "Tensor":
    """Elementwise multiply: a * b."""
    raise NotImplementedError


def matmul(a: "Tensor", b: "Tensor") -> "Tensor":
    """Matrix multiply: a @ b."""
    raise NotImplementedError


def relu(x: "Tensor") -> "Tensor":
    """ReLU activation."""
    raise NotImplementedError


def sum(x: "Tensor", axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
    """Sum over axis."""
    raise NotImplementedError


def mean(x: "Tensor", axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
    """Mean over axis."""
    raise NotImplementedError


def softmax(x: "Tensor", axis: int = -1) -> "Tensor":
    """Numerically-stable softmax along axis."""
    raise NotImplementedError
