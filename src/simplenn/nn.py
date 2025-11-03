from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

# import numpy as np
# from .tensor import Tensor
# from .ops import add, matmul, relu


class Module:
    """Base class for neural network modules.
    Implement: parameters(), zero_grad(), and __call__ forwarding to forward().
    """

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self) -> List["Tensor"]:
        raise NotImplementedError

    def zero_grad(self) -> None:
        raise NotImplementedError


@dataclass
class Linear(Module):
    in_features: int
    out_features: int
    bias: bool = True
    # w: Tensor  # weight (out_features, in_features)
    # b: Optional[Tensor]  # bias (out_features,)

    def __post_init__(self) -> None:
        """Initialize parameters (He/Xavier init recommended)."""
        raise NotImplementedError

    def forward(self, x: "Tensor") -> "Tensor":
        """Compute x @ W^T + b (if bias)."""
        raise NotImplementedError

    def parameters(self) -> List["Tensor"]:
        raise NotImplementedError


@dataclass
class ReLU(Module):
    def forward(self, x: "Tensor") -> "Tensor":
        raise NotImplementedError


@dataclass
class Sequential(Module):
    layers: Sequence[Module]

    def forward(self, x: "Tensor") -> "Tensor":
        raise NotImplementedError

    def parameters(self) -> List["Tensor"]:
        raise NotImplementedError


@dataclass
class MLP(Module):
    dims: Sequence[int]  # e.g., [784, 128, 10]
    layers: List[Module] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Build a stack of Linear+ReLU layers ending with Linear."""
        raise NotImplementedError

    def forward(self, x: "Tensor") -> "Tensor":
        raise NotImplementedError

    def parameters(self) -> List["Tensor"]:
        raise NotImplementedError
